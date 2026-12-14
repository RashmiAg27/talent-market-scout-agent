"""Talent Market Scout Agent: the LangGraph graph.

Flow (same as the assignment's reference flow):

    intake -> Request clear? --no--> ask_user (pause) --resume--> plan_search
                    |yes                                              |
                    +------------------------------------------> plan_search
    plan_search -> (review_plan) -> fetch_postings
    fetch_postings -> Enough postings? --too few--> broaden_search -> fetch_postings
                              |yes, or retries used up
                        analyse_batch (in parallel) -> merge_analysis -> write_brief

Files:  schemas.py (Pydantic + prompts)   tools.py (@tool for the jobs API)
        analysis.py (the maths)           streamlit_frontend.py (web UI)
"""

# =============================================================================
# STEP 1: IMPORTS
# =============================================================================
import argparse
import json
import operator
import os
import re
import sqlite3
import sys
import uuid
from datetime import date, datetime, timezone
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command, Send, interrupt

from analysis import (MIN_PAY_FOR_BAND, MIN_SKILL_ADS, OUTLIER_MULTIPLE, ad_rows, agency_insight,
                      agency_stats, brief_title, build_insights, build_timeline, competitor_rows, data_notes,
                      count_skills, dedupe, demand_stats, filter_warnings, grounded, hiring_outlook,
                      key_metrics, money, normalise, pay_stats, recommended_title, salary_band,
                      salary_stats, save_run, short_date, skill_stats, stand_out_tips, title_stats,
                      to_markdown, filter_note, without_repeats,
                      short_summary)
from schemas import (ASK_PROMPT, CLARITY_PROMPT, EMPLOYER_PROMPT, EXTRACT_PROMPT, FETCH_PROMPT,
                     NARRATE_PROMPT, PLAN_PROMPT, RELEVANCE_PROMPT, BatchExtraction, BriefAnswer,
                     BriefNarrative, ClarityCheck, DataWindow, EmployerBatch, HiringOutlook, MarketBrief,
                     Recommendation, RelevanceResult, RunNotes, SearchPlan, TitleStat)
from tools import get_rate, run_search, search_jobs

# =============================================================================
# STEP 2: LOAD KEYS, CREATE THE MODELS, SETTINGS
# =============================================================================
load_dotenv()

# Gemini is the main model and Groq is the fallback. A model is only created when its key
# is present, so importing this file never crashes on a missing key.
model = (ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite", max_retries=2)
         if os.getenv("GOOGLE_API_KEY") else None)
fallback_model = (ChatGroq(model=os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b", max_retries=2)
                  if os.getenv("GROQ_API_KEY") else None)

# Countries the Adzuna API covers, with the currency its salaries are quoted in.
COUNTRIES = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}

UNKNOWN_ROLE = "unspecified role"

# search
DEFAULT_TARGET = 250       # postings to aim for
MIN_TARGET = 200
MAX_TARGET = 300
DEFAULT_DAYS_OLD = 30
MAX_DAYS_OLD = 90
MAX_TOOL_CALLS = 8         # job searches per fetch (protects the free API quota)
MIN_RELEVANT = 30          # fewer relevant postings than this triggers broadening
MAX_RETRIES = 2            # broaden at most twice

# analysis
BATCH_SIZE = 40            # postings per skill-extraction call
TITLE_BATCH = 150          # titles per relevance-screening call

# graph runs
MAX_CONCURRENCY = 4        # parallel skill-extraction batches
MEMORY_DB = ".scout_memory.db"


def setup_problem() -> str | None:
    """A message if a key is missing, else None."""
    if not (os.getenv("ADZUNA_APP_ID") and os.getenv("ADZUNA_APP_KEY")):
        return "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example)."
    if model is None and fallback_model is None:
        return "No LLM API key found. Set GOOGLE_API_KEY (and ideally GROQ_API_KEY) in .env."
    return None


# =============================================================================
# STEP 3: CALLING THE MODELS (schemas and prompts are in schemas.py)
# =============================================================================
def with_fallback(runnables: list):
    """The first runnable is used; the others take over if it fails."""
    if not runnables:
        raise RuntimeError("no LLM API key is set")
    first, *rest = runnables
    return first.with_fallbacks(rest) if rest else first


def ask_model(schema, system_prompt: str, user_text: str):
    """One structured-output call. Returns an instance of `schema` or raises."""
    chain = with_fallback([m.with_structured_output(schema, method="json_schema")
                           for m in (model, fallback_model) if m is not None])
    result = chain.with_retry(stop_after_attempt=2).invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_text)])
    if result is None:
        raise ValueError("the model returned no structured output")
    return result


def short_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {str(exc)[:200]}"


# =============================================================================
# STEP 4: STATE
# =============================================================================
# Only plain data goes in the state, so the checkpointer can save it.
class AgentState(TypedDict, total=False):
    # the hiring request
    role: str               # job title, refined once the request is clear
    location: str           # city / region / country, as the user means it
    seniority: str          # optional, e.g. "senior"
    work_mode: str          # optional: remote | hybrid | on-site
    currency: str           # optional: currency to report pay in
    details: str            # optional free text
    user_id: str            # whose saved preferences to use
    approve_plan: bool      # pause for the user to approve the search plan
    country: str            # Adzuna country code, e.g. "in"
    country_guess: str      # country the clarity check read from the request
    country_supported: bool  # False if Adzuna has no data for the country

    # clarification (human in the loop)
    pending_questions: list[str]   # non-empty means "pause and ask"
    clarifying_qa: list[dict]      # [{"question": ..., "answer": ...}]

    # search
    search_plan: dict               # title variants, where, days, target, fallbacks
    postings: list[dict]            # deduplicated postings
    search_log: Annotated[list[dict], operator.add]  # one entry per job search
    title_verdicts: dict            # normalised title -> relevant?, so retries do not re-ask
    relevant_ids: list[str]         # ids of postings that match the role
    retry_count: int                # broadening retries used
    retries: Annotated[list[str], operator.add]   # what each retry changed

    # analysis and output
    batch_results: Annotated[list[dict], operator.add]  # one per parallel batch
    stats: dict                     # every computed number
    brief: dict                     # MarketBrief.model_dump()
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]


# =============================================================================
# STEP 5: NODE FUNCTIONS
# One job each; a node returns only the keys it changes.
# =============================================================================
# ---- Assignment step 1: intake the request -----------------------------------
def intake(state: AgentState, store: BaseStore):
    """Tidy the request and apply the saved currency preference (long-term memory)."""
    fields = ("role", "location", "seniority", "work_mode", "currency", "details", "country")
    update = {f: (state.get(f) or "").strip() for f in fields}
    update["currency"] = update["currency"].upper()
    update["country"] = update["country"].lower()
    update["user_id"] = state.get("user_id") or "default"
    update["clarifying_qa"] = []
    update["retry_count"] = 0

    assumptions = []
    if store is not None:
        namespace = ("preferences", update["user_id"])
        if update["currency"] == "LOCAL":          # explicit way to forget the preference
            store.delete(namespace, "currency")
            update["currency"] = ""
        elif update["currency"]:
            store.put(namespace, "currency", {"value": update["currency"]})
        elif saved := store.get(namespace, "currency"):
            update["currency"] = saved.value["value"]
            assumptions.append(f"Used your saved currency preference: {update['currency']}.")
    update["assumptions"] = assumptions
    return update


# ---- Assignment step 2: clarify with the user (human in the loop) ------------
def check_clarity(state: AgentState):
    """Decide whether the request is clear enough to search."""
    request = {k: state.get(k) for k in ("role", "location", "seniority", "work_mode", "details")}
    user = json.dumps({"request": request, "country_hint": state.get("country")})
    try:
        check = ask_model(ClarityCheck, CLARITY_PROMPT, user)
    except Exception as exc:  # degrade gracefully: search for what the user typed
        check = ClarityCheck(
            is_clear=bool(state.get("role") and state.get("location")),
            role=state.get("role", ""), location=state.get("location", ""),
            country_code=state.get("country") or "us",
            questions=["Which job title should I search for?", "Which city and country?"],
            assumptions=[f"Clarity check unavailable ({short_error(exc)}); used the request as typed."],
        )

    country = state.get("country") or check.country_code.lower()
    missing = not (check.role.strip() and check.location.strip())
    unsupported = country not in COUNTRIES
    questions = [q for q in check.questions if q.strip()][:3]
    if unsupported:
        questions = [f"Job data is not available for '{check.location}'. Which location in one of "
                     f"these countries should I use: {', '.join(sorted(COUNTRIES))}?"]
    ask = bool(questions) and (missing or unsupported or not check.is_clear)

    return {
        "pending_questions": questions if ask else [],
        "role": check.role.strip() or state.get("role") or "",
        "location": check.location.strip() or state.get("location") or "",
        "country_guess": country,
        "assumptions": [a for a in check.assumptions if not filter_note(a)],
    }


def ask_user(state: AgentState):
    """Human in the loop. On resume the whole node runs again from the top, so nothing
    with a side effect may come before interrupt()."""
    questions = state["pending_questions"]
    answers = interrupt({"type": "clarify", "questions": questions})

    if isinstance(answers, str):
        answers = [answers]
    answers = [str(a).strip() for a in (answers or [])]
    answers += [""] * (len(questions) - len(answers))
    qa = [{"question": q, "answer": a or "(no answer)"} for q, a in zip(questions, answers)]
    return {
        "clarifying_qa": qa,
        "pending_questions": [],
    }


# ---- Assignment step 3: plan and gather postings -----------------------------
def plan_search(state: AgentState):
    """Settle the role and place (using any answers), then choose titles and date range."""
    request = {k: state.get(k) for k in ("role", "location", "country", "seniority", "work_mode")}
    answers = state.get("clarifying_qa", [])
    warnings = []
    try:
        plan = ask_model(SearchPlan, PLAN_PROMPT,
                         json.dumps({"request": request, "clarifications": answers}))
    except Exception as exc:
        warnings.append(f"Planner unavailable ({short_error(exc)}); used the role and location as given.")
        plan = SearchPlan(title_variants=[], where=state.get("location", ""))

    role = plan.role.strip() or state.get("role") or UNKNOWN_ROLE
    location = plan.location.strip() or state.get("location") or ""
    country = state.get("country") or plan.country_code.lower() or state.get("country_guess", "")

    assumptions = [a for a in plan.assumptions if not filter_note(a)]
    if answers:
        assumptions.append(f"After your answers, searched for '{role}' in '{location}'.")

    data = plan.model_dump(exclude={"role", "location", "country_code", "assumptions"})
    # keep the model's numbers inside sensible limits
    data["title_variants"] = [t for t in data["title_variants"] if t.strip()][:4] or [role]
    data["max_days_old"] = min(max(data["max_days_old"] or DEFAULT_DAYS_OLD, 7), MAX_DAYS_OLD)
    data["target_postings"] = min(max(data["target_postings"] or DEFAULT_TARGET, MIN_TARGET), MAX_TARGET)
    return {"search_plan": data, "role": role, "location": location, "country": country,
            "assumptions": assumptions, "warnings": warnings}


PLAN_FIELDS = ("title_variants", "where", "max_days_old", "target_postings")


def parse_plan_edits(text: str) -> dict:
    """'where=Pune; days=60; titles=data analyst, bi analyst' -> dict. Anything else is ignored."""
    edits = {}
    for part in (text or "").split(";"):
        key, separator, value = part.partition("=")
        key, value = key.strip().lower(), value.strip()
        if not separator:
            continue
        if key == "where":
            edits["where"] = value
        elif key == "titles" and value:
            edits["title_variants"] = [t.strip() for t in value.split(",") if t.strip()]
        elif key == "days" and value.isdigit():
            edits["max_days_old"] = min(max(int(value), 1), MAX_DAYS_OLD)
    return edits


def review_plan(state: AgentState):
    """Second pause: approve or edit the plan before spending API calls."""
    plan = dict(state["search_plan"])
    reply = interrupt({"type": "plan", "plan": {k: plan[k] for k in PLAN_FIELDS}})
    edits = parse_plan_edits(reply) if isinstance(reply, str) else (reply or {})
    changed = {k: v for k, v in edits.items() if k in PLAN_FIELDS and v != plan[k]}
    if not changed:
        return {}
    plan.update(changed)
    return {"search_plan": plan, "assumptions": [f"The user edited the search plan: {changed}."]}


def agent_llm():
    """The model that is allowed to call the search tool."""
    return with_fallback([m.bind_tools([search_jobs])
                          for m in (model, fallback_model) if m is not None])


def keyword_match(title: str, wanted: list[str]) -> bool:
    words = set(title.split())
    return any(set(normalise(w).split()) <= words for w in wanted)


def screen_relevance(state: AgentState, postings: list[dict]) -> dict:
    """Judge each distinct title once. Cheaper than judging every posting."""
    verdicts = dict(state.get("title_verdicts", {}))
    new = sorted({normalise(p["title"]) for p in postings} - verdicts.keys())
    warnings = []
    for start in range(0, len(new), TITLE_BATCH):
        batch = new[start:start + TITLE_BATCH]
        user = json.dumps({"role": state["role"], "seniority": state.get("seniority"),
                           "titles": {i: t for i, t in enumerate(batch, 1)}})
        try:
            keep = set(ask_model(RelevanceResult, RELEVANCE_PROMPT, user).relevant_numbers)
            verdicts |= {t: i in keep for i, t in enumerate(batch, 1)}
        except Exception as exc:
            warnings.append(f"Relevance screening fell back to keyword matching ({short_error(exc)}).")
            wanted = [state["role"], *state["search_plan"]["title_variants"]]
            verdicts |= {t: keyword_match(t, wanted) for t in batch}
    relevant = [p["id"] for p in postings if verdicts.get(normalise(p["title"]))]
    return {"title_verdicts": verdicts, "relevant_ids": relevant, "warnings": warnings}


def fetch_postings(state: AgentState):
    """Tool calls + dedupe: the model decides which searches to run with search_jobs."""
    if state["role"] == UNKNOWN_ROLE:
        return {"postings": [], "relevant_ids": [], "country_supported": False,
                "warnings": ["No job title could be determined, so nothing was searched."]}
    if state["country"] not in COUNTRIES:
        return {"postings": [], "relevant_ids": [], "country_supported": False,
                "warnings": [f"No job data available for country '{state['country']}'."]}

    plan, country = state["search_plan"], state["country"]
    postings = list(state.get("postings", []))
    logs, warnings, model_failed = [], [], False
    brief_plan = {k: plan[k] for k in PLAN_FIELDS}
    messages = [SystemMessage(content=FETCH_PROMPT), HumanMessage(content=json.dumps(brief_plan))]

    try:
        model_with_tools = agent_llm()
        for _ in range(MAX_TOOL_CALLS):
            reply = model_with_tools.invoke(messages)
            if not reply.tool_calls:
                break
            messages.append(reply)
            for call in reply.tool_calls:
                # every tool call needs a reply, even the ones we refuse
                if len(logs) >= MAX_TOOL_CALLS:
                    messages.append(ToolMessage("Search budget used up.", tool_call_id=call["id"]))
                    continue
                title = str(call["args"].get("title", "")).lower()
                if title in {entry["title"].lower() for entry in logs}:
                    messages.append(ToolMessage("Already searched that title.", tool_call_id=call["id"]))
                    continue
                args = {**call["args"], "plan": plan, "country": country}
                try:
                    result = search_jobs.invoke({**call, "args": args})
                except Exception as exc:  # bad arguments from the model
                    messages.append(ToolMessage(f"Invalid call: {exc}", tool_call_id=call["id"]))
                    continue
                messages.append(result)
                postings = dedupe(postings + result.artifact["postings"])
                logs.append(result.artifact["log"])
            if len(postings) >= plan["target_postings"] or len(logs) >= MAX_TOOL_CALLS:
                break
    except Exception as exc:
        model_failed = True
        warnings.append(f"Model-driven search failed ({type(exc).__name__}).")

    # if the model failed or called nothing, run the rest of the plan ourselves
    if model_failed or not logs:
        warnings.append("Ran the remaining search plan directly, without the model.")
        searched = {entry["title"].lower() for entry in logs}
        for title in plan["title_variants"]:
            if title.lower() not in searched:
                _, artifact = run_search(plan, country, title, pages=1)
                postings = dedupe(postings + artifact["postings"])
                logs.append(artifact["log"])

    warnings += sorted({f"Job search problem: {e['error']}" for e in logs if "error" in e})
    screened = screen_relevance(state, postings)
    return {"country_supported": True, "postings": postings, "search_log": logs,
            "title_verdicts": screened["title_verdicts"], "relevant_ids": screened["relevant_ids"],
            "warnings": warnings + screened["warnings"]}


def broaden_search(state: AgentState):
    """A fixed ladder, so behaviour is predictable: first more titles and older ads,
    then a wider area."""
    retry = state.get("retry_count", 0) + 1
    plan = dict(state["search_plan"])
    found = len(state.get("relevant_ids", []))
    if retry == 1:
        extra = [t for t in plan.get("broader_titles", []) if t not in plan["title_variants"]]
        plan["title_variants"] = (plan["title_variants"] + extra)[:6]
        plan["max_days_old"] = min(max(plan["max_days_old"] * 2, 60), MAX_DAYS_OLD)
        change = f"added titles {extra or 'none'} and included ads up to {plan['max_days_old']} days old"
    else:
        plan["max_days_old"] = MAX_DAYS_OLD
        wider = plan.get("broader_where", "")
        change = f"included ads up to {MAX_DAYS_OLD} days old"
        if plan["where"] and wider != plan["where"]:
            change += f" and widened the area from '{plan['where']}' to '{wider or 'the whole country'}'"
            plan["where"] = wider
            plan["location_widened"] = True
    note = f"Only {found} relevant postings, so retry {retry} {change}."
    return {"search_plan": plan, "retry_count": retry, "retries": [note]}


# ---- Assignment step 4: analyse the market, in batches -----------------------
def relevant_postings(state: AgentState) -> list[dict]:
    wanted = set(state.get("relevant_ids", []))
    return [p for p in state.get("postings", []) if p["id"] in wanted]


def analyse_batch(payload: dict):
    """Extract skills from one batch of postings. Many of these run in parallel."""
    batch = payload["batch"]
    # short numbers instead of long ids: fewer tokens and fewer copy mistakes
    texts = {i: f"{p['title']}. {p['description'][:800]}" for i, p in enumerate(batch, 1)}
    found, error = {}, None
    for _ in range(2):  # models sometimes skip postings: ask once more for those
        missing = {i: text for i, text in texts.items() if i not in found}
        if not missing:
            break
        try:
            result = ask_model(BatchExtraction, EXTRACT_PROMPT, json.dumps(missing, ensure_ascii=False))
        except Exception as exc:
            error = None if found else short_error(exc)
            break
        found |= {item.number: item for item in result.postings if item.number in missing}

    skills, required, preferred, dropped = {}, {}, {}, 0
    for number, item in found.items():
        kept = [s for s in item.skills if grounded(s, texts[number])]
        dropped += len(item.skills) - len(kept)
        posting_id = batch[number - 1]["id"]
        skills[posting_id], required[posting_id], preferred[posting_id] = kept, item.required, item.preferred
    return {"batch_results": [{"index": payload["index"], "skills": skills, "required": required,
                               "preferred": preferred, "dropped": dropped, "error": error}]}


def merge_analysis(state: AgentState):
    """Merge the batches and calculate every number. No LLM here."""
    postings = relevant_postings(state)
    results = state.get("batch_results", [])
    skills_by_id, required, preferred = {}, {}, {}
    for result in results:
        skills_by_id |= result["skills"]
        required |= result.get("required", {})
        preferred |= result.get("preferred", {})

    warnings, assumptions = [], []
    if len(postings) < MIN_RELEVANT:
        warnings.append(f"Only {len(postings)} relevant postings after {state.get('retry_count', 0)} broadening "
                        f"retries (wanted at least {MIN_RELEVANT}); treat the findings with caution.")
    failed = [r for r in results if r["error"]]
    if failed:
        warnings.append(f"Skill extraction failed for {len(failed)} of {len(results)} batches "
                        f"({failed[0]['error']}); skill shares use the other batches only.")
    if len(skills_by_id) < len(postings):
        assumptions.append(f"Skills were read from {len(skills_by_id)} of {len(postings)} relevant ads; "
                           f"the model returned nothing for the rest. Skill shares use the ads read.")
    dropped = sum(r["dropped"] for r in results)
    if dropped:
        assumptions.append(f"Discarded {dropped} extracted skill mentions not found in the ad text.")

    # one currency for the whole brief
    local = COUNTRIES.get(state.get("country"), "USD")
    currency, rate = local, 1.0
    wanted = state.get("currency")
    if wanted and wanted != local:
        quote = get_rate(local, wanted)
        if quote:
            rate, currency = quote[0], wanted
            assumptions.append(f"Converted {local} to {wanted} at {quote[0]:.4f} (ECB rate of {quote[1]}).")
        else:
            warnings.append(f"No {local}->{wanted} exchange rate available; pay is shown in {local}.")

    pay = pay_stats(postings, local, rate)
    if pay["excluded_predicted"]:
        assumptions.append(f"Excluded {pay['excluded_predicted']} salaries that Adzuna estimated "
                           f"rather than the employer stating them.")
    if pay["excluded_unusable"]:
        assumptions.append(f"Excluded {pay['excluded_unusable']} salaries with an implausible value "
                           f"or unclear pay period.")
    if pay["n_disclosed"]:
        assumptions.append("Pay is the midpoint of each ad's range, per year "
                           "(hourly x 2080, daily x 260, weekly x 52, monthly x 12).")
    if pay["top_employer"]:
        warnings.append(f"{pay['top_employer']} supplies {pay['top_employer_share']:.0%} of the pay figures; "
                        f"without them the median is "
                        f"{money(pay['median_excluding_top_employer'], currency)}.")
    if pay["outlier_ids"]:
        one = len(pay["outlier_ids"]) == 1
        warnings.append(f"{len(pay['outlier_ids'])} {'ad states' if one else 'ads state'} pay above "
                        f"{OUTLIER_MULTIPLE} times the median; kept and marked in the evidence.")
    if postings and pay["n_disclosed"] < MIN_PAY_FOR_BAND:
        warnings.append(f"Too few ads state pay to give a reliable figure: {pay['n_disclosed']} of "
                        f"{len(postings)}.")

    # the job board's own count for the main title, latest search area: used by the outlook rule
    plan = state.get("search_plan", {})
    log = [e for e in state.get("search_log", []) if "count" in e]
    primary = (plan.get("title_variants") or [state.get("role", "")])[0]
    counts = [e["count"] for e in log if e["title"].lower() == primary.lower()]
    if not counts and log:  # the model searched a different wording: use its first search
        counts, primary = [log[0]["count"]], log[0]["title"]
    reported = counts[-1] if counts else 0

    total = len(state.get("postings", []))
    share = len(postings) / total if total else 0
    stats = {
        "demand": demand_stats(postings, datetime.now(timezone.utc)),
        "pay": pay,
        "skills": {"postings_analysed": len(skills_by_id), "analysed_ids": list(skills_by_id),
                   "top": [r for r in count_skills(skills_by_id, required, preferred)
                           if r["count"] >= MIN_SKILL_ADS][:12]},
        "currency": currency,
        "titles": title_stats(postings),
        "reported_matches": reported,
        "estimated_open_ads": max(round(reported * share), len(postings)),
    }
    warnings += filter_warnings(state, postings)
    return {"stats": stats, "warnings": warnings, "assumptions": assumptions}


# ---- Assignment step 5: generate the market brief ----------------------------
def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def classify_employers(postings: list[dict]) -> tuple[list[dict], list[str]]:
    """One batched call for all the unique employers. (profiles, warnings)"""
    employers = {}
    for p in postings:
        if p["company"]:
            employers.setdefault(p["company"], p["description"][:200])
    if not employers:
        return [], []
    try:
        result = ask_model(EmployerBatch, EMPLOYER_PROMPT, json.dumps(employers, ensure_ascii=False))
    except Exception as exc:
        return [], [f"Employer types are not shown because the model failed ({short_error(exc)})."]
    return [profile.model_dump() for profile in result.employers], []


def write_narrative(facts: str, fallback: BriefNarrative) -> tuple[BriefNarrative, list[str]]:
    """Ask for the prose, and reject it if it contains a number that is not in the facts."""
    feedback = ""
    for _ in range(2):
        try:
            narrative = ask_model(BriefNarrative, NARRATE_PROMPT, facts + feedback)
        except Exception as exc:
            return fallback, [f"Used a template summary because the model failed ({short_error(exc)})."]
        prose = " ".join([narrative.summary, *narrative.talking_points])
        invented = numbers_in(prose) - numbers_in(facts)
        if not invented:
            return narrative, []
        feedback = (f"\n\nYour previous draft used numbers that are not in the facts: "
                    f"{sorted(invented)}. Rewrite it without them.")
    return fallback, ["Used a template summary because the model kept introducing unsupported numbers."]


def write_brief(state: AgentState):
    """Assemble the brief: numbers from Python, sentences from the LLM."""
    stats, plan = state["stats"], state.get("search_plan", {})
    pay, currency = stats["pay"], stats["currency"]
    role, location = state["role"], state["location"]
    seniority, work_mode = state.get("seniority", ""), state.get("work_mode", "")
    postings = relevant_postings(state)
    by_id = {p["id"]: p for p in postings}
    widened = plan.get("location_widened", False)
    days = plan.get("max_days_old", DEFAULT_DAYS_OLD)

    insights = build_insights(stats, by_id, widened=widened)
    profiles, warnings = classify_employers(postings)
    agency = agency_stats(postings, profiles)
    agency_finding = agency_insight(agency, by_id)
    if agency_finding:
        insights.append(agency_finding)

    rating, reason = hiring_outlook(stats, days, seniority)
    title, title_evidence = recommended_title(stats["titles"], role, seniority, len(postings))
    # skills the ads call required come first, then the most common
    lead = [s["skill"] for s in sorted(stats["skills"]["top"], key=lambda s: s["kind"] != "must_have")][:5]
    band = salary_band(stats, by_id, widened)
    pay_numbers = salary_stats(stats)
    pay_note = (f"Offer {band.display}, the middle 50% of {pay['n_disclosed']} ads that state pay."
                if band else pay_numbers.hidden_reason)
    metrics = key_metrics(stats, by_id, band, widened)
    tips = stand_out_tips(postings, stats, agency, work_mode)

    if postings:
        facts = json.dumps({
            "role": role, "location": location, "seniority": seniority, "work_mode": work_mode,
            "key_numbers": [f"{m.label}: {m.display_value} ({m.sample_note})" for m in metrics],
            "findings": [{"finding": i.statement, "confidence": i.confidence} for i in insights],
            "job_title": title, "salary_advice": pay_note,
            "outlook_rating": rating, "outlook_evidence": reason,
            "lead_skills": lead, "ways_to_stand_out": tips,
        }, ensure_ascii=False)
        template = BriefNarrative(
            summary=f"Market view for {role} in {location}. " + " ".join(i.statement for i in insights[:2]),
            talking_points=[f"Hiring outlook: {rating}. {reason}", f"Advertise the role as {title}.",
                            pay_note, f"Lead with: {', '.join(lead) or 'not enough data on skills'}."])
        narrative, failed = write_narrative(facts, template)
        warnings += failed
    else:  # nothing to write about, so do not ask the model
        nothing = (f"No relevant job postings were retrieved for {role} in {location}, so no "
                   f"market conclusions can be drawn. See the run notes for what was searched.")
        narrative = BriefNarrative(summary=nothing, talking_points=[nothing])

    warnings = list(dict.fromkeys(state.get("warnings", []) + warnings))
    skills, skills_note = skill_stats(stats)
    competitors, competitors_note = competitor_rows(postings, stats, agency["types"])
    posted = sorted(p["created"][:10] for p in postings if p["created"])
    today = date.today().isoformat()
    analysed = stats["skills"]["postings_analysed"]

    brief = MarketBrief(
        title=brief_title(role, location, seniority, work_mode),
        meta_line=(f"Market brief · {short_date(today)} · ads from the last {days} days · source: Adzuna"),
        role=role, location=location, seniority=seniority, work_mode=work_mode, generated_on=today,
        hiring_outlook=HiringOutlook(rating=rating, reason=reason),
        key_metrics=metrics,
        # the page shows only mismatches with the request; run notes keep every warning
        warnings=data_notes(state, postings, widened)
                 + [w for w in state.get("warnings", []) if "exchange rate" in w],
        recommendations=Recommendation(
            job_title=title, title_evidence=title_evidence, salary_band=band, salary_note=pay_note,
            lead_skills=lead, stand_out_tips=tips),
        talking_points=[p.strip() for p in narrative.talking_points if p.strip()][:4],
        salary_stats=pay_numbers, skills=skills, skills_note=skills_note,
        competitors=competitors, competitors_note=competitors_note,
        agency_note=agency_finding.statement if agency_finding else None,
        titles=[TitleStat(title=t["title"], ads=t["ads"], share=t["share"],
                          share_display=f"{t['share']:.0%}") for t in stats["titles"]],
        insights=insights, ads=ad_rows(postings, stats),
        run_notes=RunNotes(
            timeline=build_timeline(
                state, f"{len(state.get('postings', []))} ads fetched, {len(postings)} relevant, "
                       f"{analysed} read for skills, {pay['n_disclosed']} with stated pay.",
                filter_warnings(state, postings)),
            questions_and_answers=state.get("clarifying_qa", []),
            searches=state.get("search_log", []),
            postings_fetched=len(state.get("postings", [])), postings_relevant=len(postings),
            postings_analysed_for_skills=analysed, postings_with_pay=pay["n_disclosed"],
            broadening_retries=state.get("retry_count", 0),
            assumptions=without_repeats(state.get("assumptions", [])), warnings=warnings),
        data_window=DataWindow(source="Adzuna", oldest_ad=posted[0] if posted else "",
                               newest_ad=posted[-1] if posted else "", fetched_on=today, max_days_old=days),
        summary=short_summary(narrative.summary, reason),
    )
    return {"brief": brief.model_dump()}


# ---- follow-up questions about a finished brief (not a graph node) ------------
NOT_IN_BRIEF = "I don't have that in this brief."


def answer_question(thread_id: str, question: str) -> str:
    """One model call over the brief kept in this thread's state. No job searches."""
    brief = workflow.get_state(run_config(thread_id)).values.get("brief")
    if not brief or not question.strip():
        return NOT_IN_BRIEF
    context = json.dumps(brief, ensure_ascii=False)
    try:
        reply = ask_model(BriefAnswer, ASK_PROMPT, f"BRIEF:\n{context}\n\nQUESTION: {question.strip()}")
    except Exception as exc:
        return f"The question could not be answered ({short_error(exc)})."
    # the same guard as the brief itself: no number that the brief does not contain
    if not reply.found or numbers_in(reply.answer) - numbers_in(context):
        return NOT_IN_BRIEF
    return reply.answer.strip() or NOT_IN_BRIEF


# =============================================================================
# STEP 6: ROUTER FUNCTIONS (the conditional edges)
# =============================================================================
def route_after_clarity(state: AgentState) -> Literal["ask_user", "plan_search"]:
    return "ask_user" if state.get("pending_questions") else "plan_search"


def route_after_plan(state: AgentState) -> Literal["review_plan", "fetch_postings"]:
    return "review_plan" if state.get("approve_plan") else "fetch_postings"


def route_enough(state: AgentState):
    """"Enough postings?": broaden and fetch again (at most twice), or analyse in batches."""
    stop = (len(state.get("relevant_ids", [])) >= MIN_RELEVANT
            or state.get("retry_count", 0) >= MAX_RETRIES
            or any(entry.get("fatal") for entry in state.get("search_log", []))  # bad credentials
            or not state.get("country_supported", True))
    if not stop:
        return "broaden_search"

    postings = relevant_postings(state)
    if not postings:
        return "merge_analysis"
    # Send: one analyse_batch run per BATCH_SIZE postings, all in parallel
    return [Send("analyse_batch", {"batch": postings[i:i + BATCH_SIZE], "index": i // BATCH_SIZE})
            for i in range(0, len(postings), BATCH_SIZE)]


# =============================================================================
# STEP 7: BUILD THE GRAPH
# =============================================================================
graph = StateGraph(AgentState)

graph.add_node("intake", intake)
graph.add_node("check_clarity", check_clarity)
graph.add_node("ask_user", ask_user)
graph.add_node("plan_search", plan_search)
graph.add_node("review_plan", review_plan)
graph.add_node("fetch_postings", fetch_postings)
graph.add_node("broaden_search", broaden_search)
graph.add_node("analyse_batch", analyse_batch)
graph.add_node("merge_analysis", merge_analysis)
graph.add_node("write_brief", write_brief)

graph.add_edge(START, "intake")
graph.add_edge("intake", "check_clarity")
# decision 1: request clear?
graph.add_conditional_edges("check_clarity", route_after_clarity)
graph.add_edge("ask_user", "plan_search")          # resume with the answers
graph.add_conditional_edges("plan_search", route_after_plan)
graph.add_edge("review_plan", "fetch_postings")
# decision 2: enough postings?
graph.add_conditional_edges("fetch_postings", route_enough,
                            ["broaden_search", "analyse_batch", "merge_analysis"])
graph.add_edge("broaden_search", "fetch_postings")  # fetch again
graph.add_edge("analyse_batch", "merge_analysis")
graph.add_edge("merge_analysis", "write_brief")
graph.add_edge("write_brief", END)

# short-term memory: the checkpointer keeps a paused run, one per thread_id
checkpointer = MemorySaver()

# long-term memory: a Store on SQLite keeps preferences between runs
connection = sqlite3.connect(MEMORY_DB, check_same_thread=False, isolation_level=None)
store = SqliteStore(connection)
store.setup()

workflow = graph.compile(checkpointer=checkpointer, store=store)


def run_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id},
            "max_concurrency": MAX_CONCURRENCY}


# =============================================================================
# STEP 8: RUN FROM THE TERMINAL     python backend.py "Data Analyst" "Bangalore"
# =============================================================================
def ask_in_terminal(payload: dict):
    """Turn one interrupt into the value the graph is resumed with."""
    if payload["type"] == "plan":
        print("\nSearch plan:")
        for key, value in payload["plan"].items():
            print(f"  {key}: {value}")
        return input("Press Enter to approve, or edit like  where=Pune; days=60; titles=a, b\n> ")
    print("\nI need a bit more detail:")
    return [input(f"  {question}\n  > ") for question in payload["questions"]]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # non-ASCII text on Windows consoles
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("role")
    parser.add_argument("location")
    parser.add_argument("--seniority")
    parser.add_argument("--work-mode", choices=["remote", "hybrid", "on-site"])
    parser.add_argument("--currency", help="report pay in this currency, e.g. USD; 'local' forgets it")
    parser.add_argument("--country", help="two-letter country code, if you want to force one")
    parser.add_argument("--details", help="anything else about the role")
    parser.add_argument("--user", dest="user_id", default="default", help="whose preferences to use")
    parser.add_argument("--approve-plan", action="store_true", help="review the search plan first")
    parser.add_argument("--save", metavar="FOLDER", help="write JSON, Markdown and evidence here")
    args = parser.parse_args()
    request = {k: v for k, v in vars(args).items() if k != "save"}

    if problem := setup_problem():
        raise SystemExit(f"Setup problem: {problem}")

    config = run_config(str(uuid.uuid4()))
    print("Working...")
    result = workflow.invoke(request, config)
    while "__interrupt__" in result:
        answer = ask_in_terminal(result["__interrupt__"][0].value)
        result = workflow.invoke(Command(resume=answer), config)  # same thread: resumes

    print("\n" + to_markdown(result["brief"]))
    if args.save:
        print(f"Saved to {save_run(args.save, result)}")
