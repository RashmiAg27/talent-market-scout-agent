"""Plan the search and fetch postings through tool calls."""
import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from scout.config import (COUNTRIES, DEFAULT_DAYS_OLD, DEFAULT_TARGET, MAX_DAYS_OLD, MAX_TARGET,
                          MAX_TOOL_CALLS, MAX_TOOL_ROUNDS, UNKNOWN_ROLE)
from scout.dedupe import dedupe
from scout.llm import LLMError
from scout.prompts import FETCH, PLAN
from scout.schemas import SearchPlan


def make_plan_search(llm):
    def plan_search(state):
        request = {k: state.get(k) for k in ("role", "location", "country", "seniority", "work_mode")}
        warnings = []
        try:
            plan = llm.structured(SearchPlan, PLAN, json.dumps(
                {"request": request, "clarifications": state.get("clarifying_qa", [])}))
        except LLMError as exc:
            warnings.append(f"Planner unavailable ({exc}); used the role and location as given.")
            plan = SearchPlan(title_variants=[state["role"]], where=state["location"])

        data = plan.model_dump()
        # Keep the model's numbers inside sensible limits.
        data["title_variants"] = [t for t in data["title_variants"] if t.strip()][:4] or [state["role"]]
        data["max_days_old"] = min(max(data["max_days_old"] or DEFAULT_DAYS_OLD, 7), MAX_DAYS_OLD)
        data["target_postings"] = min(max(data["target_postings"] or DEFAULT_TARGET, 50), MAX_TARGET)
        return {"search_plan": data, "warnings": warnings}

    return plan_search


def make_fetch_postings(llm, search_tool):
    def fetch_postings(state):
        plan, country = state["search_plan"], state["country"]
        if state["role"] == UNKNOWN_ROLE:
            return {"postings": [], "country_supported": False,
                    "warnings": ["No job title could be determined, so nothing was searched."]}
        if country not in COUNTRIES:
            return {"postings": [], "country_supported": False,
                    "warnings": [f"No job data available for country '{country}'."]}

        found = {"postings": list(state.get("postings", []))}
        logs, warnings, model_failed = [], [], False

        def run(call) -> ToolMessage:
            # The model picks titles and pages. Area, dates and country always come from
            # the plan, so it cannot silently search somewhere the user did not ask for.
            args = {**call["args"], "where": plan["where"],
                    "max_days_old": plan["max_days_old"], "country": country}
            message = search_tool.invoke({**call, "args": args})
            found["postings"] = dedupe(found["postings"] + message.artifact["postings"])
            logs.append(message.artifact["log"])
            return message

        brief_plan = {k: plan[k] for k in ("title_variants", "where", "max_days_old", "target_postings")}
        messages = [SystemMessage(FETCH), HumanMessage(json.dumps(brief_plan))]
        try:
            model = llm.with_tools([search_tool])
            for _ in range(MAX_TOOL_ROUNDS):
                reply = model.invoke(messages)
                if not reply.tool_calls:
                    break
                messages.append(reply)
                for call in reply.tool_calls:
                    # every tool call needs a matching reply, even the ones we refuse
                    if len(logs) >= MAX_TOOL_CALLS:
                        messages.append(ToolMessage("Search budget used up.", tool_call_id=call["id"]))
                        continue
                    try:
                        messages.append(run(call))
                    except Exception as exc:  # bad arguments from the model
                        messages.append(ToolMessage(f"Invalid call: {exc}", tool_call_id=call["id"]))
                if len(found["postings"]) >= plan["target_postings"] or len(logs) >= MAX_TOOL_CALLS:
                    break
        except Exception as exc:
            model_failed = True
            warnings.append(f"Model-driven search failed ({type(exc).__name__}).")

        if model_failed or not logs:  # run whatever part of the plan is still missing
            warnings.append("Ran the remaining search plan directly, without the model.")
            pages = -(-plan["target_postings"] // (50 * len(plan["title_variants"])))
            searched = {entry["title"].lower() for entry in logs}
            missing = [t for t in plan["title_variants"] if t.lower() not in searched]
            for i, title in enumerate(missing):
                run({"name": search_tool.name, "id": f"direct-{i}", "type": "tool_call",
                     "args": {"title": title, "pages": pages}})

        warnings += sorted({f"Job search problem: {entry['error']}" for entry in logs if "error" in entry})
        return {"postings": found["postings"], "search_log": logs, "warnings": warnings}

    return fetch_postings


PLAN_FIELDS = ("title_variants", "where", "max_days_old", "target_postings")


def parse_plan_edits(text: str) -> dict:
    """'where=Pune; days=60; titles=data analyst, bi analyst' -> dict. Anything else is ignored."""
    edits = {}
    for part in (text or "").split(";"):
        key, sep, value = part.partition("=")
        key, value = key.strip().lower(), value.strip()
        if not sep:
            continue
        if key == "where":
            edits["where"] = value
        elif key == "titles" and value:
            edits["title_variants"] = [t.strip() for t in value.split(",") if t.strip()]
        elif key == "days" and value.isdigit():
            edits["max_days_old"] = min(max(int(value), 1), MAX_DAYS_OLD)
    return edits


def review_plan(state):
    """Second human-in-the-loop pause: approve or edit the plan before spending API calls."""
    plan = dict(state["search_plan"])
    reply = interrupt({"type": "plan", "plan": {k: plan[k] for k in PLAN_FIELDS}})
    edits = parse_plan_edits(reply) if isinstance(reply, str) else (reply or {})
    changed = {k: v for k, v in edits.items() if k in PLAN_FIELDS and v != plan[k]}
    if not changed:
        return {}
    plan.update(changed)
    return {"search_plan": plan, "assumptions": [f"The user edited the search plan: {changed}."]}


def route_after_plan(state) -> str:
    return "review_plan" if state.get("approve_plan") else "fetch_postings"
