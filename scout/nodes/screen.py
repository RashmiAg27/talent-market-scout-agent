"""Which postings are relevant, are there enough, and if not, how to widen the search."""
import json

from scout.config import MAX_DAYS_OLD, MAX_RETRIES, MIN_RELEVANT, TITLE_BATCH
from scout.dedupe import normalise
from scout.llm import LLMError
from scout.prompts import RELEVANCE
from scout.schemas import RelevanceResult


def _keyword_match(title: str, wanted: list[str]) -> bool:
    words = set(title.split())
    return any(set(normalise(w).split()) <= words for w in wanted)


def make_screen_relevance(llm):
    def screen_relevance(state):
        """Judge each distinct title once. Cheaper than judging every posting."""
        verdicts = dict(state.get("title_verdicts", {}))
        postings = state.get("postings", [])
        new = sorted({normalise(p["title"]) for p in postings} - verdicts.keys())
        warnings = []
        for start in range(0, len(new), TITLE_BATCH):
            batch = new[start:start + TITLE_BATCH]
            user = json.dumps({"role": state["role"], "seniority": state.get("seniority"),
                               "titles": {i: t for i, t in enumerate(batch, 1)}})
            try:
                keep = set(llm.structured(RelevanceResult, RELEVANCE, user).relevant_numbers)
                verdicts |= {t: i in keep for i, t in enumerate(batch, 1)}
            except LLMError as exc:
                warnings.append(f"Relevance screening fell back to keyword matching ({exc}).")
                wanted = [state["role"], *state["search_plan"]["title_variants"]]
                verdicts |= {t: _keyword_match(t, wanted) for t in batch}
        relevant = [p["id"] for p in postings if verdicts.get(normalise(p["title"]))]
        return {"title_verdicts": verdicts, "relevant_ids": relevant, "warnings": warnings}

    return screen_relevance


def route_enough(state) -> str:
    """Conditional edge: enough postings, or broaden and fetch again (at most twice)."""
    if len(state.get("relevant_ids", [])) >= MIN_RELEVANT:
        return "prepare_analysis"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "prepare_analysis"
    if any(entry.get("fatal") for entry in state.get("search_log", [])):
        return "prepare_analysis"  # bad credentials: searching again cannot help
    if not state.get("country_supported", True):
        return "prepare_analysis"
    return "broaden_search"


def broaden_search(state):
    """Fixed ladder so the behaviour is predictable: first more titles and older ads,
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
    return {"search_plan": plan, "retry_count": retry, "assumptions": [note]}
