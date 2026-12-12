"""Batched skill extraction (run in parallel with Send), then the statistics."""
import json
from datetime import datetime, timezone

from langgraph.types import Send

from scout.config import BATCH_SIZE, COUNTRIES, MIN_RELEVANT
from scout.llm import LLMError
from scout.prompts import EXTRACT
from scout.schemas import BatchExtraction
from scout.skills import grounded
from scout.stats import demand_stats, pay_stats, skill_stats


def relevant_postings(state) -> list[dict]:
    wanted = set(state.get("relevant_ids", []))
    return [p for p in state.get("postings", []) if p["id"] in wanted]


def prepare_analysis(state):
    n = len(state.get("relevant_ids", []))
    if n >= MIN_RELEVANT:
        return {}
    return {"warnings": [f"Only {n} relevant postings after {state.get('retry_count', 0)} broadening "
                         f"retries (wanted at least {MIN_RELEVANT}); treat the findings with caution."]}


def fan_out(state):
    """One parallel extract_batch run per BATCH_SIZE postings."""
    postings = relevant_postings(state)
    if not postings:
        return "aggregate_stats"
    return [Send("extract_batch", {"batch": postings[i:i + BATCH_SIZE], "index": i // BATCH_SIZE})
            for i in range(0, len(postings), BATCH_SIZE)]


def make_extract_batch(llm):
    def extract_batch(payload):
        batch = payload["batch"]
        # short numbers instead of long ids: fewer tokens and fewer copy mistakes
        texts = {i: f"{p['title']}. {p['description'][:800]}" for i, p in enumerate(batch, 1)}
        try:
            result = llm.structured(BatchExtraction, EXTRACT, json.dumps(texts, ensure_ascii=False))
        except LLMError as exc:
            return {"batch_results": [{"index": payload["index"], "skills": {}, "dropped": 0,
                                       "error": str(exc)}]}
        skills, dropped = {}, 0
        for item in result.postings:
            if item.number not in texts:
                continue
            kept = [s for s in item.skills if grounded(s, texts[item.number])]
            dropped += len(item.skills) - len(kept)
            skills[batch[item.number - 1]["id"]] = kept
        return {"batch_results": [{"index": payload["index"], "skills": skills, "dropped": dropped,
                                   "error": None}]}

    return extract_batch


def make_aggregate_stats(rate_provider):
    def aggregate_stats(state):
        postings = relevant_postings(state)
        results = state.get("batch_results", [])
        skills_by_id = {}
        for result in results:
            skills_by_id |= result["skills"]

        warnings, assumptions = [], []
        failed = [r for r in results if r["error"]]
        if failed:
            warnings.append(f"Skill extraction failed for {len(failed)} of {len(results)} batches "
                            f"({failed[0]['error']}); skill shares use the other batches only.")
        dropped = sum(r["dropped"] for r in results)
        if dropped:
            assumptions.append(f"Discarded {dropped} extracted skill mentions not found in the ad text.")

        local = COUNTRIES.get(state.get("country"), "USD")
        currency, rate = local, 1.0
        wanted = state.get("currency")
        if wanted and wanted != local:
            quote = rate_provider(local, wanted)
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

        # "reported matches": the board's own count for the main title, latest search area
        plan = state.get("search_plan", {})
        primary = (plan.get("title_variants") or [state.get("role", "")])[0]
        counts = [e["count"] for e in state.get("search_log", [])
                  if "count" in e and e["title"].lower() == primary.lower()]
        if not counts:  # the model searched a different wording: use its first search
            counts = [e["count"] for e in state.get("search_log", []) if "count" in e][:1]
            primary = next((e["title"] for e in state.get("search_log", []) if "count" in e), primary)
        reported = counts[-1] if counts else 0
        total = len(state.get("postings", []))
        share = len(postings) / total if total else 0
        stats = {
            "demand": demand_stats(postings, datetime.now(timezone.utc)),
            "pay": pay,
            "skills": skill_stats(skills_by_id),
            "currency": currency,
            "primary_title": primary,
            "reported_matches": reported,
            "estimated_open_ads": max(round(reported * share), len(postings)),
        }
        return {"stats": stats, "warnings": warnings, "assumptions": assumptions}

    return aggregate_stats
