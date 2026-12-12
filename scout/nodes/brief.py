"""Assemble the brief. Numbers come from Python; the LLM only writes the prose, and any
number in that prose that is not in the facts gets the prose rejected."""
import json
import re
from datetime import date

from scout.config import MIN_PAY_FOR_BAND
from scout.llm import LLMError
from scout.prompts import NARRATE
from scout.rules import build_insights, hiring_outlook, money
from scout.schemas import (BriefNarrative, HiringOutlook, MarketBrief, Recommendation,
                           RunNotes, SalaryBand)


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def invented_numbers(narrative: BriefNarrative, facts: str) -> set[str]:
    prose = " ".join([narrative.summary, narrative.outlook_reason, narrative.title_rationale])
    return numbers_in(prose) - numbers_in(facts)


def template_narrative(role, location, insights, reason, skills) -> BriefNarrative:
    summary = f"Market view for {role} in {location}. " + " ".join(i.finding for i in insights[:2])
    return BriefNarrative(summary=summary, outlook_reason=reason, suggested_title=role,
                          title_rationale="Matches the requested role.", lead_skills=skills[:5])


def write_narrative(llm, facts: str, fallback: BriefNarrative) -> tuple[BriefNarrative, list[str]]:
    feedback = ""
    for _ in range(2):
        try:
            narrative = llm.structured(BriefNarrative, NARRATE, facts + feedback)
        except LLMError as exc:
            return fallback, [f"Used a template summary because the model failed ({exc})."]
        invented = invented_numbers(narrative, facts)
        if not invented:
            return narrative, []
        feedback = (f"\n\nYour previous draft used numbers that are not in the facts: "
                    f"{sorted(invented)}. Rewrite it without them.")
    return fallback, ["Used a template summary because the model kept introducing unsupported numbers."]


def make_write_brief(llm):
    def write_brief(state):
        stats, plan = state["stats"], state.get("search_plan", {})
        pay, currency = stats["pay"], stats["currency"]
        urls = {p["id"]: p["url"] for p in state.get("postings", [])}
        insights = build_insights(stats, urls, widened=plan.get("location_widened", False))
        rating, reason = hiring_outlook(stats, plan.get("max_days_old", 30))
        skill_names = [s["skill"] for s in stats["skills"]["top"][:10]]

        band, pay_note = None, "Too few ads state pay to recommend a band; check another salary source."
        if pay["n_disclosed"] >= MIN_PAY_FOR_BAND:
            band = SalaryBand(low=pay["p25"], median=pay["median"], high=pay["p75"],
                              currency=currency, based_on_postings=pay["n_disclosed"])
            pay_note = (f"Offer {money(band.low, currency)} to {money(band.high, currency)} a year, the "
                        f"middle 50% of {pay['n_disclosed']} ads that state pay.")

        facts = json.dumps({
            "role": state["role"], "location": state["location"], "seniority": state.get("seniority"),
            "findings": [{"finding": i.finding, "confidence": i.confidence} for i in insights],
            "salary_advice": pay_note,
            "outlook_rating": rating, "outlook_evidence": reason,
            "skills": skill_names,
        }, ensure_ascii=False)

        warnings = []
        if stats["demand"]["relevant"]:
            narrative, warnings = write_narrative(
                llm, facts, template_narrative(state["role"], state["location"], insights, reason, skill_names))
        else:
            narrative = BriefNarrative(
                summary=(f"No relevant job postings were retrieved for {state['role']} in "
                         f"{state['location']}, so no market conclusions can be drawn. "
                         f"See the run notes for what was searched."),
                outlook_reason=reason, suggested_title=state["role"],
                title_rationale="The requested title; there is no market data to improve on it.",
                lead_skills=[])

        lead = [s for s in narrative.lead_skills if s in skill_names][:5] or skill_names[:5]
        brief = MarketBrief(
            role=state["role"], location=state["location"], generated_on=date.today().isoformat(),
            summary=narrative.summary, insights=insights,
            recommendations=Recommendation(
                job_title=narrative.suggested_title or state["role"],
                title_rationale=narrative.title_rationale,
                salary_band=band, salary_note=pay_note, lead_skills=lead),
            hiring_outlook=HiringOutlook(rating=rating, reason=narrative.outlook_reason or reason),
            run_notes=RunNotes(
                questions_and_answers=state.get("clarifying_qa", []),
                searches=state.get("search_log", []),
                postings_fetched=len(state.get("postings", [])),
                postings_relevant=stats["demand"]["relevant"],
                postings_analysed_for_skills=stats["skills"]["postings_analysed"],
                broadening_retries=state.get("retry_count", 0),
                assumptions=list(dict.fromkeys(state.get("assumptions", []))),
                warnings=list(dict.fromkeys(state.get("warnings", []) + warnings))),
        )
        return {"brief": brief.model_dump()}

    return write_brief
