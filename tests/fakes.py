"""Offline stand-ins for the LLM and the Adzuna API, so tests need no keys."""
import json
from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage

from scout.schemas import (BatchExtraction, BriefNarrative, ClarityCheck, PostingSkills,
                           RelevanceResult, SearchPlan)


def posting(i: int, **overrides) -> dict:
    created = datetime.now(timezone.utc) - timedelta(days=i % 25)
    base = {
        "id": str(i), "title": "Data Analyst", "company": f"Company {i % 12}",
        "location": f"Area {i}", "description": "We need SQL, Excel and Python skills.",
        "created": created.strftime("%Y-%m-%dT%H:%M:%SZ"), "url": f"https://example.test/{i}",
        "salary_min": 600000 + i * 1000, "salary_max": 800000 + i * 1000,
        "salary_is_predicted": False,
    }
    return base | overrides


class FakeClient:
    def __init__(self, postings):
        self.postings = postings
        self.calls = []

    def search(self, country, title, where="", max_days_old=30, pages=1):
        self.calls.append({"country": country, "title": title, "where": where,
                           "max_days_old": max_days_old, "pages": pages})
        return {"postings": self.postings[: pages * 50], "count": len(self.postings), "error": None}


class FakeToolModel:
    """First turn calls search_jobs, second turn says it is done."""

    def invoke(self, messages):
        if len(messages) > 2:
            return AIMessage("DONE")
        return AIMessage("", tool_calls=[{
            "name": "search_jobs", "id": "call-1",
            "args": {"title": "data analyst", "where": "Bangalore", "pages": 5}}])


class FakeLLM:
    def __init__(self, clear=True, handlers=None):
        self.clear = clear
        self.handlers = handlers or {}

    def structured(self, schema, system, user):
        if schema in self.handlers:
            return self.handlers[schema](user)
        if schema is ClarityCheck:
            answered = '"answer"' in user
            return ClarityCheck(
                is_clear=self.clear or answered, role="Data Analyst", location="Bangalore",
                country_code="in", questions=[] if (self.clear or answered) else ["Which city?"])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["data analyst"], where="Bangalore")
        if schema is RelevanceResult:
            return RelevanceResult(relevant_numbers=[int(n) for n in json.loads(user)["titles"]])
        if schema is BatchExtraction:
            return BatchExtraction(postings=[
                PostingSkills(number=int(n), skills=["SQL", "sql", "Python", "Kafka"])
                for n in json.loads(user)])
        if schema is BriefNarrative:
            return BriefNarrative(summary="Demand is visible.", outlook_reason="Several employers are hiring.",
                                  suggested_title="Data Analyst", title_rationale="Most common title.",
                                  lead_skills=["SQL", "Invented Skill"])
        raise AssertionError(f"unexpected schema {schema.__name__}")

    def with_tools(self, tools):
        return FakeToolModel()
