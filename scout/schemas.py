"""Pydantic models: what the LLM must fill in, and the shape of the final brief.

Numeric limits are enforced in Python rather than in these schemas, because not every
provider's structured-output mode accepts constraints such as maxItems.
"""
from typing import Literal

from pydantic import BaseModel, Field


# ---- filled in by the LLM --------------------------------------------------

class ClarityCheck(BaseModel):
    """Is the hiring request specific enough to search the job market?"""

    is_clear: bool = Field(description="False only if the ambiguity would materially change the search results")
    role: str = Field(description="Best-guess job title, even if unclear")
    location: str = Field(description="Best-guess location, even if unclear")
    country_code: str = Field(description="Two-letter ISO country code of the location, lowercase")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions, only when is_clear is false")
    assumptions: list[str] = Field(default_factory=list, description="Interpretations you made that the user did not state")


class SearchPlan(BaseModel):
    """How to search a jobs board for this request."""

    title_variants: list[str] = Field(description="2-4 job titles employers use for this role, most common first")
    where: str = Field(description="Place name for the jobs API; empty string to search the whole country")
    broader_titles: list[str] = Field(default_factory=list, description="Looser titles to try if results are too few")
    broader_where: str = Field(default="", description="Surrounding region to try if results are too few; empty for nationwide")
    max_days_old: int = Field(default=30, description="Only postings newer than this many days")
    target_postings: int = Field(default=250, description="How many postings to aim for")


class RelevanceResult(BaseModel):
    """Which numbered job titles are the requested role."""

    relevant_numbers: list[int]


class PostingSkills(BaseModel):
    number: int = Field(description="The posting's number")
    skills: list[str] = Field(description="Skills this ad explicitly asks for")


class BatchExtraction(BaseModel):
    """Skills for every posting in the batch."""

    postings: list[PostingSkills]


class BriefNarrative(BaseModel):
    """The written parts of the brief. All numbers must be copied from the facts."""

    summary: str = Field(description="2-3 sentences on the market for this role and location")
    outlook_reason: str = Field(description="One sentence explaining the given outlook rating")
    suggested_title: str = Field(description="Job title to use in the ad")
    title_rationale: str = Field(description="One sentence on why this title")
    lead_skills: list[str] = Field(description="Up to 5 skills from the facts to lead the description with")


# ---- the brief -------------------------------------------------------------

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


class Insight(BaseModel):
    dimension: Literal["demand", "compensation", "skills"]
    finding: str
    confidence: Confidence
    confidence_reason: str
    postings_count: int
    evidence: list[str] = Field(default_factory=list, description="Links to example postings")


class SalaryBand(BaseModel):
    low: int
    median: int
    high: int
    currency: str
    period: Literal["year"] = "year"
    based_on_postings: int


class Recommendation(BaseModel):
    job_title: str
    title_rationale: str
    salary_band: SalaryBand | None
    salary_note: str
    lead_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    searches: list[dict]
    postings_fetched: int
    postings_relevant: int
    postings_analysed_for_skills: int
    broadening_retries: int
    assumptions: list[str]
    warnings: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_on: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    data_source: str = "The Adzuna API (https://www.adzuna.co.uk)"
