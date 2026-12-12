"""Pydantic models the LLM must fill in (structured output)."""
from pydantic import BaseModel, Field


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
