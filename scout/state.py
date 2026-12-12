"""The graph state. Every node reads from it and returns a partial update."""
import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    # --- the hiring request ---
    role: str             # job title, refined once the request is clear
    location: str         # city / region / country, as the user means it
    seniority: str        # optional, e.g. "senior"
    work_mode: str        # optional: remote | hybrid | on-site
    currency: str         # optional: currency to report pay in
    details: str          # optional free text
    country: str          # Adzuna country code, e.g. "in"

    # --- clarification (human in the loop) ---
    pending_questions: list[str]   # non-empty means "pause and ask"
    clarifying_qa: list[dict]      # [{"question": ..., "answer": ...}]
    clarify_rounds: int            # number of pauses so far

    # --- search ---
    search_plan: dict              # title variants, where, days, target
    postings: list[dict]           # deduplicated postings
    search_log: Annotated[list[dict], operator.add]  # one entry per API search

    # --- output ---
    brief: dict
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
