"""The graph state. Every node reads from it and returns a partial update.

Only plain data (str, int, list, dict) is stored, so the checkpointer can serialise it.
"""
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
    user_id: str          # whose saved preferences to use
    approve_plan: bool    # pause for the user to approve the search plan
    country: str          # Adzuna country code, e.g. "in"
    country_supported: bool  # False if Adzuna has no data for the country

    # --- clarification (human in the loop) ---
    pending_questions: list[str]   # non-empty means "pause and ask"
    clarifying_qa: list[dict]      # [{"question": ..., "answer": ...}]
    clarify_rounds: int            # number of pauses so far

    # --- search ---
    search_plan: dict              # title variants, where, days, target, fallbacks
    postings: list[dict]           # deduplicated postings
    search_log: Annotated[list[dict], operator.add]  # one entry per API search
    title_verdicts: dict           # normalised title -> relevant?, so retries do not re-ask
    relevant_ids: list[str]        # ids of postings that match the role
    retry_count: int               # broadening retries used (max 2)

    # --- analysis and output ---
    batch_results: Annotated[list[dict], operator.add]  # one per parallel batch
    stats: dict                    # every computed number
    brief: dict                    # MarketBrief.model_dump()
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
