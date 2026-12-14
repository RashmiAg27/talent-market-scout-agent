# Talent Market Scout Agent: write-up

## Architecture
A LangGraph `StateGraph`: intake → clarity check → (ask user) → plan → (approve plan) → fetch postings
⇄ broaden → parallel batch analysis (`Send`) → merge → brief.

- **The LLM reads and writes; Python calculates.** The model judges ambiguity, plans titles, calls
  the search tool, screens titles, extracts skills and writes prose. Counts, percentiles, confidence
  tags and the outlook are plain code, so each number can be traced to postings and tested.
- **State is plain data** (no objects), so it checkpoints cleanly. Fields that several runs append to
  (search log, batch results, assumptions, warnings) use an `operator.add` reducer, which is what lets
  parallel batches merge.
- **Both routing decisions are conditional edges.** "Enough?" counts *relevant* postings, so fetching
  ends with a cheap title screen. Judging titles rather than every ad keeps a retry inexpensive.
- **Bounded autonomy.** The jobs API is a `@tool` bound to the model. The model chooses titles and page
  counts; area and date range are injected from the plan, so it cannot drift to a different market.
  Calls are capped at 8, and broadening is a fixed two-step ladder.
- **Two providers.** Gemini is the main model and Groq takes over on errors or quota limits, using
  LangChain's `with_fallbacks`, so no node knows which one answered.

## Human-in-the-loop
`check_clarity` only *decides* whether to ask; `ask_user` only *pauses*. This matters because a node
re-runs from its first line on resume: keeping `interrupt()` in its own node, before any side effect,
means the clarity LLM call is not repeated by the pause itself. A `MemorySaver` holds the state per
`thread_id`, and `Command(resume=answers)` on the same thread continues from there. The answers go
straight to planning, which settles the role and location; a vague answer gets the most common choice,
recorded as an assumption. An optional second pause lets the user edit the search plan before any API
quota is spent.

## Failure modes (honest version)
- **Skills are undercounted.** Adzuna returns a snippet, not the full ad. "SQL in 40% of ads" really
  means "in 40% of snippets".
- **Salary evidence can be very thin**, particularly where employers rarely publish pay. The brief
  then lowers confidence or gives no band.
- **Period detection is a heuristic.** A salary with no stated period is read from its size; an unusual
  one can be excluded or misread.
- **The outlook is demand-only.** Its thresholds are judgement calls, not calibrated against real
  time-to-hire, and are not adjusted for the size of the city or country.
- **The sample is not random** and is capped near 300, so shares reflect Adzuna's ranking.
- **Title screening** can keep a wrong role or drop an oddly worded right one.
- **The grounding check** removes invented skills but may also drop a valid paraphrase. The number
  guard checks that figures exist in the facts, not that the sentence uses them correctly.
- **The tests use stand-in models and a stand-in API.** They show the control flow and the maths
  work, not that a given model extracts or judges well.
- **Employer type is the model's judgement** from a company name and a short preview.

## What's next
1. A labelled set of 100 ads to measure relevance and skill precision and recall per model.
2. Calibrate the outlook against time-to-fill data from past campaigns, per market.
3. Add a second data source, with cross-source deduplication, and full descriptions where terms allow.
4. A persistent checkpointer so a paused run survives a restart, and response caching to save quota.
5. Move preference memory to a hosted database, since the deployed app's disk is not permanent.
