# Talent Market Scout Agent

A human-in-the-loop agent, built with LangGraph and LangChain, that turns a hiring request such as
"Data Analyst, Bangalore" into an evidence-backed market brief: demand, pay, skills, hiring outlook
and recommendations, as JSON and Markdown.

The one design rule: **the LLM reads and writes, Python does the maths.** Every number in the brief
is computed from the fetched postings.

## Setup

Tested on Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Fill in `.env`:

- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`, free from <https://developer.adzuna.com>
- `GOOGLE_API_KEY` for Gemini (`gemini-3.5-flash-lite`), the main model
- `GROQ_API_KEY` for Groq (`openai/gpt-oss-120b`), the fallback

One LLM key is enough to run; with both, a failed or rate-limited Gemini call goes to Groq.
Set both: a run makes about 10 model calls and free tiers have daily limits. The lighter Gemini
model is the default because `gemini-3.8-flash` took about 50 seconds a call when tested.
`GEMINI_MODEL` and `GROQ_MODEL` override the model names.

## Tech stack

Python, LangGraph, LangChain, Pydantic, Gemini with Groq fallback, the Adzuna API, SQLite (LangGraph
Store) for memory, and Streamlit.

## Run

```bash
streamlit run streamlit_frontend.py                      # web UI
python backend.py "Data Analyst" "Bangalore"             # terminal
python backend.py "Engineer" "Texas"                     # pauses to ask questions
python backend.py "Nurse" "Leeds" --approve-plan         # also pauses on the search plan
python backend.py "Data Analyst" "Pune" --currency USD   # remembered for next time
```

Other options: `--seniority`, `--work-mode`, `--country`, `--details`, `--user`
(`--currency local` forgets a saved currency).

The two sample runs in [`samples/`](samples/) were saved like this. Each folder holds `brief.json`,
`brief.md`, `questions.json` (the questions asked and answers given) and `postings.csv`.

```bash
python backend.py "Data Analyst" "Bangalore" --save samples/clear_data_analyst_bangalore
python backend.py "Engineer" "Texas" --save samples/ambiguous_engineer_texas
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. At <https://share.streamlit.io>, choose **Create app**, pick the repository, branch `main` and
   main file `streamlit_frontend.py`. Under **Advanced settings** select Python 3.12.
3. In the **Secrets** box, paste these with real values:

```toml
ADZUNA_APP_ID = ""
ADZUNA_APP_KEY = ""
GOOGLE_API_KEY = ""
GROQ_API_KEY = ""
```

Every visitor to a public app uses your API quota. Saved preferences live in a SQLite file that is
lost when the hosted app restarts.

## How it works

```mermaid
graph TD
    START --> intake --> check_clarity
    check_clarity -. unclear .-> ask_user -- resume with answers --> check_clarity
    check_clarity -. clear .-> plan_search
    plan_search -. approve-plan .-> review_plan --> fetch_postings
    plan_search -.-> fetch_postings
    fetch_postings -. tool calls .-> tools
    tools -. need more .-> fetch_postings
    fetch_postings -. done .-> collect_postings
    tools -. target or budget reached .-> collect_postings
    collect_postings --> screen_relevance
    screen_relevance -. "too few (max 2 retries)" .-> broaden_search --> fetch_postings
    screen_relevance -. enough or retries used .-> prepare_analysis
    prepare_analysis -. "Send, one per 40 postings" .-> extract_batch --> aggregate_stats
    prepare_analysis -. nothing relevant .-> aggregate_stats
    aggregate_stats --> write_brief --> END
```

| Node | Uses the LLM for | Code does |
|---|---|---|
| `intake` | nothing | tidy input, load and save preferences (LangGraph Store on SQLite) |
| `check_clarity` | is it clear? which questions? | cap at 2 rounds, country support check |
| `ask_user` | nothing | `interrupt()`, record answers |
| `plan_search` | title variants, location, fallbacks | clamp dates and targets |
| `review_plan` | nothing | second `interrupt()` (optional) |
| `fetch_postings` | **decides which `search_jobs` calls to make** | note if the model fails |
| `tools` | nothing | `ToolNode` runs the searches; area and dates come from the state |
| `collect_postings` | nothing | dedupe, run missed searches if the model failed |
| `screen_relevance` | which titles are this role? | keyword fallback |
| `broaden_search` | nothing | fixed widening ladder |
| `extract_batch` | skills per posting | drop skills absent from the ad text |
| `aggregate_stats` | nothing | demand, pay, skills, currency |
| `write_brief` | summary, title, lead skills, wording | insights, confidence, outlook, number check |

State is a `TypedDict` documented field by field under STEP 4 in [`backend.py`](backend.py).

## Rules behind the judgements

All thresholds are under STEP 2 in [`backend.py`](backend.py).

**Confidence** starts from the number of postings behind the insight: High at 30 or more, Medium at
10 to 29, Low under 10. At 30 a proportion is within about ±18 points (95%) and quartiles are
reasonably stable; under 10 a couple of ads can change the answer. It drops one level for each
weakness: under 20% of ads state pay, the middle 50% is wider than 60% of the median, a skill appears
in under 15% of ads, or the search area had to be widened.

**Hiring outlook** uses demand-side signals only. *Open ads* is an estimate: Adzuna's match count for
the main title multiplied by the share of fetched postings that were relevant.

| Rating | Rule |
|---|---|
| Hard to fill | 2,000+ open ads, or 100+ open ads with 60% of them over 14 days old |
| Competitive | 150+ open ads or 30+ employers in the sample (also the placeholder under 10 postings) |
| Favourable | otherwise |

**Pay** excludes Adzuna's predicted salaries. Figures are the midpoint of each ad's range, converted
to a yearly amount (hourly × 2080, daily × 260, weekly × 52, monthly × 12). A value whose period
cannot be told is excluded, not guessed. Other currencies are converted with the ECB rate from
[Frankfurter](https://frankfurter.dev). No salary band is given from fewer than 5 salaries.

**Traceability.** `--save` writes `postings.csv`, the ads behind the numbers, and each insight links
to example ads. The model's prose is rejected if it contains a number that is not in the facts.

## Failure handling

| Situation | Behaviour |
|---|---|
| 429, 5xx, timeout | 4 attempts with backoff; calls are spaced 2.5 s apart |
| A later result page fails | earlier pages are kept and the failure is noted |
| Bad Adzuna key | no retries; the brief says no data was retrieved |
| Malformed LLM output | fallback model, one more round, then a code fallback |
| LLM rate limit or quota | switch to the fallback model straight away |
| A skill batch fails | the other batches are used and a warning is added |
| Vague answers | at most 2 rounds, then a default recorded as an assumption |

## Known limitations

- Adzuna descriptions are short snippets, so skill shares understate the true demand.
- Only countries Adzuna covers work. Coverage and salary disclosure vary a lot by country.
- The sample is capped at about 300 postings and follows Adzuna's ranking; it is not random.
- Relevance is judged from the title alone.
- The outlook has no candidate-supply data, so a scarce but rarely advertised role can look easy.
- Agencies re-posting one vacancy under different names are counted more than once.
- Several openings with the same title, employer and place are merged into one.
- Remote / on-site cannot be filtered.
- The paused-run checkpointer is in memory, so a pause does not survive a process restart.

## Layout

```
backend.py               the LangGraph agent, in 8 steps: imports, models, schemas, state,
                         nodes and tool, routers, graph, terminal run
streamlit_frontend.py    web UI for the two pauses and the brief
samples/                 two saved runs
WRITEUP.md               architecture, human-in-the-loop, failure modes, what is next
```

Data: [The Adzuna API](https://www.adzuna.co.uk). Adzuna's terms require a written agreement for
commercial use.
