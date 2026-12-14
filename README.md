# Talent Market Scout Agent

A human-in-the-loop agent, built with LangGraph and LangChain, that turns a hiring request such as
"Data Analyst, Bangalore" into an evidence-backed market brief: demand, pay, skills, hiring outlook
and recommendations, as JSON and Markdown.

The one design rule: **the LLM reads and writes, Python does the maths.** Every number in the brief
is computed from the fetched postings.

## Flow

```mermaid
graph TD
    START --> intake --> check_clarity
    check_clarity -. unclear .-> ask_user -- resume with answers --> plan_search
    check_clarity -. clear .-> plan_search
    plan_search -. approve-plan .-> review_plan --> fetch_postings
    plan_search -.-> fetch_postings
    fetch_postings -. "too few (max 2 retries)" .-> broaden_search -- fetch again --> fetch_postings
    fetch_postings -. "enough, or retries used: Send, one per 40 postings" .-> analyse_batch --> merge_analysis
    fetch_postings -. nothing relevant .-> merge_analysis
    merge_analysis --> write_brief --> END
```

## Screenshots

A vague request ("Engineer", "Texas") pauses the graph and asks before searching:

<img src="screenshots/pause.png" alt="The agent asking which kind of engineer and which city" width="500">

The brief opens with the hiring outlook, key numbers and recommendations:

<img src="screenshots/brief.png" alt="Hiring outlook, key numbers and recommendations for software engineers in Austin" width="500">

Below them is the evidence: pay, skills and who else is hiring:

<img src="screenshots/evidence.png" alt="Pay chart, skills and hiring employers" width="500">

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

## How to read the brief

The downloaded `brief.md` and `brief.json` hold the five parts the assignment asks for, in order:
Summary, Insights, Recommendations, Hiring outlook, Run notes. They are a short summary; the web
page shows the same brief with the full evidence, in this order:

1. **Hiring outlook**: the rating and the one reason behind it.
2. **Key numbers**: each card carries a confidence level and the sample behind it.
3. **About this data**: shown only when the ads do not match the request, for example few ads at
   the requested level, or remote and hybrid work, which the job search cannot filter.
4. **Recommendations**: job title, salary band, lead skills, how to make your ad stand out, and key
   takeaways with a copy button.
5. **Pay, skills, who else is hiring, titles**: the evidence behind that advice.
6. **All insights, source job ads, run notes**: closed by default. Every figure traces back to the
   ads listed there.

A number is only as good as its confidence level. **Low** means "check another source before relying
on this". Under **Ask about this brief** you can put follow-up questions; answers come only from that
brief, and no new job searches are made.

## Run the tests

```bash
pip install pytest
python -m pytest test_agent.py          # offline: stand-in model and jobs API
LIVE_LLM=1 python -m pytest test_agent.py -k live   # checks the clarity prompt on the real model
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

| Assignment step | Node | Uses the LLM for | Code does |
|---|---|---|---|
| 1 Intake | `intake` | nothing | tidy input, load and save preferences (LangGraph Store on SQLite) |
| 2 Clarify | `check_clarity` | is it clear? which questions? | country support check |
| 2 Clarify | `ask_user` | nothing | `interrupt()`, record answers |
| 3 Plan | `plan_search` | role, place, title variants, fallbacks | clamp dates and targets |
| 3 Plan | `review_plan` | nothing | second `interrupt()` (optional) |
| 3 Gather | `fetch_postings` | **calls the `search_jobs` tool**; which titles are relevant | dedupe, run missed searches if the model failed |
| 3 Gather | `broaden_search` | nothing | fixed widening ladder |
| 4 Analyse | `analyse_batch` | skills per posting | drop skills absent from the ad text |
| 4 Analyse | `merge_analysis` | nothing | merge batches; demand, pay, skills, currency |
| 5 Brief | `write_brief` | summary, title, lead skills, wording | insights, confidence, outlook, number check |

State is a `TypedDict` documented field by field under STEP 4 in [`backend.py`](backend.py).

## Rules behind the judgements

The thresholds are at the top of [`analysis.py`](analysis.py); search limits are under STEP 2 in
[`backend.py`](backend.py).

**Confidence** is judged from the ads behind each claim, not from the whole search: High at 30 or
more, Medium at 10 to 29, Low under 10. At 30 a proportion is within about ±18 points (95%) and
quartiles are reasonably stable; under 10 a couple of ads can change the answer. It drops one level
for each weakness:

| Weakness | Why it matters |
|---|---|
| One employer supplies more than 30% of the sample | it is that company's view, not the market's |
| Pay p75 is more than 1.8 times p25 | a single figure would mislead |
| Under 20% of ads state pay | the ads that do may not be typical |
| A skill appears in under 15% of ads | a small share of a short preview |
| The search area was widened | the ads are not all from the place asked for |
| Employer type | it is the model's judgement from a name and a preview |

**Hiring outlook** uses demand-side signals only. *Open ads* is an estimate: Adzuna's match count for
the main title multiplied by the share of fetched postings that were relevant.

| Rating | Rule |
|---|---|
| Hard to fill | 2,000+ open ads, or 100+ open ads with 60% of them over 14 days old |
| Competitive | 150+ open ads or 30+ employers in the sample (also the placeholder under 10 postings) |
| Favourable | otherwise |

**Pay** shows p25 to p75 and the median, with p10 and p90 in the JSON from 20 salaries. Below 5
salaries there is no median and no band. Pay above 3 times the median is marked as an outlier, not
removed. **Skills** seen in fewer than 3 ads are hidden.

**Pay** excludes Adzuna's predicted salaries. Figures are the midpoint of each ad's range, converted
to a yearly amount (hourly × 2080, daily × 260, weekly × 52, monthly × 12). A value whose period
cannot be told is excluded, not guessed. Other currencies are converted with the ECB rate from
[Frankfurter](https://frankfurter.dev).

**Traceability.** `--save` also writes `postings.csv`, the source job ads.
The brief lists every relevant ad, and each insight points to example ads by id. The model's
key takeaways are rejected if they contain a number that is not in the facts.

## Failure handling

| Situation | Behaviour |
|---|---|
| 429, 5xx, timeout | 4 attempts with backoff; calls are spaced 2.5 s apart |
| A later result page fails | earlier pages are kept and the failure is noted |
| Bad Adzuna key | no retries; the brief says no data was retrieved |
| Malformed LLM output | fallback model, one more round, then a code fallback |
| LLM rate limit or quota | switch to the fallback model straight away |
| A skill batch fails | the other batches are used and a warning is added |
| Vague answers | asked once; the planner picks the most common choice and records it as an assumption |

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
backend.py               the LangGraph graph: models, state, nodes, routers, wiring, terminal run
schemas.py               Pydantic schemas and one system prompt per LLM job
tools.py                 the Adzuna API as a @tool, and exchange rates
analysis.py              salary, skills, statistics, confidence, outlook, Markdown (no LLM)
streamlit_frontend.py    web UI for the two pauses and the one-page brief
test_agent.py            offline tests, plus one live prompt check
samples/                 two saved runs
WRITEUP.md               architecture, human-in-the-loop, failure modes, what is next
```

Data: [The Adzuna API](https://www.adzuna.co.uk). Adzuna's terms require a written agreement for
commercial use.
