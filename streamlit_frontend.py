"""Web UI for the agent:  streamlit run streamlit_frontend.py"""
import json
import os
import uuid

import altair as alt
import pandas as pd
import streamlit as st
from langgraph.types import Command

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")

# On Streamlit Community Cloud the keys live in st.secrets. They must be in the
# environment before backend.py is imported, because it creates the models on import.
try:
    for name, value in st.secrets.items():
        if isinstance(value, str) and value:
            os.environ.setdefault(name, value)
except FileNotFoundError:  # running locally with .env instead
    pass

from analysis import link, money  # noqa: E402
from backend import run_config, setup_problem, to_markdown, workflow  # noqa: E402

# what to show as each node finishes
STEPS = {
    "intake": "Request read", "check_clarity": "Request checked", "ask_user": "Answers received",
    "plan_search": "Search planned", "review_plan": "Plan approved",
    "fetch_postings": "Postings fetched and duplicates removed",
    "broaden_search": "Too few results, widening the search",
    "analyse_batch": "Batch of postings analysed", "merge_analysis": "Figures calculated",
    "write_brief": "Brief written",
}


def advance(value):
    """Run the graph until it finishes or pauses. `value` is a new request or a resume."""
    config = run_config(st.session_state.thread_id)
    pauses = None
    with st.status("Working: this can take a few minutes...", expanded=True) as status:
        try:
            # stream instead of invoke, so each finished step is shown as it happens
            for update in workflow.stream(value, config, stream_mode="updates"):
                for node in update:
                    if node == "__interrupt__":
                        pauses = update[node]
                    else:
                        status.write(STEPS.get(node, node))
        except Exception as exc:  # show a message instead of a traceback
            status.update(label="The run failed", state="error")
            st.error(f"The run failed: {type(exc).__name__}: {exc}")
            st.stop()

    st.session_state.waiting_for = pauses[0].value if pauses else None
    st.session_state.brief = None if pauses else workflow.get_state(config).values.get("brief")
    st.rerun()


def show_skills(brief):
    if not brief["top_skills"]:
        st.info("No skills could be read from these ads.")
        return
    data = pd.DataFrame(brief["top_skills"])
    data["percent"] = (data["share"] * 100).round()
    bars = alt.Chart(data).mark_bar().encode(
        x=alt.X("percent:Q", title="Share of ads (%)"),
        y=alt.Y("skill:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=["skill", "count", "percent"])
    st.altair_chart(bars, width="stretch")


def show_salaries(brief):
    st.write(brief["recommendations"]["salary_note"])
    if not brief["salaries"]:
        return
    data = pd.DataFrame(brief["salaries"])
    companies = data.groupby("company", as_index=False)["pay"].median()
    shown = companies.nlargest(15, "pay")
    bars = alt.Chart(shown).mark_bar().encode(
        x=alt.X("pay:Q", title=f"Pay a year ({brief['currency']})"),
        y=alt.Y("company:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=["company", alt.Tooltip("pay:Q", format=",.0f")])
    median = alt.Chart(pd.DataFrame({"median": [brief["median_pay"]]})).mark_rule(
        color="orange", strokeDash=[6, 4]).encode(x="median:Q")
    st.altair_chart(bars + median, width="stretch")
    st.caption(f"Orange line: median of all {len(data)} ads that state pay. "
               f"Chart: {len(shown)} of {len(companies)} companies, highest pay first.")
    st.dataframe(
        data[["company", "title", "posted", "pay", "url"]], hide_index=True, width="stretch",
        column_config={"company": "Company", "title": "Job title", "posted": "Posted",
                       "pay": st.column_config.NumberColumn(f"Pay a year ({brief['currency']})",
                                                            format="localized"),
                       "url": st.column_config.LinkColumn("Ad", display_text="Open")})


def show_insights(brief):
    for insight in brief["insights"]:
        with st.container(border=True):
            st.write(insight["finding"])
            st.caption(f"Confidence: {insight['confidence']} ({insight['confidence_reason']})")
            for ad in insight["evidence"]:
                st.markdown(f"- {link(ad['label'], ad['url'])}")


def show_run_notes(notes):
    st.write(f"{notes['postings_fetched']} postings fetched, {notes['postings_relevant']} relevant, "
             f"{notes['postings_analysed_for_skills']} analysed for skills, "
             f"{notes['broadening_retries']} broadening retries.")
    for qa in notes["questions_and_answers"]:
        st.markdown(f"- {qa['question']} → **{qa['answer']}**")
    for assumption in notes["assumptions"]:
        st.markdown(f"- {assumption}")
    st.write("Searches run")
    st.dataframe(pd.DataFrame(notes["searches"]), hide_index=True, width="stretch")


def show_brief(brief):
    rec, outlook = brief["recommendations"], brief["hiring_outlook"]
    st.subheader(f"{brief['role']} in {brief['location']}")
    first, second, third = st.columns(3)
    first.metric("Hiring outlook", outlook["rating"])
    second.metric("Relevant postings", brief["run_notes"]["postings_relevant"])
    median = brief["median_pay"]
    third.metric("Median pay a year", money(median, brief["currency"]) if median else "Not stated")
    for warning in brief["run_notes"]["warnings"]:
        st.warning(warning)

    summary, skills, salary, insights, notes = st.tabs(
        ["Summary", "Skills", "Salary", "Insights", "Run notes"])
    with summary:
        st.write(brief["summary"])
        st.write(outlook["reason"])
        st.markdown(f"**Job title:** {rec['job_title']}. {rec['title_rationale']}")
        st.markdown(f"**Salary:** {rec['salary_note']}")
        st.markdown(f"**Lead with:** {', '.join(rec['lead_skills']) or 'not enough data'}")
    with skills:
        show_skills(brief)
    with salary:
        show_salaries(brief)
    with insights:
        show_insights(brief)
    with notes:
        show_run_notes(brief["run_notes"])
    st.caption(f"Generated {brief['generated_on']}. Data: {brief['data_source']}")


st.title("Talent Market Scout")

if problem := setup_problem():
    st.error(f"Setup problem: {problem}")
    st.stop()

with st.form("request"):
    role = st.text_input("Role")
    location = st.text_input("Location")
    left, middle, right = st.columns(3)
    seniority = left.selectbox("Seniority", ["", "junior", "mid", "senior", "lead"], placeholder=" ")
    work_mode = middle.selectbox("Work mode", ["", "remote", "hybrid", "on-site"], placeholder=" ")
    currency = right.text_input("Currency (optional)")
    name = st.text_input("Your name (optional, to remember your currency)")
    approve_plan = st.checkbox("Let me approve the search plan before fetching")
    if st.form_submit_button("Scout the market"):
        if not (role.strip() and location.strip()):
            st.warning("Enter both a role and a location.")
        else:
            st.session_state.thread_id = str(uuid.uuid4())
            # without a name, preferences stay private to this browser session
            session_user = st.session_state.setdefault("anonymous_id", str(uuid.uuid4()))
            advance({"role": role, "location": location, "seniority": seniority,
                     "work_mode": work_mode, "currency": currency, "approve_plan": approve_plan,
                     "user_id": name.strip().lower() or session_user})

pause = st.session_state.get("waiting_for")
brief = st.session_state.get("brief")

if pause:  # the graph is waiting for a human
    with st.form("pause"):
        if pause["type"] == "clarify":
            st.subheader("I need a bit more detail")
            answers = [st.text_input(question) for question in pause["questions"]]
            if st.form_submit_button("Continue"):
                advance(Command(resume=answers))
        else:
            st.subheader("Check the search plan")
            plan = pause["plan"]
            titles = st.text_input("Job titles (comma separated)", ", ".join(plan["title_variants"]))
            where = st.text_input("Where (empty = whole country)", plan["where"])
            days = st.number_input("Maximum age of ads in days", 1, 90, plan["max_days_old"])
            if st.form_submit_button("Approve and fetch"):
                edits = {"where": where.strip(), "max_days_old": int(days)}
                if titles.strip():
                    edits["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()]
                advance(Command(resume=edits))

elif brief:
    show_brief(brief)
    markdown = to_markdown(brief)
    left, right = st.columns(2)
    left.download_button("Download Markdown", markdown, "brief.md")
    right.download_button("Download JSON", json.dumps(brief, indent=2, ensure_ascii=False), "brief.json")
