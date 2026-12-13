"""Web UI for the agent:  streamlit run streamlit_frontend.py"""
import json
import os
import uuid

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

from backend import run_config, setup_problem, to_markdown, workflow  # noqa: E402

# what to show as each node finishes
STEPS = {
    "intake": "Request read", "check_clarity": "Request checked", "ask_user": "Answers received",
    "plan_search": "Search planned", "review_plan": "Plan approved",
    "fetch_postings": "Model chose the next search", "tools": "Job board searched",
    "collect_postings": "Postings collected", "screen_relevance": "Relevant postings picked",
    "broaden_search": "Too few results, widening the search", "prepare_analysis": "Analysis started",
    "extract_batch": "Batch of skills extracted", "aggregate_stats": "Figures calculated",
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


st.title("Talent Market Scout")

if problem := setup_problem():
    st.error(f"Setup problem: {problem}")
    st.stop()

with st.form("request"):
    role = st.text_input("Role", placeholder="Data Analyst")
    location = st.text_input("Location", placeholder="Bangalore")
    left, middle, right = st.columns(3)
    seniority = left.selectbox("Seniority", ["", "junior", "mid", "senior", "lead"])
    work_mode = middle.selectbox("Work mode", ["", "remote", "hybrid", "on-site"])
    currency = right.text_input("Currency (optional)", placeholder="USD")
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
    st.metric("Hiring outlook", brief["hiring_outlook"]["rating"])
    for warning in brief["run_notes"]["warnings"]:
        st.warning(warning)
    markdown = to_markdown(brief)
    st.markdown(markdown)
    left, right = st.columns(2)
    left.download_button("Download Markdown", markdown, "brief.md")
    right.download_button("Download JSON", json.dumps(brief, indent=2, ensure_ascii=False), "brief.json")
