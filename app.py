"""Small web UI that handles both pauses: streamlit run app.py"""
import json
import os
import uuid

import streamlit as st
from langgraph.types import Command

from scout.adzuna import AdzunaClient, AdzunaError
from scout.config import llm_concurrency
from scout.graph import build_graph
from scout.llm import LLMError, default_llm
from scout.memory import open_store
from scout.render import to_markdown


STEPS = {
    "intake": "Request read", "check_clarity": "Request checked", "ask_user": "Answers received",
    "plan_search": "Search planned", "review_plan": "Plan approved", "fetch_postings": "Postings fetched",
    "screen_relevance": "Relevant postings picked", "broaden_search": "Too few results, widening the search",
    "prepare_analysis": "Analysis started", "extract_batch": "Batch of skills extracted",
    "aggregate_stats": "Figures calculated", "write_brief": "Brief written",
}


def load_secrets():
    """On Streamlit Community Cloud the keys live in st.secrets; the app reads env vars."""
    try:
        for name, value in st.secrets.items():
            if isinstance(value, str) and value:
                os.environ.setdefault(name, value)
    except FileNotFoundError:  # running locally with .env instead
        pass


@st.cache_resource
def get_graph():
    # cached so that the MemorySaver (and therefore a paused run) survives page reruns
    return build_graph(default_llm(), AdzunaClient(), store=open_store())


def advance(value):
    config = {"configurable": {"thread_id": st.session_state.thread_id},
              "max_concurrency": llm_concurrency()}
    result, pauses = {}, None
    with st.status("Working: this can take a few minutes...", expanded=True) as status:
        try:
            # stream instead of invoke, so each finished step is shown as it happens
            for mode, chunk in get_graph().stream(value, config, stream_mode=["updates", "values"]):
                if mode == "values":
                    result = chunk
                    continue
                for node in chunk:
                    if node == "__interrupt__":
                        pauses = chunk[node]
                    else:
                        status.write(STEPS.get(node, node))
        except Exception as exc:  # show a message instead of a traceback
            status.update(label="The run failed", state="error")
            st.error(f"The run failed: {type(exc).__name__}: {exc}")
            st.stop()
    result = {k: v for k, v in result.items() if k != "__interrupt__"}
    if pauses:
        result["__interrupt__"] = pauses
    st.session_state.result = result
    st.rerun()


st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")
st.title("Talent Market Scout")
load_secrets()

try:
    get_graph()
except (LLMError, AdzunaError) as exc:
    st.error(f"Setup problem: {exc}")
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

result = st.session_state.get("result")
if result and "__interrupt__" in result:
    payload = result["__interrupt__"][0].value
    with st.form("pause"):
        if payload["type"] == "clarify":
            st.subheader("I need a bit more detail")
            answers = [st.text_input(question) for question in payload["questions"]]
            if st.form_submit_button("Continue"):
                advance(Command(resume=answers))
        else:
            st.subheader("Check the search plan")
            plan = payload["plan"]
            titles = st.text_input("Job titles (comma separated)", ", ".join(plan["title_variants"]))
            where = st.text_input("Where (empty = whole country)", plan["where"])
            days = st.number_input("Maximum age of ads in days", 1, 90, plan["max_days_old"])
            if st.form_submit_button("Approve and fetch"):
                edits = {"where": where.strip(), "max_days_old": int(days)}
                if titles.strip():
                    edits["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()]
                advance(Command(resume=edits))
elif result and "brief" in result:
    brief = result["brief"]
    outlook = brief["hiring_outlook"]
    st.metric("Hiring outlook", outlook["rating"])
    for warning in brief["run_notes"]["warnings"]:
        st.warning(warning)
    markdown = to_markdown(brief)
    st.markdown(markdown)
    left, right = st.columns(2)
    left.download_button("Download Markdown", markdown, "brief.md")
    right.download_button("Download JSON", json.dumps(brief, indent=2, ensure_ascii=False), "brief.json")
