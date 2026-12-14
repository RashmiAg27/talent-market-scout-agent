"""Web UI for the agent:  streamlit run streamlit_frontend.py"""
import json
import os
import uuid

import altair as alt
import pandas as pd
import streamlit as st
from langgraph.types import Command

st.set_page_config(page_title="Talent Market Scout")

# On Streamlit Community Cloud the keys live in st.secrets. They must be in the
# environment before backend.py is imported, because it creates the models on import.
try:
    for name, value in st.secrets.items():
        if isinstance(value, str) and value:
            os.environ.setdefault(name, value)
except FileNotFoundError:  # running locally with .env instead
    pass

from analysis import export_brief, link  # noqa: E402
from backend import answer_question, run_config, setup_problem, to_markdown, workflow  # noqa: E402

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


ACCENT = "#2563eb"
BADGE = {"High": "green", "Medium": "orange", "Low": "red"}


def show_pay(brief):
    stats = brief["salary_stats"]
    st.subheader("Pay")
    if stats["hidden_reason"]:
        st.write(stats["hidden_reason"])
        return
    paid = pd.DataFrame([a for a in brief["ads"] if a["pay"] is not None])
    paid["kind"] = paid["outlier"].map({True: "Outlier", False: "Ad"})
    x = alt.X("low:Q", title=f"Pay a year ({stats['currency']})", scale=alt.Scale(zero=False))
    band = pd.DataFrame([{"low": stats["p25"], "high": stats["p75"], "median": stats["median"]}])
    shade = alt.Chart(band).mark_rect(color=ACCENT, opacity=0.18).encode(x=x, x2="high:Q")
    middle = alt.Chart(band).mark_rule(color=ACCENT, strokeWidth=3).encode(x="median:Q")
    dots = alt.Chart(paid).mark_point(filled=True, size=90, opacity=0.7, color=ACCENT).encode(
        x="pay:Q", shape=alt.Shape("kind:N", legend=None,
                                   scale=alt.Scale(domain=["Ad", "Outlier"], range=["circle", "diamond"])),
        tooltip=["company", "title", "pay_display"])
    st.altair_chart((shade + middle + dots).properties(height=110), width="stretch")
    st.caption(f"{stats['summary']} Shaded: the middle 50%. Line: the median, {stats['median_display']}. "
               f"Each dot is one ad; a diamond is an outlier.")


def skill_chart(rows):
    data = pd.DataFrame(rows)
    order = [r["name"] for r in rows]
    top = max(r["count"] for r in rows)
    base = alt.Chart(data).encode(
        y=alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
        x=alt.X("count:Q", title=None, axis=None, scale=alt.Scale(domain=[0, top * 1.3])))
    bars = base.mark_bar(color=ACCENT)
    labels = base.mark_text(align="left", dx=6, color="gray").encode(text="label:N")
    st.altair_chart((bars + labels).properties(height=30 * len(rows) + 10), width="stretch")


def show_skills(brief):
    st.subheader("Skills employers ask for")
    if not brief["skills"]:
        st.write("No skill appears in enough ads to report.")
    elif all(s["kind"] == "unknown" for s in brief["skills"]):
        skill_chart(brief["skills"])
    else:
        for kind, heading in (("must_have", "Must have"), ("nice_to_have", "Nice to have"),
                              ("unknown", "The ads do not say")):
            if rows := [s for s in brief["skills"] if s["kind"] == kind]:
                st.markdown(f"**{heading}**")
                skill_chart(rows)
    st.caption(brief["skills_note"])


def show_table(rows, columns):
    """A static table: it wraps long text, so it never scrolls sideways."""
    data = pd.DataFrame(rows)[list(columns)].rename(columns=columns)
    st.table(data.set_index(data.columns[0]))


def show_brief(brief):
    rec, outlook = brief["recommendations"], brief["hiring_outlook"]
    ads = {a["id"]: a for a in brief["ads"]}

    st.caption(brief["meta_line"])
    st.title(brief["title"])

    with st.container(border=True):
        st.caption("Hiring outlook")
        st.header(outlook["rating"])
        st.write(outlook["reason"])

    for column, metric in zip(st.columns(4), brief["key_metrics"]):
        column.metric(metric["label"], metric["display_value"])
        column.badge(f"{metric['confidence']} · {metric['sample_note']}", color=BADGE[metric["confidence"]])

    if brief["warnings"]:
        st.info("**About this data**\n\n" + "\n".join(f"- {w}" for w in brief["warnings"]))

    with st.container(border=True):
        st.subheader("Recommendations")
        st.markdown(f"**Job title:** {rec['job_title']}")
        st.caption(rec["title_evidence"])
        if band := rec["salary_band"]:
            st.markdown(f"**Salary band:** {band['display']}")
            st.badge(f"{band['confidence']} · {band['based_on_postings']} ads", color=BADGE[band["confidence"]])
        else:
            st.markdown(f"**Salary band:** {rec['salary_note']}")
        st.markdown(f"**Lead skills:** {', '.join(rec['lead_skills']) or 'not enough data'}")
        if rec["stand_out_tips"]:
            st.markdown("**How to make your ad stand out**\n\n"
                        + "\n".join(f"- {t}" for t in rec["stand_out_tips"]))
        st.markdown("**Key takeaways**")
        st.code("\n".join(f"- {p}" for p in brief["talking_points"]), language=None, wrap_lines=True)

    show_pay(brief)
    show_skills(brief)

    st.subheader("Who else is hiring")
    if brief["competitors"]:
        show_table(brief["competitors"], {"employer": "Employer", "ads": "Ads",
                                          "pay_range": "Pay a year", "employer_type": "Type"})
        st.caption(" ".join(x for x in (brief["competitors_note"], brief["agency_note"]) if x))
    else:
        st.write("No named employers were found.")

    st.subheader("Titles competitors use")
    if brief["titles"]:
        show_table(brief["titles"], {"title": "Title", "ads": "Ads", "share_display": "Share of ads"})
    else:
        st.write("No titles to compare.")

    with st.expander(f"All insights with evidence ({len(brief['insights'])})"):
        for insight in brief["insights"]:
            st.write(insight["statement"])
            st.badge(f"{insight['confidence']} · {insight['confidence_reason']}",
                     color=BADGE[insight["confidence"]])
            for ad in (ads[i] for i in insight["evidence_posting_ids"] if i in ads):
                st.markdown(f"- {link(' · '.join([ad['company'], ad['title'], ad['posted']]), ad['url'])}")

    with st.expander(f"Source job ads ({len(brief['ads'])})"):
        if brief["ads"]:
            st.dataframe(
                pd.DataFrame(brief["ads"])[["company", "title", "posted", "pay_display", "url"]],
                hide_index=True, width="stretch",
                column_config={"company": "Company", "title": "Title", "posted": "Posted",
                               "pay_display": "Pay a year",
                               "url": st.column_config.LinkColumn("Ad", display_text="Open", width="small")})
        else:
            st.write("No relevant ads were found.")

    with st.expander("Run notes"):
        notes = brief["run_notes"]
        st.markdown("\n".join(f"{n}. {line}" for n, line in enumerate(notes["timeline"], 1)))
        for search in notes["searches"]:
            found = (f"{search['returned']} returned of {search['count']} matches"
                     if "count" in search else search.get("error", ""))
            st.caption(f"Searched '{search['title']}' in '{search['where'] or 'whole country'}': {found}")

    st.divider()
    markdown = to_markdown(brief)
    # tint and coloured border so the two downloads stand out; works in light and dark themes
    st.html("<style>[data-testid='stDownloadButton'] button {background: rgba(79, 139, 249, 0.14);"
            " border: 1px solid #4f8bf9;}</style>")
    left, right = st.columns(2)
    left.download_button("Download Markdown", markdown, "brief.md")
    right.download_button("Download JSON", json.dumps(export_brief(brief), indent=2, ensure_ascii=False), "brief.json")
    st.caption("Data: The Adzuna API")


def ask_about_brief():
    st.subheader("Ask about this brief")
    with st.form("ask"):
        question = st.text_input("Your question")
        if st.form_submit_button("Ask") and question.strip():
            st.session_state.answer = (question, answer_question(st.session_state.thread_id, question))
    if reply := st.session_state.get("answer"):
        st.markdown(f"**{reply[0]}**")
        st.write(reply[1])


brief = st.session_state.get("brief")
if not brief:
    st.title("Talent Market Scout")

if problem := setup_problem():
    st.error(f"Setup problem: {problem}")
    st.stop()

# once there is a brief, the search form folds away so the report starts at the top
with st.expander("New search", expanded=not brief), st.form("request"):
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
            st.session_state.brief = None
            st.session_state.answer = None
            # without a name, preferences stay private to this browser session
            session_user = st.session_state.setdefault("anonymous_id", str(uuid.uuid4()))
            advance({"role": role, "location": location, "seniority": seniority,
                     "work_mode": work_mode, "currency": currency, "approve_plan": approve_plan,
                     "user_id": name.strip().lower() or session_user})

pause = st.session_state.get("waiting_for")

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
    ask_about_brief()
