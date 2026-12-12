"""The failure cases the assessment lists, run offline."""
import pytest
import requests
from langchain_core.messages import AIMessage
from langgraph.types import Command
from streamlit.testing.v1 import AppTest

from scout.adzuna import AdzunaClient, AdzunaError, public_url
from scout.graph import build_graph
from scout.llm import LLMError, ScoutLLM, pick_fallback, pick_provider
from scout.memory import open_store
from scout.render import save_run, to_markdown
from scout.schemas import BriefNarrative, ClarityCheck
from scout.skills import canonical
from tests.fakes import FakeClient, FakeLLM, posting


def config(thread):
    return {"configurable": {"thread_id": thread}}


REQUEST = {"role": "Data Analyst", "location": "Bangalore"}


# ---- Adzuna client --------------------------------------------------------

class Response:
    def __init__(self, status, data=None, headers=None):
        self.status_code, self.data, self.headers = status, data, headers or {}

    def json(self):
        return self.data


class Session:
    def __init__(self, *script):
        self.script = list(script)

    def get(self, url, params=None, timeout=None):
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def client_for(session, waits):
    return AdzunaClient("id", "secret-key", session=session, sleep=waits.append, min_interval=0)


def page(n):
    return Response(200, {"count": 500, "results": [{"id": i, "title": "Data Analyst"} for i in range(n)]})


def test_rate_limit_and_timeout_are_retried():
    waits = []
    session = Session(Response(429, headers={"Retry-After": "7"}), requests.Timeout(), page(3))
    result = client_for(session, waits).search("in", "data analyst")
    assert len(result["postings"]) == 3 and waits == [7, 4]


def test_later_page_failure_keeps_earlier_pages():
    session = Session(page(50), *[Response(500)] * 4)
    result = client_for(session, []).search("in", "data analyst", pages=3)
    assert len(result["postings"]) == 50 and "page 2" in result["error"]


def test_errors_never_leak_the_key():
    session = Session(*[requests.ConnectionError("url?app_key=secret-key")] * 4)
    with pytest.raises(AdzunaError) as raised:
        client_for(session, []).search("in", "data analyst")
    assert "secret-key" not in str(raised.value)


def test_bad_credentials_give_a_brief_that_says_so_without_retrying():
    client = client_for(Session(*[Response(401)] * 8), [])
    result = build_graph(FakeLLM(), client).invoke(REQUEST, config("auth"))
    notes = result["brief"]["run_notes"]
    assert notes["broadening_retries"] == 0 and notes["postings_relevant"] == 0
    assert any("rejected the API credentials" in w for w in notes["warnings"])


# ---- LLM failures ---------------------------------------------------------

class BrokenModel:
    def with_structured_output(self, schema, method):
        class Runnable:
            def invoke(self, messages):
                raise ValueError("malformed output")
        return Runnable()

    def bind_tools(self, tools):
        raise ValueError("no tools")


def test_llm_wrapper_retries_then_raises():
    waits = []
    with pytest.raises(LLMError):
        ScoutLLM(BrokenModel(), attempts=3, sleep=waits.append).structured(ClarityCheck, "s", "u")
    assert len(waits) == 2


def test_whole_run_survives_a_dead_model():
    llm = ScoutLLM(BrokenModel(), sleep=lambda s: None)
    result = build_graph(llm, FakeClient([posting(i) for i in range(40)])).invoke(REQUEST | {"country": "in"},
                                                                                  config("dead"))
    brief = result["brief"]
    assert brief["run_notes"]["postings_relevant"] == 40  # keyword screening took over
    assert brief["recommendations"]["salary_band"]
    assert any("template summary" in w for w in brief["run_notes"]["warnings"])


def test_invented_numbers_are_rejected():
    def bad(user):
        return BriefNarrative(summary="There are 98765 openings.", outlook_reason="Busy.",
                              suggested_title="Data Analyst", title_rationale="Common.", lead_skills=[])

    graph = build_graph(FakeLLM(handlers={BriefNarrative: bad}), FakeClient([posting(i) for i in range(40)]))
    brief = graph.invoke(REQUEST, config("numbers"))["brief"]
    assert "98765" not in brief["summary"]


# ---- people ---------------------------------------------------------------

def test_vague_answers_stop_after_two_rounds_and_record_an_assumption():
    def always_unsure(user):
        return ClarityCheck(is_clear=False, role="Software Engineer", location="Texas",
                            country_code="us", questions=["What kind of engineer?"])

    graph = build_graph(FakeLLM(handlers={ClarityCheck: always_unsure}),
                        FakeClient([posting(i) for i in range(40)]))
    result = graph.invoke({"role": "Engineer", "location": "Texas"}, config("vague"))
    for _ in range(2):
        result = graph.invoke(Command(resume=["not sure"]), config("vague"))
    assert "__interrupt__" not in result
    notes = result["brief"]["run_notes"]
    assert len(notes["questions_and_answers"]) == 2
    assert any("Still ambiguous" in a for a in notes["assumptions"])


def test_unsupported_country_asks_then_reports_no_data():
    def dubai(user):
        return ClarityCheck(is_clear=True, role="Nurse", location="Dubai", country_code="ae")

    client = FakeClient([posting(1)])
    graph = build_graph(FakeLLM(handlers={ClarityCheck: dubai}), client)
    result = graph.invoke({"role": "Nurse", "location": "Dubai"}, config("uae"))
    assert "not available" in result["__interrupt__"][0].value["questions"][0]
    for _ in range(2):
        result = graph.invoke(Command(resume=["Dubai"]), config("uae"))
    assert client.calls == []
    assert "No relevant job postings" in result["brief"]["summary"]


def test_plan_can_be_edited_before_fetching():
    client = FakeClient([posting(i) for i in range(40)])
    graph = build_graph(FakeLLM(), client)
    result = graph.invoke(REQUEST | {"approve_plan": True}, config("plan"))
    assert result["__interrupt__"][0].value["type"] == "plan" and client.calls == []
    graph.invoke(Command(resume="where=Pune; days=60"), config("plan"))
    assert client.calls[0]["where"] == "Pune" and client.calls[0]["max_days_old"] == 60


def test_pressing_enter_approves_the_plan():
    client = FakeClient([posting(i) for i in range(40)])
    graph = build_graph(FakeLLM(), client)
    graph.invoke(REQUEST | {"approve_plan": True}, config("enter"))
    result = graph.invoke(Command(resume=""), config("enter"))
    assert "__interrupt__" not in result and client.calls[0]["where"] == "Bangalore"


def test_currency_preference_is_remembered(tmp_path):
    store = open_store(str(tmp_path / "memory.db"))
    graph = build_graph(FakeLLM(), FakeClient([posting(i) for i in range(40)]), store=store,
                        rate_provider=lambda a, b: (0.012, "2026-12-11"))
    graph.invoke(REQUEST | {"currency": "usd", "user_id": "asha"}, config("m1"))
    second = graph.invoke(REQUEST | {"user_id": "asha"}, config("m2"))["brief"]
    assert second["recommendations"]["salary_band"]["currency"] == "USD"
    assert any("saved currency" in a for a in second["run_notes"]["assumptions"])
    other = graph.invoke(REQUEST | {"user_id": "ravi"}, config("m3"))["brief"]
    assert other["recommendations"]["salary_band"]["currency"] == "INR"


# ---- output ---------------------------------------------------------------

def test_no_salaries_at_all(tmp_path):
    rows = [posting(i, salary_min=None, salary_max=None) for i in range(40)]
    result = build_graph(FakeLLM(), FakeClient(rows)).invoke(REQUEST, config("nopay"))
    assert result["brief"]["recommendations"]["salary_band"] is None
    folder = save_run(tmp_path / "run", result)
    assert {f.name for f in folder.iterdir()} == {"brief.json", "brief.md", "questions.json", "postings.csv"}
    assert "Too few ads state pay" in to_markdown(result["brief"])


def test_web_ui_handles_the_pause(monkeypatch, tmp_path):
    monkeypatch.setattr("scout.llm.default_llm", lambda: FakeLLM(clear=False))
    monkeypatch.setattr("scout.adzuna.AdzunaClient", lambda: FakeClient([posting(i) for i in range(40)]))
    monkeypatch.setattr("scout.memory.open_store", lambda: None)
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    app.text_input[0].input("Engineer")
    app.text_input[1].input("Texas")
    app.button[0].click().run()
    question = next(t for t in app.text_input if t.label == "Which city?")
    question.input("Austin")
    next(b for b in app.button if b.label == "Continue").click().run()
    assert app.metric[0].value == "Favourable"
    assert not app.exception


# ---- Gemini -> Groq fallback ----------------------------------------------

class Model:
    def __init__(self, outcome):
        self.outcome, self.calls = outcome, 0

    def with_structured_output(self, schema, method):
        return self

    def invoke(self, messages):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_rate_limit_switches_to_the_fallback_without_waiting():
    waits = []
    main, backup = Model(RuntimeError("429 RESOURCE_EXHAUSTED")), Model("answer")
    llm = ScoutLLM(main, backup, sleep=waits.append)
    assert llm.structured(ClarityCheck, "s", "u") == "answer"
    assert (main.calls, backup.calls, waits) == (1, 1, [])


def test_groq_is_the_fallback_when_both_keys_are_set(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_FALLBACK_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "y")
    assert pick_provider() == "google_genai"
    assert pick_fallback("google_genai") == ("groq", "openai/gpt-oss-120b")


def test_one_tool_call_per_turn_still_covers_every_title():
    class OneAtATime:
        def __init__(self):
            self.titles = ["a", "b", "c", "d", "e"]

        def invoke(self, messages):
            if not self.titles:
                return AIMessage("DONE")
            title = self.titles.pop(0)
            return AIMessage("", tool_calls=[{"name": "search_jobs", "id": title, "args": {"title": title}}])

    llm = FakeLLM()
    llm.with_tools = lambda tools: OneAtATime()
    client = FakeClient([posting(i) for i in range(40)])
    build_graph(llm, client).invoke(REQUEST, config("one-at-a-time"))
    assert [c["title"] for c in client.calls] == ["a", "b", "c", "d", "e"]


def test_daily_quota_is_not_retried():
    waits = []
    model = Model(RuntimeError("429 GenerateRequestsPerDayPerProjectPerModel-FreeTier"))
    with pytest.raises(LLMError):
        ScoutLLM(model, sleep=waits.append).structured(ClarityCheck, "s", "u")
    assert model.calls == 1 and waits == []


def test_application_id_is_removed_from_links():
    base = "https://www.adzuna.in/details/1"
    assert public_url(f"{base}?utm_medium=api&utm_source=abc123") == f"{base}?utm_medium=api"
    assert public_url(f"{base}?utm_source=abc123") == base
    assert public_url(f"{base}?utm_source=abc123&v=2") == f"{base}?v=2"


def test_dot_net_keeps_its_name():
    assert canonical(".NET") == ".NET" and canonical("dotnet") == ".NET"
    assert canonical("Python.") == "Python"
