from langgraph.types import Command

from scout.graph import build_graph
from tests.fakes import FakeClient, FakeLLM, posting


def run(graph, thread, request=None):
    config = {"configurable": {"thread_id": thread}}
    return graph.invoke(request or {"role": "Data Analyst", "location": "Bangalore"}, config), config


def test_clear_request_goes_straight_through():
    graph = build_graph(FakeLLM(), FakeClient([posting(i) for i in range(40)]))
    result, _ = run(graph, "a")
    assert "__interrupt__" not in result
    assert result["brief"]


def test_ambiguous_request_pauses_then_resumes_on_same_thread():
    client = FakeClient([posting(i) for i in range(40)])
    graph = build_graph(FakeLLM(clear=False), client)
    result, config = run(graph, "b", {"role": "Engineer", "location": "Texas"})
    assert result["__interrupt__"][0].value["questions"] == ["Which city?"]
    assert client.calls == []  # nothing is fetched while we wait

    result = graph.invoke(Command(resume=["Austin"]), config)
    assert result["clarifying_qa"] == [{"question": "Which city?", "answer": "Austin"}]
    assert result["brief"]


def test_too_few_postings_broadens_exactly_twice_then_continues():
    client = FakeClient([posting(i) for i in range(5)])
    graph = build_graph(FakeLLM(), client)
    result, _ = run(graph, "c")
    brief = result["brief"]
    assert brief["run_notes"]["broadening_retries"] == 2
    assert any("Only 5 relevant postings" in w for w in brief["run_notes"]["warnings"])
    assert all(i["confidence"] == "Low" for i in brief["insights"])
    assert brief["recommendations"]["salary_band"] is not None  # 5 salaries is the minimum


def test_more_than_200_postings_are_split_into_batches():
    graph = build_graph(FakeLLM(), FakeClient([posting(i) for i in range(230)]))
    result, _ = run(graph, "d")
    assert len(result["batch_results"]) == 6
    assert result["brief"]["run_notes"]["postings_analysed_for_skills"] == 230
    skills = {row["skill"]: row["count"] for row in result["stats"]["skills"]["top"]}
    assert skills == {"SQL": 230, "Python": 230}  # merged, counted once, "Kafka" not in any ad
    assert result["brief"]["recommendations"]["lead_skills"] == ["SQL"]  # invented one removed
