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
