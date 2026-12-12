"""Graph wiring: nodes, edges and the routing decisions."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scout.nodes.brief import write_brief
from scout.nodes.clarify import ask_user, make_check_clarity, route_after_clarity
from scout.nodes.intake import intake
from scout.nodes.search import make_fetch_postings, make_plan_search
from scout.state import AgentState
from scout.tools import make_search_tool


def build_graph(llm, client, checkpointer=None):
    graph = StateGraph(AgentState)
    graph.add_node("intake", intake)
    graph.add_node("check_clarity", make_check_clarity(llm))
    graph.add_node("ask_user", ask_user)
    graph.add_node("plan_search", make_plan_search(llm))
    graph.add_node("fetch_postings", make_fetch_postings(llm, make_search_tool(client)))
    graph.add_node("write_brief", write_brief)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "check_clarity")
    graph.add_conditional_edges("check_clarity", route_after_clarity, ["ask_user", "plan_search"])
    graph.add_edge("ask_user", "check_clarity")
    graph.add_edge("plan_search", "fetch_postings")
    graph.add_edge("fetch_postings", "write_brief")
    graph.add_edge("write_brief", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())
