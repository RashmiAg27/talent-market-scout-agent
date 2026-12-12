"""Graph wiring: nodes, edges and the routing decisions.

    intake -> check_clarity <-> ask_user
                  |
              plan_search -> (review_plan) -> fetch_postings -> screen_relevance
                                                    ^                  |
                                                    +-- broaden_search (too few, max 2)
                                                     |
                        prepare_analysis -> extract_batch (xN) -> aggregate_stats -> write_brief
"""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scout.fx import get_rate
from scout.nodes.analyse import (fan_out, make_aggregate_stats, make_extract_batch,
                                 prepare_analysis)
from scout.nodes.brief import make_write_brief
from scout.nodes.clarify import ask_user, make_check_clarity, route_after_clarity
from scout.nodes.intake import intake
from scout.nodes.screen import broaden_search, make_screen_relevance, route_enough
from scout.nodes.search import (make_fetch_postings, make_plan_search, review_plan,
                                route_after_plan)
from scout.state import AgentState
from scout.tools import make_search_tool


def build_graph(llm, client, checkpointer=None, rate_provider=get_rate, store=None):
    graph = StateGraph(AgentState)
    graph.add_node("intake", intake)
    graph.add_node("check_clarity", make_check_clarity(llm))
    graph.add_node("ask_user", ask_user)
    graph.add_node("plan_search", make_plan_search(llm))
    graph.add_node("review_plan", review_plan)
    graph.add_node("fetch_postings", make_fetch_postings(llm, make_search_tool(client)))
    graph.add_node("screen_relevance", make_screen_relevance(llm))
    graph.add_node("broaden_search", broaden_search)
    graph.add_node("prepare_analysis", prepare_analysis)
    graph.add_node("extract_batch", make_extract_batch(llm))
    graph.add_node("aggregate_stats", make_aggregate_stats(rate_provider))
    graph.add_node("write_brief", make_write_brief(llm))

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "check_clarity")
    # decision 1: is the request clear?
    graph.add_conditional_edges("check_clarity", route_after_clarity, ["ask_user", "plan_search"])
    graph.add_edge("ask_user", "check_clarity")
    graph.add_conditional_edges("plan_search", route_after_plan, ["review_plan", "fetch_postings"])
    graph.add_edge("review_plan", "fetch_postings")
    graph.add_edge("fetch_postings", "screen_relevance")
    # decision 2: enough postings?
    graph.add_conditional_edges("screen_relevance", route_enough, ["broaden_search", "prepare_analysis"])
    graph.add_edge("broaden_search", "fetch_postings")
    graph.add_conditional_edges("prepare_analysis", fan_out, ["extract_batch", "aggregate_stats"])
    graph.add_edge("extract_batch", "aggregate_stats")
    graph.add_edge("aggregate_stats", "write_brief")
    graph.add_edge("write_brief", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver(), store=store)
