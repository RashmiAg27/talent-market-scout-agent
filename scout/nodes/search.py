"""Plan the search and fetch postings through tool calls."""
import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from scout.config import (COUNTRIES, DEFAULT_DAYS_OLD, DEFAULT_TARGET, MAX_TARGET,
                          MAX_TOOL_CALLS, MAX_TOOL_ROUNDS)
from scout.dedupe import dedupe
from scout.llm import LLMError
from scout.prompts import FETCH, PLAN
from scout.schemas import SearchPlan


def make_plan_search(llm):
    def plan_search(state):
        request = {k: state.get(k) for k in ("role", "location", "country", "seniority", "work_mode")}
        warnings = []
        try:
            plan = llm.structured(SearchPlan, PLAN, json.dumps(
                {"request": request, "clarifications": state.get("clarifying_qa", [])}))
        except LLMError as exc:
            warnings.append(f"Planner unavailable ({exc}); used the role and location as given.")
            plan = SearchPlan(title_variants=[state["role"]], where=state["location"])

        data = plan.model_dump()
        # Keep the model's numbers inside sensible limits.
        data["title_variants"] = [t for t in data["title_variants"] if t.strip()][:4] or [state["role"]]
        data["max_days_old"] = min(max(data["max_days_old"] or DEFAULT_DAYS_OLD, 7), 90)
        data["target_postings"] = min(max(data["target_postings"] or DEFAULT_TARGET, 50), MAX_TARGET)
        return {"search_plan": data, "warnings": warnings}

    return plan_search


def make_fetch_postings(llm, search_tool):
    def fetch_postings(state):
        plan, country = state["search_plan"], state["country"]
        if country not in COUNTRIES:
            return {"postings": [], "country_supported": False,
                    "warnings": [f"No job data available for country '{country}'."]}

        found = {"postings": list(state.get("postings", []))}
        logs, warnings = [], []

        def run(call) -> ToolMessage:
            message = search_tool.invoke({**call, "args": {**call["args"], "country": country}})
            found["postings"] = dedupe(found["postings"] + message.artifact["postings"])
            logs.append(message.artifact["log"])
            return message

        brief_plan = {k: plan[k] for k in ("title_variants", "where", "max_days_old", "target_postings")}
        messages = [SystemMessage(FETCH), HumanMessage(json.dumps(brief_plan))]
        try:
            model = llm.with_tools([search_tool])
            for _ in range(MAX_TOOL_ROUNDS):
                reply = model.invoke(messages)
                if not reply.tool_calls:
                    break
                messages.append(reply)
                for call in reply.tool_calls:
                    # every tool call needs a matching reply, even the ones we refuse
                    if len(logs) >= MAX_TOOL_CALLS:
                        messages.append(ToolMessage("Search budget used up.", tool_call_id=call["id"]))
                        continue
                    try:
                        messages.append(run(call))
                    except Exception as exc:  # bad arguments from the model
                        messages.append(ToolMessage(f"Invalid call: {exc}", tool_call_id=call["id"]))
                if len(found["postings"]) >= plan["target_postings"] or len(logs) >= MAX_TOOL_CALLS:
                    break
        except Exception as exc:
            warnings.append(f"Model-driven search failed ({type(exc).__name__}).")

        if not logs:  # the model never called the tool: run the plan ourselves
            warnings.append("Ran the search plan directly because the model made no tool call.")
            pages = -(-plan["target_postings"] // (50 * len(plan["title_variants"])))
            for i, title in enumerate(plan["title_variants"]):
                run({"name": search_tool.name, "id": f"direct-{i}", "type": "tool_call",
                     "args": {"title": title, "where": plan["where"],
                              "max_days_old": plan["max_days_old"], "pages": pages}})

        warnings += sorted({f"Job search problem: {entry['error']}" for entry in logs if "error" in entry})
        return {"postings": found["postings"], "search_log": logs, "warnings": warnings}

    return fetch_postings
