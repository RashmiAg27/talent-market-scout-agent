"""Decide whether the request is clear, and pause to ask the user if it is not."""
import json

from langgraph.types import interrupt

from scout.config import COUNTRIES, MAX_CLARIFY_ROUNDS, UNKNOWN_ROLE
from scout.llm import LLMError
from scout.prompts import CLARITY
from scout.schemas import ClarityCheck


def make_check_clarity(llm):
    def check_clarity(state):
        rounds = state.get("clarify_rounds", 0)
        request = {k: state.get(k) for k in ("role", "location", "seniority", "work_mode", "details")}
        user = json.dumps({"request": request, "country_hint": state.get("country"),
                           "earlier_questions_and_answers": state.get("clarifying_qa", [])})
        try:
            check = llm.structured(ClarityCheck, CLARITY, user)
        except LLMError as exc:
            # Degrade gracefully: search for what the user typed.
            check = ClarityCheck(
                is_clear=bool(state.get("role") and state.get("location")),
                role=state.get("role", ""), location=state.get("location", ""),
                country_code=state.get("country") or "us",
                questions=["Which job title should I search for?", "Which city and country?"],
                assumptions=[f"Clarity check unavailable ({exc}); used the request as typed."],
            )

        country = state.get("country") or check.country_code.lower()
        missing = not (check.role.strip() and check.location.strip())
        unsupported = country not in COUNTRIES
        questions = [q for q in check.questions if q.strip()][:3]
        if unsupported:
            questions = [f"Job data is not available for '{check.location}'. Which location in one of "
                         f"these countries should I use: {', '.join(sorted(COUNTRIES))}?"]

        if rounds < MAX_CLARIFY_ROUNDS and questions and (missing or unsupported or not check.is_clear):
            return {"pending_questions": questions}

        assumptions = list(check.assumptions)
        if not check.is_clear and rounds >= MAX_CLARIFY_ROUNDS:
            assumptions.append(f"Still ambiguous after {rounds} rounds of questions; "
                               f"assumed '{check.role}' in '{check.location}'.")
        return {
            "pending_questions": [],
            "role": check.role.strip() or state.get("role") or UNKNOWN_ROLE,
            "location": check.location.strip() or state.get("location") or "",
            "country": country,
            "assumptions": assumptions,
        }

    return check_clarity


def ask_user(state):
    """Pause the graph. interrupt() must come before any side effect, because the
    whole node runs again from the top when the run is resumed."""
    questions = state["pending_questions"]
    answers = interrupt({"type": "clarify", "questions": questions})

    if isinstance(answers, str):
        answers = [answers]
    answers = [str(a).strip() for a in (answers or [])]
    answers += [""] * (len(questions) - len(answers))
    qa = [{"question": q, "answer": a or "(no answer)"} for q, a in zip(questions, answers)]
    return {
        "clarifying_qa": state.get("clarifying_qa", []) + qa,
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "pending_questions": [],
    }


def route_after_clarity(state) -> str:
    return "ask_user" if state.get("pending_questions") else "plan_search"
