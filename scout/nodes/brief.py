"""Day 1 placeholder: a plain count. Replaced by the analysed, structured brief on Day 2."""
from collections import Counter


def write_brief(state):
    postings = state.get("postings", [])
    employers = Counter(p["company"] for p in postings if p["company"])
    return {"brief": {
        "role": state.get("role"),
        "location": state.get("location"),
        "postings_found": len(postings),
        "top_employers": employers.most_common(5),
        "questions_and_answers": state.get("clarifying_qa", []),
        "assumptions": state.get("assumptions", []),
        "warnings": state.get("warnings", []),
    }}
