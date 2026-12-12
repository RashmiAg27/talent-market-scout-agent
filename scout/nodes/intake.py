"""Normalise the request and apply remembered preferences (long-term memory)."""
from langgraph.runtime import Runtime

FIELDS = ("role", "location", "seniority", "work_mode", "currency", "details", "country")


def intake(state, runtime: Runtime):
    """Tidy the raw request before any model sees it."""
    update = {f: (state.get(f) or "").strip() for f in FIELDS}
    update["currency"] = update["currency"].upper()
    update["country"] = update["country"].lower()
    update["user_id"] = state.get("user_id") or "default"
    update["clarify_rounds"] = 0
    update["clarifying_qa"] = []
    update["retry_count"] = 0

    assumptions = []
    store = runtime.store
    if store is not None:
        namespace = ("preferences", update["user_id"])
        if update["currency"] == "LOCAL":          # explicit way to forget the preference
            store.delete(namespace, "currency")
            update["currency"] = ""
        elif update["currency"]:
            store.put(namespace, "currency", {"value": update["currency"]})
        elif saved := store.get(namespace, "currency"):
            update["currency"] = saved.value["value"]
            assumptions.append(f"Used your saved currency preference: {update['currency']}.")
    if update["work_mode"]:
        assumptions.append(f"Adzuna cannot filter by work mode, so '{update['work_mode']}' was not "
                           f"applied to the search.")
    update["assumptions"] = assumptions
    return update
