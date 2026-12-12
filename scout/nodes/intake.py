FIELDS = ("role", "location", "seniority", "work_mode", "currency", "details", "country")


def intake(state):
    """Tidy the raw request before any model sees it."""
    update = {f: (state.get(f) or "").strip() for f in FIELDS}
    update["currency"] = update["currency"].upper()
    update["country"] = update["country"].lower()
    update["clarify_rounds"] = 0
    update["clarifying_qa"] = []
    update["retry_count"] = 0
    return update
