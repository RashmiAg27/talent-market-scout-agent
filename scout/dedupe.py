"""Remove repeated job ads."""
import re


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def dedupe(postings: list[dict]) -> list[dict]:
    """Drop repeats by id, and re-posts of the same title + employer + place."""
    seen_ids, seen_keys, unique = set(), set(), []
    for p in postings:
        key = (normalise(p["title"]), normalise(p["company"]), normalise(p["location"]))
        if p["id"] in seen_ids or (p["company"] and key in seen_keys):
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        unique.append(p)
    return unique
