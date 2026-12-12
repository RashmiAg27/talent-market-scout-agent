"""Every number in the brief is computed here, in plain Python."""
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone

from scout.dedupe import normalise
from scout.salary import yearly_salary
from scout.skills import count_skills

SUFFIXES = r"\b(pvt|private|ltd|limited|inc|llc|llp|plc|gmbh|corp|corporation|co)\b"


def _employer_key(name: str) -> str:
    return " ".join(re.sub(SUFFIXES, " ", normalise(name)).split()) or normalise(name)


def _age_days(created: str, now: datetime) -> int | None:
    try:
        when = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max((now - when).days, 0)


def demand_stats(postings: list[dict], now: datetime) -> dict:
    ages = [a for a in (_age_days(p["created"], now) for p in postings) if a is not None]
    names, ids = Counter(), defaultdict(list)
    spelling = {}
    for p in postings:
        if p["company"]:
            key = _employer_key(p["company"])
            spelling.setdefault(key, p["company"])
            names[key] += 1
            ids[key].append(p["id"])
    return {
        "relevant": len(postings),
        "dated": len(ages),
        "median_age_days": statistics.median(ages) if ages else None,
        "share_last_7_days": sum(a <= 7 for a in ages) / len(ages) if ages else 0.0,
        "share_older_14_days": sum(a > 14 for a in ages) / len(ages) if ages else 0.0,
        "distinct_employers": len(names),
        "top_employers": [{"name": spelling[k], "count": n, "posting_ids": ids[k]}
                          for k, n in names.most_common(5)],
    }


def pay_stats(postings: list[dict], currency: str, rate: float = 1.0) -> dict:
    values, ids, statuses = [], [], Counter()
    for p in postings:
        value, status = yearly_salary(p, currency)
        statuses[status] += 1
        if value is not None:
            values.append(value * rate)
            ids.append(p["id"])
    n = len(values)
    if n >= 2:
        p25, median, p75 = statistics.quantiles(values, n=4, method="inclusive")
    elif n == 1:
        p25 = median = p75 = values[0]
    else:
        p25 = median = p75 = None
    round_ = lambda v: None if v is None else round(v)
    return {
        "n_disclosed": n,
        "disclosure_share": n / len(postings) if postings else 0.0,
        "p25": round_(p25), "median": round_(median), "p75": round_(p75),
        "excluded_predicted": statuses["predicted"],
        "excluded_unusable": statuses["unusable"],
        "posting_ids": ids,
    }


def skill_stats(skills_by_posting: dict[str, list[str]]) -> dict:
    return {"postings_analysed": len(skills_by_posting),
            "top": count_skills(skills_by_posting)[:12]}
