"""Confidence tags, insights and hiring outlook: fixed rules, not model judgement."""
from scout.config import (AGEING_OPEN_ADS, AGEING_SHARE, COMPETITIVE_EMPLOYERS,
                          COMPETITIVE_OPEN_ADS, HARD_OPEN_ADS, HIGH_N, MAX_PAY_SPREAD,
                          MEDIUM_N, MIN_PAY_SHARE, MIN_SKILL_SHARE)
from scout.schemas import Insight

LEVELS = ["Low", "Medium", "High"]


def confidence(n: int, weaknesses: list[str] | None = None) -> tuple[str, str]:
    """Start from the number of postings, drop one level per weakness."""
    base = 2 if n >= HIGH_N else 1 if n >= MEDIUM_N else 0
    weaknesses = weaknesses or []
    level = LEVELS[max(base - len(weaknesses), 0)]
    return level, "; ".join([f"{n} postings"] + weaknesses)


def money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def percent(share: float) -> str:
    return f"{share:.0%}"


def build_insights(stats: dict, urls: dict[str, str], widened: bool) -> list[Insight]:
    demand, pay, skills = stats["demand"], stats["pay"], stats["skills"]
    common = ["search area was widened beyond the request"] if widened else []
    insights = []

    def add(dimension, finding, n, weaknesses=(), ids=()):
        level, reason = confidence(n, common + list(weaknesses))
        insights.append(Insight(dimension=dimension, finding=finding, confidence=level,
                                confidence_reason=reason, postings_count=n,
                                evidence=[urls[i] for i in list(ids)[:3] if urls.get(i)]))

    n = demand["relevant"]
    if not n:
        add("demand", "No relevant postings were found for this search.", 0)
        return insights

    finding = f"{n} relevant postings were found and analysed."
    if stats["reported_matches"]:
        finding += (f" Adzuna reports {stats['reported_matches']:,} ads for the title "
                    f"'{stats['primary_title']}' in this search area.")
    add("demand", finding, n)

    if demand["median_age_days"] is not None:
        add("demand", f"{percent(demand['share_last_7_days'])} of ads were posted in the last 7 days; "
                      f"the median ad is {demand['median_age_days']:g} days old.", demand["dated"])

    top = demand["top_employers"][:3]
    if top:
        listed = ", ".join(f"{e['name']} ({e['count']})" for e in top)
        add("demand", f"{demand['distinct_employers']} different employers are hiring; "
                      f"the most active are {listed}.", n, ids=[e["posting_ids"][0] for e in top])

    currency = stats["currency"]
    if pay["n_disclosed"]:
        weak = []
        if pay["disclosure_share"] < MIN_PAY_SHARE:
            weak.append(f"only {percent(pay['disclosure_share'])} of ads state pay")
        if (pay["p75"] - pay["p25"]) / pay["median"] > MAX_PAY_SPREAD:
            weak.append("salaries vary widely")
        add("compensation", f"Median advertised pay is {money(pay['median'], currency)} a year; the middle "
                            f"50% of ads fall between {money(pay['p25'], currency)} and "
                            f"{money(pay['p75'], currency)}.", pay["n_disclosed"], weak, pay["posting_ids"])
    add("compensation", f"{percent(pay['disclosure_share'])} of relevant ads ({pay['n_disclosed']} of {n}) "
                        f"state usable employer pay.", n, ids=pay["posting_ids"])

    analysed = skills["postings_analysed"]
    for row in skills["top"][:5]:
        weak = []
        if row["share"] < MIN_SKILL_SHARE:
            weak.append(f"mentioned in under {percent(MIN_SKILL_SHARE)} of ads")
        add("skills", f"{row['skill']} is requested in {percent(row['share'])} of ads "
                      f"({row['count']} of {analysed}).", row["count"], weak, row["posting_ids"])
    return insights


def hiring_outlook(stats: dict, days_searched: int) -> tuple[str, str]:
    """(rating, factual reason). Demand-side only: we have no data on candidate supply."""
    demand = stats["demand"]
    n, employers = demand["relevant"], demand["distinct_employers"]
    if n < MEDIUM_N:
        return "Competitive", (f"Only {n} relevant postings were found, too few to judge the market; "
                               f"treat this middle rating as a placeholder.")
    open_ads = stats["estimated_open_ads"]
    # With a longer date window old ads are expected, so ageing only counts within 30 days.
    ageing = days_searched <= 30 and demand["share_older_14_days"] >= AGEING_SHARE
    if open_ads >= HARD_OPEN_ADS or (ageing and open_ads >= AGEING_OPEN_ADS):
        extra = (f" and {percent(demand['share_older_14_days'])} of ads are over 14 days old"
                 if ageing else "")
        return "Hard to fill", f"About {open_ads:,} relevant ads are open{extra}."
    if open_ads >= COMPETITIVE_OPEN_ADS or employers >= COMPETITIVE_EMPLOYERS:
        return "Competitive", f"About {open_ads:,} relevant ads are open from {employers} employers in the sample."
    return "Favourable", f"Demand is modest: about {open_ads:,} relevant ads from {employers} employers."
