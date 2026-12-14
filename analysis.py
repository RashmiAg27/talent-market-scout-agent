"""Every number and judgement in the brief, in plain Python. No LLM in this file."""
import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from schemas import (AdRow, CompetitorRow, Insight, KeyMetric, SalaryBand, SalaryStats,
                     SkillStat)

# Confidence is judged from the ads behind each claim, not from the whole search.
# At n=30 a proportion is within about +/-18 points (95%), and medians and quartiles stop
# jumping around; below n=10 a couple of ads can change the answer.
HIGH_N = 30
MEDIUM_N = 10
MAX_EMPLOYER_SHARE = 0.30  # one level down if one employer supplies more of the sample than this
MAX_PAY_RATIO = 1.8        # one level down if p75 / p25 of pay is wider than this
MIN_PAY_SHARE = 0.20       # pay insights drop a level if fewer ads than this state pay
MIN_SKILL_SHARE = 0.15     # skills in fewer ads than this drop a level
MIN_SKILL_ADS = 3          # skills seen in fewer ads than this are not shown
MIN_KNOWN_EMPLOYERS = 0.5  # say nothing about staffing agencies if most employers are "unknown"
MIN_PAY_FOR_BAND = 5       # no median and no salary band from fewer salaries than this
MIN_PAY_FOR_TAILS = 20     # p10 and p90 need at least this many salaries
OUTLIER_MULTIPLE = 3       # pay above this many times the median is flagged, not dropped

# Hiring outlook (demand-side signals only)
HARD_OPEN_ADS = 2000       # this much estimated demand alone means hard to fill
AGEING_OPEN_ADS = 100      # ... or at least this many ads, mostly older than 14 days
AGEING_SHARE = 0.60
COMPETITIVE_OPEN_ADS = 150
COMPETITIVE_EMPLOYERS = 30


# ---- removing duplicates ------------------------------------------------------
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


# ---- salaries -----------------------------------------------------------------
# Adzuna gives numbers without a period. A value inside the plausible yearly range is taken
# as yearly. Otherwise we use a period stated in the ad text, then the size of the number.
# Values we cannot place are excluded rather than guessed.

# currency: (hourly range, monthly range, yearly range)
RANGES = {
    "USD": ((5, 300), (1_000, 14_999), (15_000, 1_000_000)),
    "GBP": ((5, 300), (1_000, 11_999), (12_000, 800_000)),
    "EUR": ((5, 300), (1_000, 11_999), (12_000, 800_000)),
    "CHF": ((10, 300), (2_000, 19_999), (25_000, 1_000_000)),
    "CAD": ((10, 300), (1_500, 14_999), (20_000, 1_000_000)),
    "AUD": ((10, 300), (2_000, 19_999), (25_000, 1_000_000)),
    "NZD": ((10, 300), (2_000, 19_999), (25_000, 1_000_000)),
    "SGD": ((5, 300), (1_000, 14_999), (15_000, 1_500_000)),
    "INR": ((50, 3_000), (8_000, 99_999), (100_000, 50_000_000)),
    "ZAR": ((20, 1_500), (4_000, 79_999), (80_000, 10_000_000)),
    "PLN": ((15, 400), (3_000, 39_999), (40_000, 3_000_000)),
    "BRL": ((7, 300), (1_300, 29_999), (30_000, 3_000_000)),
    "MXN": ((30, 1_500), (5_000, 99_999), (100_000, 10_000_000)),
}
PER_YEAR = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}
PERIOD_HINTS = {
    "hour": r"per hour|an hour|/\s?hour|/\s?hr\b|hourly|\bp/h\b",
    "day": r"per day|a day\b|/\s?day|day rate",
    "week": r"per week|a week\b|/\s?week",
    "month": r"per month|a month\b|/\s?month|\bpcm\b",
}


def stated_period(text: str) -> str | None:
    found = [period for period, pattern in PERIOD_HINTS.items() if re.search(pattern, text.lower())]
    return found[0] if len(found) == 1 else None


def annualise(value: float, currency: str, hint: str | None) -> tuple[float, str] | None:
    """(yearly amount, the period the ad's figure was read as), or None if it cannot be told."""
    hourly, monthly, yearly = RANGES[currency]
    if value > yearly[1]:
        return None
    if value >= yearly[0]:
        return value, "year"
    if hint:
        period = hint
    elif hourly[0] <= value <= hourly[1]:
        period = "hour"
    elif monthly[0] <= value <= monthly[1]:
        period = "month"
    else:
        return None
    result = value * PER_YEAR[period]
    return (result, period) if yearly[0] <= result <= yearly[1] else None


def yearly_salary(posting: dict, currency: str) -> tuple[float | None, str, str | None]:
    """(yearly midpoint, status, original period). Status: ok | none | predicted | unusable."""
    raw = [v for v in (posting.get("salary_min"), posting.get("salary_max")) if v and v > 0]
    if not raw:
        return None, "none", None
    if posting.get("salary_is_predicted"):
        return None, "predicted", None  # Adzuna's own estimate, not what the employer offers
    hint = stated_period(f"{posting.get('title', '')} {posting.get('description', '')}")
    values = [annualise(v, currency, hint) for v in raw]
    values = [v for v in values if v is not None]
    if not values:
        return None, "unusable", None
    return sum(v for v, _ in values) / len(values), "ok", values[0][1]


# ---- skills --------------------------------------------------------------
# canonical name -> spellings that mean the same thing
ALIASES = {
    "PostgreSQL": ["postgresql", "postgres", "postgre sql"],
    "JavaScript": ["javascript", "js", "java script", "es6"],
    "TypeScript": ["typescript", "ts"],
    "Node.js": ["node.js", "nodejs", "node js", "node"],
    "React": ["react", "react.js", "reactjs"],
    "Microsoft Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "power-bi"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Google Cloud": ["google cloud", "gcp", "google cloud platform"],
    "Machine Learning": ["machine learning", "ml"],
    "Artificial Intelligence": ["artificial intelligence", "ai"],
    "CI/CD": ["ci/cd", "cicd", "ci cd", "continuous integration"],
    ".NET": [".net", "dotnet", "dot net"],
    "Go": ["golang", "go"],
    "Communication": ["communication", "communicate", "communicating"],
    "Data Analysis": ["data analysis", "data analytics", "analytics"],
    "C++": ["c++", "cpp", "c/c++"],
}
ALIAS_LOOKUP = {alias: name for name, aliases in ALIASES.items() for alias in aliases}

# skills whose version number is not a different skill: "C++11" is C++, "Python 3" is Python
VERSIONED = re.compile(r"(c\+\+|python|java|html|css|angular|php|spring|vue|\.net)\s*v?\d+(\.\d+)*")


def skill_key(skill: str) -> str:
    text = re.sub(r"\s+", " ", skill.lower()).strip(" ,:;").rstrip(".")
    text = re.sub(r"\s+skills?$", "", text)
    versioned = VERSIONED.fullmatch(text)
    return versioned.group(1) if versioned else text


def canonical(skill: str) -> str:
    key = skill_key(skill)
    if key in ALIAS_LOOKUP:
        return ALIAS_LOOKUP[key]
    name = skill.strip(" ,:;").rstrip(".")
    if VERSIONED.fullmatch(name.lower()):
        name = re.sub(r"\s*[vV]?\d+(\.\d+)*$", "", name)
    if len(key) <= 3:
        return name.upper()
    name = re.sub(r"(?i)\s+skills?$", "", name)
    return name.capitalize() if name.islower() else name


def merge_key(name: str) -> str:
    """'Power-BI', 'power bi' and 'PowerBI' collapse; 'C', 'C++' and 'C#' do not."""
    return re.sub(r"[\s\-_./]", "", name.lower())


def mentions(term: str, text: str, whole: bool) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(term) + (r"(?![a-z0-9+#])" if whole else "")
    return re.search(pattern, text) is not None


def grounded(skill: str, text: str) -> bool:
    """True if the ad really mentions this skill. This stops the model from inventing
    skills that are merely typical for the role."""
    text = text.lower()
    # drop version numbers in the ad too, so "C++" is found in "C++11"
    text = re.sub(r"(c\+\+|python|java|html|css|angular|php|spring|vue|\.net)\s*v?\d+(\.\d+)*", r"\1 ", text)
    spellings = {skill_key(skill), *ALIASES.get(canonical(skill), [])}
    if any(s and mentions(s, text, whole=True) for s in spellings):
        return True
    # allow word-form differences such as "analytical" / "analytics"
    words = skill_key(skill).split()
    return bool(words) and all(
        mentions(w[:6], text, whole=False) if len(w) > 6 else mentions(w, text, whole=True)
        for w in words)


def count_skills(skills_by_posting: dict[str, list[str]], required: dict | None = None,
                 preferred: dict | None = None) -> list[dict]:
    """Count each skill once per posting, most common first. `kind` says whether the ads that
    make a distinction call it required or only preferred."""
    def marked(source, posting_ids, key):
        return sum(key in {merge_key(canonical(s)) for s in (source or {}).get(i, [])}
                   for i in posting_ids)

    ids, spellings = defaultdict(set), defaultdict(Counter)
    for posting_id, skills in skills_by_posting.items():
        for skill in skills:
            name = canonical(skill)
            if not name:
                continue
            ids[merge_key(name)].add(posting_id)
            spellings[merge_key(name)][name] += 1
    total = len(skills_by_posting)
    rows = []
    for k, v in ids.items():
        need, nice = marked(required, v, k), marked(preferred, v, k)
        rows.append({"skill": spellings[k].most_common(1)[0][0], "count": len(v),
                     "share": len(v) / total, "posting_ids": sorted(v),
                     "kind": "must_have" if need > nice else "nice_to_have" if nice > need else "unknown"})
    return sorted(rows, key=lambda r: (-r["count"], r["skill"].lower()))


# ---- statistics ----------------------------------------------------------
COMPANY_SUFFIXES = r"\b(pvt|private|ltd|limited|inc|llc|llp|plc|gmbh|corp|corporation|co)\b"


def employer_key(name: str) -> str:
    return " ".join(re.sub(COMPANY_SUFFIXES, " ", normalise(name)).split()) or normalise(name)


def age_in_days(created: str, now: datetime) -> int | None:
    try:
        when = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max((now - when).days, 0)


def demand_stats(postings: list[dict], now: datetime) -> dict:
    ages = [a for a in (age_in_days(p["created"], now) for p in postings) if a is not None]
    names, ids, spelling = Counter(), defaultdict(list), {}
    for p in postings:
        if p["company"]:
            key = employer_key(p["company"])
            spelling.setdefault(key, p["company"])
            names[key] += 1
            ids[key].append(p["id"])
    return {
        "relevant": len(postings),
        "ids": [p["id"] for p in postings],
        "dated_ids": [p["id"] for p in postings if age_in_days(p["created"], now) is not None],
        "dated": len(ages),
        "median_age_days": statistics.median(ages) if ages else None,
        "share_last_7_days": sum(a <= 7 for a in ages) / len(ages) if ages else 0.0,
        "share_older_14_days": sum(a > 14 for a in ages) / len(ages) if ages else 0.0,
        "distinct_employers": len(names),
        "top_employers": [{"name": spelling[k], "count": n, "posting_ids": ids[k]}
                          for k, n in names.most_common(5)],
    }


def pay_stats(postings: list[dict], currency: str, rate: float = 1.0) -> dict:
    values, ids, ads, statuses = [], [], [], Counter()
    for p in postings:
        value, status, period = yearly_salary(p, currency)
        statuses[status] += 1
        if value is not None:
            values.append(value * rate)
            ids.append(p["id"])
            ads.append({"id": p["id"], "company": p.get("company") or "Employer not named",
                        "title": p.get("title", ""), "posted": p.get("created", "")[:10],
                        "pay": round(value * rate), "period": period, "url": p.get("url", "")})

    n = len(values)
    if n >= 2:
        p25, median, p75 = statistics.quantiles(values, n=4, method="inclusive")
    elif n == 1:
        p25 = median = p75 = values[0]
    else:
        p25 = median = p75 = None
    rounded = lambda v: None if v is None else round(v)

    p10 = p90 = None
    if n >= MIN_PAY_FOR_TAILS:
        deciles = statistics.quantiles(values, n=10, method="inclusive")
        p10, p90 = deciles[0], deciles[-1]
    for ad in ads:
        ad["outlier"] = ad["pay"] > OUTLIER_MULTIPLE * median

    # is one employer dominating the pay sample?
    employers = Counter(employer_key(a["company"]) for a in ads if a["company"] != "Employer not named")
    top_employer, top_share, without_top = None, 0.0, None
    if employers:
        key, count = employers.most_common(1)[0]
        top_share = count / n
        if top_share > MAX_EMPLOYER_SHARE and count < n and count > 1:
            top_employer = next(a["company"] for a in ads if employer_key(a["company"]) == key)
            without_top = round(statistics.median(
                v for v, a in zip(values, ads) if employer_key(a["company"]) != key))
    return {
        "n_disclosed": n,
        "disclosure_share": n / len(postings) if postings else 0.0,
        "p10": rounded(p10), "p90": rounded(p90),
        "top_employer": top_employer, "top_employer_share": top_share,
        "median_excluding_top_employer": without_top,
        "outlier_ids": [a["id"] for a in ads if a["outlier"]],
        "p25": rounded(p25), "median": rounded(median), "p75": rounded(p75),
        "excluded_predicted": statuses["predicted"],
        "excluded_unusable": statuses["unusable"],
        "posting_ids": ids,
        "ads": sorted(ads, key=lambda a: -a["pay"]),
    }


# ---- the titles employers actually use ------------------------------------
SENIORITY_WORDS = r"(?i)\b(junior|jr|senior|sr|principal|intern|trainee|entry[- ]level)\b\.?|^(lead|staff)\b"


def clean_title(title: str) -> str:
    """'Sr. Data Analyst II - Pune (Job ID 42)' -> 'Data Analyst'."""
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", title)
    text = re.split(r"\s+[-–—]\s+|\||,|:", text)[0]
    text = re.sub(SENIORITY_WORDS, " ", text.strip())
    words = [w for w in text.split() if not re.search(r"\d", w) and w.upper() not in {"I", "II", "III", "IV"}]
    return " ".join(words).strip(" -–/.") or title.strip()


def title_stats(postings: list[dict]) -> list[dict]:
    """The most used titles, with their share of relevant ads."""
    ids, spellings = defaultdict(list), defaultdict(Counter)
    for p in postings:
        name = clean_title(p["title"])
        ids[normalise(name)].append(p["id"])
        spellings[normalise(name)][name] += 1
    rows = []
    for key, found in ids.items():
        name = spellings[key].most_common(1)[0][0]
        rows.append({"title": name.title() if name.isupper() and len(name) > 4 else name,
                     "ads": len(found), "share": len(found) / len(postings), "posting_ids": found})
    return sorted(rows, key=lambda r: (-r["ads"], r["title"].lower()))[:5]


def recommended_title(titles: list[dict], role: str, seniority: str, relevant: int) -> tuple[str, str]:
    """(title for the ad, the evidence for it)."""
    title = titles[0]["title"] if titles else role
    if seniority and seniority.lower() not in title.lower():
        title = f"{seniority.capitalize()} {title}"
    if not titles:
        return title, "The requested title; there is no market data to improve on it."
    return title, (f"{titles[0]['ads']} of {relevant} relevant ads use '{titles[0]['title']}', "
                   f"ignoring seniority words.")


# ---- employer type (the model labels each employer once; Python counts) ------
def agency_stats(postings: list[dict], profiles: list[dict]) -> dict:
    kinds = {employer_key(p["name"]): p["employer_type"] for p in profiles}
    named = [p for p in postings if p["company"]]
    employers = {employer_key(p["company"]) for p in named}
    known = sum(kinds.get(e, "unknown") != "unknown" for e in employers)
    ids = [p["id"] for p in named if kinds.get(employer_key(p["company"])) == "staffing_agency"]
    return {"named_ads": len(named), "named_ids": [p["id"] for p in named], "agency_ads": len(ids),
            "agency_ids": ids, "share": len(ids) / len(named) if named else 0.0,
            "known_share": known / len(employers) if employers else 0.0, "types": kinds}


def agency_insight(agency: dict, postings: dict[str, dict]) -> Insight | None:
    """None when too many employers are unknown to say anything."""
    if not agency["named_ads"] or agency["known_share"] < MIN_KNOWN_EMPLOYERS:
        return None
    level, reason = confidence(agency["named_ads"], ["employer type is the model's judgement"]
                               + concentration(agency["named_ids"], postings))
    return Insight(dimension="demand",
                   statement=f"{agency['agency_ads']} of {agency['named_ads']} ads are from staffing agencies.",
                   confidence=level, confidence_reason=reason, supporting_postings=agency["named_ads"],
                   evidence_posting_ids=agency["agency_ids"][:3])


# ---- confidence, insights and outlook: fixed rules, not model judgement --
def confidence(n: int, weaknesses: list[str] | None = None) -> tuple[str, str]:
    """Start from the number of ads behind the claim, then drop one level per weakness."""
    base = 2 if n >= HIGH_N else 1 if n >= MEDIUM_N else 0
    weaknesses = weaknesses or []
    level = ["Low", "Medium", "High"][max(base - len(weaknesses), 0)]
    return level, "; ".join([f"{n} ad{'' if n == 1 else 's'}"] + weaknesses)


def concentration(ids: list[str], postings: dict[str, dict]) -> list[str]:
    """A weakness if one employer supplies too much of the sample."""
    names = Counter(employer_key(postings[i]["company"]) for i in ids
                    if postings.get(i, {}).get("company"))
    if not names:
        return []
    most = names.most_common(1)[0][1]
    return [f"{most} from one employer"] if len(ids) > 1 and most / len(ids) > MAX_EMPLOYER_SHARE else []


def money(value: float, currency: str) -> str:
    """'₹9.0L' for rupees from one lakh up, else 'USD 142,750'."""
    if currency == "INR":
        return f"₹{value / 100_000:.1f}L" if value >= 100_000 else f"₹{value:,.0f}"
    return f"{currency} {value:,.0f}"


def card_money(value: float, currency: str) -> str:
    """Short enough for a number card: 'USD 169K'. Rupees are already short as '₹9.0L'."""
    if currency != "INR" and value >= 10_000:
        return f"{currency} {value / 1000:,.0f}K"
    return money(value, currency)


def percent(share: float) -> str:
    return f"{share:.0%}"


def build_insights(stats: dict, postings: dict[str, dict], widened: bool) -> list[Insight]:
    demand, pay, skills = stats["demand"], stats["pay"], stats["skills"]
    common = ["search area was widened beyond the request"] if widened else []
    insights = []

    def add(dimension, finding, sample, weaknesses=(), examples=None):
        """`sample` is the ids of the ads behind this claim: it sets the confidence."""
        sample = list(sample)
        level, reason = confidence(len(sample), common + list(weaknesses)
                                   + concentration(sample, postings))
        examples = sample if examples is None else examples
        insights.append(Insight(dimension=dimension, statement=finding, confidence=level,
                                confidence_reason=reason, supporting_postings=len(sample),
                                evidence_posting_ids=[i for i in list(examples)[:3] if i in postings]))

    # demand
    n = demand["relevant"]
    if not n:
        add("demand", "No relevant postings were found for this search.", [])
        return insights
    everyone = demand["ids"]

    add("demand", f"{n} relevant postings were found and analysed.", everyone, examples=[])

    if stats.get("titles"):
        first = stats["titles"][0]
        add("demand", f"'{first['title']}' is the most used title: {first['ads']} of {n} ads.",
            everyone, examples=first["posting_ids"])

    if demand["median_age_days"] is not None:
        add("demand", f"{percent(demand['share_last_7_days'])} of ads were posted in the last 7 days; "
                      f"the median ad is {demand['median_age_days']:g} days old.",
            demand["dated_ids"], examples=[])

    top = demand["top_employers"][:3]
    if top:
        listed = ", ".join(f"{e['name']} ({e['count']})" for e in top)
        add("demand", f"{demand['distinct_employers']} different employers are hiring; "
                      f"the most active are {listed}.", [i for e in top for i in e["posting_ids"]],
            examples=[e["posting_ids"][0] for e in top])

    # compensation
    currency = stats["currency"]
    if pay["n_disclosed"] >= MIN_PAY_FOR_BAND:
        weak = []
        if pay["disclosure_share"] < MIN_PAY_SHARE:
            weak.append(f"only {percent(pay['disclosure_share'])} of ads state pay")
        if pay["p75"] / pay["p25"] > MAX_PAY_RATIO:
            weak.append(f"pay varies widely (p75 is {pay['p75'] / pay['p25']:.1f}x p25)")
        add("compensation", f"Median advertised pay is {money(pay['median'], currency)} a year; the middle "
                            f"50% of ads fall between {money(pay['p25'], currency)} and "
                            f"{money(pay['p75'], currency)}.", pay["posting_ids"], weak)
    else:
        add("compensation", f"Not enough ads state pay to give a range ({pay['n_disclosed']} of {n}; "
                            f"at least {MIN_PAY_FOR_BAND} are needed).", pay["posting_ids"])
    add("compensation", f"{percent(pay['disclosure_share'])} of relevant ads ({pay['n_disclosed']} of {n}) "
                        f"state usable employer pay.", everyone, examples=pay["posting_ids"])

    # skills
    analysed = skills["postings_analysed"]
    for row in skills["top"][:5]:
        weak = []
        if row["share"] < MIN_SKILL_SHARE:
            weak.append(f"mentioned in under {percent(MIN_SKILL_SHARE)} of ads")
        weak += concentration(row["posting_ids"], postings)
        add("skills", f"{row['skill']} is requested in {percent(row['share'])} of ads "
                      f"({row['count']} of {analysed}).", skills["analysed_ids"], weak,
            examples=row["posting_ids"])
    return insights


def hiring_outlook(stats: dict, days_searched: int, seniority: str = "") -> tuple[str, str]:
    """(rating, one plain-English reason). Demand-side only: we have no data on candidate supply."""
    demand = stats["demand"]
    n, employers = demand["relevant"], demand["distinct_employers"]
    if not n:
        return "Competitive", "No relevant ads were found, so the market cannot be judged."
    if n < MEDIUM_N:
        return "Competitive", (f"Only {n} relevant ads were found, too few to judge the market; "
                               f"treat this middle rating as a placeholder.")
    level = f"{seniority.lower()} " if seniority else ""
    sample = (f"{employers} employers are advertising {n} relevant {level}roles, and "
              f"{stats['pay']['n_disclosed']} of those ads show pay.")
    open_ads = stats["estimated_open_ads"]
    # With a longer date window old ads are expected, so ageing only counts within 30 days.
    ageing = days_searched <= 30 and demand["share_older_14_days"] >= AGEING_SHARE
    if open_ads >= HARD_OPEN_ADS or (ageing and open_ads >= AGEING_OPEN_ADS):
        extra = (f", and {percent(demand['share_older_14_days'])} of those read are over 14 days old"
                 if ageing else "")
        return "Hard to fill", (f"The job board lists about {open_ads:,} matching ads from many "
                                f"employers{extra}.")
    if open_ads >= COMPETITIVE_OPEN_ADS:
        return "Competitive", f"About {open_ads:,} matching ads are listed; {sample}"
    if employers >= COMPETITIVE_EMPLOYERS:
        return "Competitive", sample[0].upper() + sample[1:]
    return "Favourable", f"Demand is modest: {sample}"


# ---- the sections of the brief ----------------------------------------------
def short_date(day: str) -> str:
    """'2026-12-14' -> '14 Dec 2026'."""
    try:
        when = datetime.fromisoformat(day[:10])
    except ValueError:
        return day or "unknown date"
    return f"{when.day} {when:%b %Y}"


def brief_title(role: str, location: str, seniority: str, work_mode: str) -> str:
    """'Junior software engineer · Bangalore', in sentence case (BI and DevOps stay as they are)."""
    if seniority and seniority.lower() not in role.lower():
        role = f"{seniority} {role}"
    role = " ".join(w.lower() if w[1:].islower() else w for w in role.split())
    return " · ".join(part for part in (role[:1].upper() + role[1:], location, work_mode) if part)


def rate(sample: list[str], postings: dict[str, dict], widened: bool = False) -> tuple[str, str]:
    """Confidence for any claim resting on these ads."""
    weak = ["search area was widened beyond the request"] if widened else []
    return confidence(len(sample), weak + concentration(sample, postings))


def salary_band(stats: dict, postings: dict[str, dict], widened: bool) -> SalaryBand | None:
    pay, currency = stats["pay"], stats["currency"]
    if pay["n_disclosed"] < MIN_PAY_FOR_BAND:
        return None
    weak = []
    if pay["disclosure_share"] < MIN_PAY_SHARE:
        weak.append(f"only {percent(pay['disclosure_share'])} of ads state pay")
    if pay["p75"] / pay["p25"] > MAX_PAY_RATIO:
        weak.append(f"pay varies widely (p75 is {pay['p75'] / pay['p25']:.1f}x p25)")
    if widened:
        weak.append("search area was widened beyond the request")
    level, reason = confidence(pay["n_disclosed"], weak + concentration(pay["posting_ids"], postings))
    return SalaryBand(low=pay["p25"], median=pay["median"], high=pay["p75"], currency=currency,
                      based_on_postings=pay["n_disclosed"], confidence=level, confidence_reason=reason,
                      display=f"{money(pay['p25'], currency)} to {money(pay['p75'], currency)} a year")


def salary_stats(stats: dict) -> SalaryStats:
    pay, currency = stats["pay"], stats["currency"]
    n, relevant = pay["n_disclosed"], stats["demand"]["relevant"]
    enough = n >= MIN_PAY_FOR_BAND
    fields = {key: pay[key] if enough else None for key in ("p10", "p25", "median", "p75", "p90")}
    return SalaryStats(
        currency=currency, n=n, relevant=relevant, disclosure_rate=pay["disclosure_share"], **fields,
        median_display=money(pay["median"], currency) if enough else None,
        median_excluding_top_employer=pay["median_excluding_top_employer"] if enough else None,
        outlier_posting_ids=pay["outlier_ids"], excluded_predicted=pay["excluded_predicted"],
        excluded_unusable=pay["excluded_unusable"],
        summary=(f"Based on {n} ads that state pay ({percent(pay['disclosure_share'])} of ads)."),
        hidden_reason=None if enough else (f"Not enough ads state pay to give a range: {n} of {relevant}, "
                                           f"and at least {MIN_PAY_FOR_BAND} are needed."))


def key_metrics(stats: dict, postings: dict[str, dict], band: SalaryBand | None,
                widened: bool) -> list[KeyMetric]:
    demand, pay = stats["demand"], stats["pay"]
    n, paid = demand["relevant"], pay["n_disclosed"]
    level, _ = rate(demand["ids"], postings, widened)
    metrics = [KeyMetric(label="Relevant ads found", value=n, display_value=f"{n:,}", confidence=level,
                         sample_note=f"{demand['distinct_employers']} employers")]
    metrics.append(KeyMetric(
        label="Median advertised pay", value=band.median if band else None,
        display_value=card_money(band.median, band.currency) if band else "Not enough data",
        confidence=band.confidence if band else "Low", sample_note=f"{paid} ads"))
    metrics.append(KeyMetric(
        label="Ads that show pay", value=pay["disclosure_share"] if n else None,
        display_value=percent(pay["disclosure_share"]) if n else "No data", confidence=level,
        sample_note=f"{paid} of {n} ads"))
    recent_level, _ = rate(demand["dated_ids"], postings, widened)
    known = demand["median_age_days"] is not None
    metrics.append(KeyMetric(
        label="Posted in last 7 days", value=demand["share_last_7_days"] if known else None,
        display_value=percent(demand["share_last_7_days"]) if known else "No data",
        confidence=recent_level,
        sample_note=f"median {demand['median_age_days']:g} days old" if known else "no dates"))
    return metrics


def ad_rows(postings: list[dict], stats: dict) -> list[AdRow]:
    paid = {a["id"]: a for a in stats["pay"]["ads"]}
    rows = []
    for p in postings:
        ad = paid.get(p["id"])
        rows.append(AdRow(
            id=p["id"], company=p["company"] or "Employer not named", title=p["title"],
            posted=p["created"][:10], url=p["url"], pay=ad["pay"] if ad else None,
            pay_display=money(ad["pay"], stats["currency"]) if ad else "not stated",
            pay_period=ad["period"] if ad else None, outlier=bool(ad and ad["outlier"])))
    return rows


def skill_stats(stats: dict) -> tuple[list[SkillStat], str]:
    analysed = stats["skills"]["postings_analysed"]
    rows = [SkillStat(name=s["skill"], count=s["count"], denominator=analysed, share=s["share"],
                      kind=s["kind"], label=f"{s['count']} of {analysed} ads")
            for s in stats["skills"]["top"]]
    note = (f"Skills seen in fewer than {MIN_SKILL_ADS} ads are hidden. Read from {analysed} ads; the ad "
            f"text is a short preview, so these counts are low.")
    return rows, note


def competitor_rows(postings: list[dict], stats: dict, types: dict) -> tuple[list[CompetitorRow], str]:
    """The five employers with the most ads, then one line about everyone else."""
    names, counts, pay = {}, Counter(), defaultdict(list)
    paid = {a["id"]: a["pay"] for a in stats["pay"]["ads"]}
    for p in postings:
        if not p["company"]:
            continue
        key = employer_key(p["company"])
        names.setdefault(key, p["company"])
        counts[key] += 1
        if p["id"] in paid:
            pay[key].append(paid[p["id"]])
    ranked = sorted(counts, key=lambda k: (-counts[k], -len(pay[k]), names[k].lower()))
    labels = {"direct": "direct employer", "staffing_agency": "staffing agency"}
    rows = []
    for key in ranked[:5]:
        shown = "hidden"
        if pay[key]:
            low, high = min(pay[key]), max(pay[key])
            shown = money(low, stats["currency"])
            if high != low:
                shown += f" to {money(high, stats['currency'])}"
        rows.append(CompetitorRow(employer=names[key], ads=counts[key], pay_range=shown,
                                  employer_type=labels.get(types.get(key), "unknown")))
    rest = [counts[k] for k in ranked[5:]]
    if not rest:
        note = ""
    elif max(rest) == 1:
        note = f"{len(rest)} other employers with 1 ad each."
    else:
        note = f"{len(rest)} other employers with {max(rest)} ads or fewer each."
    return rows, note


def stand_out_tips(postings: list[dict], stats: dict, agency: dict, work_mode: str = "") -> list[str]:
    """Up to three gaps in the market that a hiring company could fill."""
    n, pay, tips = len(postings), stats["pay"], []
    if not n:
        return tips
    if pay["disclosure_share"] < 0.5:
        tips.append(f"Show the salary: only {pay['n_disclosed']} of {n} ads do.")
    on_site = work_mode == "on-site"
    said = mention_count(postings, WORK_MODE_WORDS["on-site" if on_site else "remote"][0])
    if said / n < 0.2:
        ask = ("State clearly that the role is on-site" if on_site
               else "If you offer remote or hybrid work, say so")
        tips.append(f"{ask}: only {said} of {n} ads mention it in their preview text.")
    if agency["known_share"] >= MIN_KNOWN_EMPLOYERS and agency["share"] >= 0.3:
        tips.append(f"Name your company and say you hire directly: {agency['agency_ads']} of "
                    f"{agency['named_ads']} ads come from staffing agencies.")
    return tips[:3]


# ---- warnings and run notes ------------------------------------------------
WORK_MODE_WORDS = {
    "remote": (r"\bremote\b|work from home|\bwfh\b|\bhybrid\b", "remote or hybrid"),
    "hybrid": (r"\bhybrid\b", "hybrid"),
    "on-site": (r"\bon-?site\b|work from office|\bin.office\b", "on-site work"),
}
SENIORITY_TITLES = {"junior": r"\b(junior|jr|entry|graduate|trainee|associate)\b",
                    "mid": r"\bmid\b", "senior": r"\b(senior|sr)\b", "lead": r"\blead\b"}


def mention_count(postings: list[dict], pattern: str) -> int:
    return sum(bool(re.search(pattern, f"{p['title']} {p['description']}".lower())) for p in postings)


def filter_warnings(request: dict, postings: list[dict]) -> list[str]:
    """Say what the user asked for that the job search could not filter on."""
    warnings, n = [], len(postings)
    mode, seniority = request.get("work_mode"), (request.get("seniority") or "").lower()
    if mode in WORK_MODE_WORDS:
        pattern, label = WORK_MODE_WORDS[mode]
        found = f" {mention_count(postings, pattern)} of {n} ads mention {label} in their preview text." if n else ""
        warnings.append(f"The search cannot filter by work mode ({mode}).{found}")
    if seniority in SENIORITY_TITLES:
        said = sum(bool(re.search(SENIORITY_TITLES[seniority], p["title"].lower())) for p in postings)
        found = f" {said} of {n} ad titles say {seniority}." if n else ""
        warnings.append(f"The search does not filter by seniority.{found}")
    if request.get("details"):
        warnings.append("The extra details you typed were not used to filter the search.")
    return warnings


FILLER_WORDS = {"a", "the", "is", "in", "as", "to", "assume", "assumed", "assuming", "location", "means"}


def data_notes(request: dict, postings: list[dict], widened: bool = False) -> list[str]:
    """"About this data": only the ways the ads do not match what was asked for."""
    notes, n = [], len(postings)
    seniority, mode = (request.get("seniority") or "").lower(), request.get("work_mode")
    if n and seniority in SENIORITY_TITLES:
        said = sum(bool(re.search(SENIORITY_TITLES[seniority], p["title"].lower())) for p in postings)
        if said / n < 0.5:
            notes.append(f"Only {said} of {n} ads are {seniority}-level by their title, so some figures "
                         f"include other levels.")
    if n and mode in ("remote", "hybrid"):
        pattern, label = WORK_MODE_WORDS[mode]
        notes.append(f"{mode.capitalize()} work can't be filtered in the source data; "
                     f"{mention_count(postings, pattern)} of {n} ads mention {label}.")
    if widened:
        notes.append("Some figures include ads from a wider area than the one requested.")
    return notes


def without_repeats(notes: list[str]) -> list[str]:
    """Drop notes that repeat an earlier one, even in slightly different words."""
    kept, seen = [], []
    for note in notes:
        words = set(normalise(note).split()) - FILLER_WORDS
        if any(len(words & other) / len(words | other) >= 0.6 for other in seen if words | other):
            continue
        kept.append(note)
        seen.append(words)
    return kept


def filter_note(note: str) -> bool:
    """True for a model "assumption" about seniority or work mode. The request line and the
    warnings already say what was typed, and nothing is assumed when it was left empty."""
    return bool(re.search(r"seniority|junior|senior|mid.level|entry.level|remote|hybrid|on-?site|work.?mode",
                          note.lower()))


def build_timeline(state: dict, counts: str, not_applied: list[str]) -> list[str]:
    """Request, questions, search plan, retries, filters not applied, counts, assumptions."""
    assumptions = without_repeats(state.get("assumptions", []))
    request_notes = [a for a in assumptions if a.startswith("Used your saved")]
    plan_notes = [a for a in assumptions if a.startswith(("After your answers", "The user edited"))]
    others = [a for a in assumptions if a not in request_notes + plan_notes]

    asked = " ".join(x for x in (state.get("seniority"), state.get("role"), "in", state.get("location"),
                                 f"({state['work_mode']})" if state.get("work_mode") else "") if x)
    lines = [f"Request: {asked}."] + request_notes
    lines += [f"Asked: {qa['question']} Answer: {qa['answer']}."
              for qa in state.get("clarifying_qa", [])]
    if plan := state.get("search_plan"):
        lines.append(f"Search plan: {', '.join(plan['title_variants'])} in "
                     f"{plan['where'] or 'the whole country'}, ads up to {plan['max_days_old']} days old.")
    return lines + plan_notes + state.get("retries", []) + not_applied + [counts] + others


# ---- writing the brief out ------------------------------------------------
# Both files follow the five parts the assignment asks for, in its order:
# Summary, Insights, Recommendations, Hiring outlook, Run notes.
def link(label: str, url: str) -> str:
    """A Markdown link that is safe inside a table cell."""
    label = label.replace("|", "/").replace("[", "(").replace("]", ")")
    return f"[{label}]({url})" if url else label


def cell(text) -> str:
    return str(text).replace("|", "/")


def short_summary(text: str, extra: str) -> str:
    """Two or three sentences, as the assignment asks."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    if len(sentences) < 2 and extra not in text:
        sentences.append(extra)
    return " ".join(sentences[:3])


OUTLOOK_MEANING = {
    "Favourable": "Few employers are competing for this profile, so standard pay and a clear ad should do.",
    "Competitive": "Many employers are chasing the same profile, so pay and the quality of the ad matter.",
    "Hard to fill": "Demand is high, so expect a longer time to hire or the need to pay a premium.",
}
OUTLOOK_LIMIT = "The rating uses demand only; the number of available candidates is not measured."


def export_brief(brief: dict) -> dict:
    """The saved and downloaded brief: a short summary with the assignment's five parts.
    The web page keeps the full detail."""
    rec, notes = brief["recommendations"], brief["run_notes"]
    band = rec["salary_band"]

    order = ("demand", "compensation", "skills")
    findings = sorted(brief["insights"], key=lambda i: order.index(i["dimension"]))
    signals = [f"{m['label']}: {m['display_value']} ({m['sample_note']})" for m in brief["key_metrics"]]
    if brief["agency_note"]:
        signals.append(brief["agency_note"].rstrip("."))
    # anything that changed what was searched belongs with the assumptions
    retries = [line for line in notes["timeline"] if line.startswith("Only ")]
    about = {"about_this_data": brief["warnings"]} if brief["warnings"] else {}
    return {
        "role": brief["role"], "location": brief["location"], "generated_on": brief["generated_on"],
        "summary": brief["summary"],
        "insights": [{"dimension": i["dimension"], "finding": i["statement"], "confidence": i["confidence"],
                      "postings_count": i["supporting_postings"],
                      "confidence_reason": i["confidence_reason"]} for i in findings],
        "recommendations": {
            "suggested_job_title": rec["job_title"],
            "salary_band": {k: band[k] for k in ("low", "high", "currency", "period", "based_on_postings",
                                                 "confidence")} if band else None,
            "salary_note": rec["salary_note"],
            "top_skills": rec["lead_skills"],
        },
        "hiring_outlook": {
            **brief["hiring_outlook"],
            "what_it_means": OUTLOOK_MEANING[brief["hiring_outlook"]["rating"]],
            "signals": signals, "limitation": OUTLOOK_LIMIT,
        },
        "run_notes": {
            "questions_and_answers": notes["questions_and_answers"],
            "postings_analysed": {
                "fetched": notes["postings_fetched"], "relevant": notes["postings_relevant"],
                "read_for_skills": notes["postings_analysed_for_skills"],
                "with_stated_pay": notes["postings_with_pay"],
            },
            "assumptions": retries + notes["assumptions"],
            **about,
        },
        "data_source": brief["data_source"],
    }


def to_markdown(brief: dict) -> str:
    out = export_brief(brief)
    rec, outlook, notes = out["recommendations"], out["hiring_outlook"], out["run_notes"]
    band, counts = rec["salary_band"], notes["postings_analysed"]
    lines = [f"# Talent market brief: {brief['title']}", f"*{brief['meta_line']}*",
             "", "## Summary", out["summary"],
             "", "## Insights"]
    for dimension, heading in (("demand", "Demand"), ("compensation", "Pay"), ("skills", "Skills")):
        if rows := [i for i in out["insights"] if i["dimension"] == dimension]:
            lines += ["", f"### {heading}", "| Finding | Confidence | Postings | Based on |", "|---|---|---|---|"]
            lines += [f"| {cell(i['finding'])} | {i['confidence']} | {i['postings_count']} | "
                      f"{cell(i['confidence_reason'])} |" for i in rows]

    salary = (f"{money(band['low'], band['currency'])} to {money(band['high'], band['currency'])} a year "
              f"({band['confidence']} confidence, {band['based_on_postings']} ads)"
              if band else rec["salary_note"])
    lines += ["", "## Recommendations",
              f"- **Suggested job title:** {rec['suggested_job_title']}",
              f"- **Salary band:** {salary}",
              f"- **Top skills to lead with:** {', '.join(rec['top_skills']) or 'not enough data'}",
              "", "## Hiring outlook", f"**{outlook['rating']}**: {outlook['reason']}",
              "", f"**What it means:** {outlook['what_it_means']}",
              "", "**Signals behind it**", ""]
    lines += [f"- {signal}" for signal in outlook["signals"]]
    lines += ["", f"*{outlook['limitation']}*",
              "", "## Run notes", "", "**Questions and answers**", ""]
    lines += [f"- {qa['question']} Answer: {qa['answer']}" for qa in notes["questions_and_answers"]] \
        or ["- None: the request was clear."]
    lines += ["", "**Postings analysed**", "",
              f"- {counts['fetched']} fetched, {counts['relevant']} relevant, "
              f"{counts['read_for_skills']} read for skills, {counts['with_stated_pay']} with stated pay.",
              "", "**Assumptions**", ""]
    lines += [f"- {a}" for a in notes["assumptions"]] or ["- None"]
    if about := notes.get("about_this_data"):
        lines += ["", "**About this data**", ""] + [f"- {note}" for note in about]
    lines += ["", f"*Data: {out['data_source']}*"]
    return "\n".join(lines) + "\n"


def save_run(folder: str | Path, state: dict) -> Path:
    """Write brief.json, brief.md, questions.json and the postings behind the numbers."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    brief = state["brief"]
    dump = lambda data: json.dumps(data, indent=2, ensure_ascii=False)
    (folder / "brief.json").write_text(dump(export_brief(brief)), encoding="utf-8")
    (folder / "brief.md").write_text(to_markdown(brief), encoding="utf-8")
    (folder / "questions.json").write_text(dump(state.get("clarifying_qa", [])), encoding="utf-8")

    relevant = set(state.get("relevant_ids", []))
    columns = ["id", "title", "company", "location", "created", "salary_min", "salary_max",
               "salary_is_predicted", "url"]
    with open(folder / "postings.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(p for p in state.get("postings", []) if p["id"] in relevant)
    return folder
