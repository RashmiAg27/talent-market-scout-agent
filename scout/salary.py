"""Turn messy salary fields into comparable yearly figures.

Adzuna gives numbers without a period. A value inside the plausible yearly range is
taken as yearly. Otherwise we use a period stated in the ad text, then the size of the
number. Values we cannot place are excluded rather than guessed.
"""
import re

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
HINTS = {
    "hour": r"per hour|an hour|/\s?hour|/\s?hr\b|hourly|\bp/h\b",
    "day": r"per day|a day\b|/\s?day|day rate",
    "week": r"per week|a week\b|/\s?week",
    "month": r"per month|a month\b|/\s?month|\bpcm\b",
}


def stated_period(text: str) -> str | None:
    found = [period for period, pattern in HINTS.items() if re.search(pattern, text.lower())]
    return found[0] if len(found) == 1 else None


def annualise(value: float, currency: str, hint: str | None) -> float | None:
    hourly, monthly, yearly = RANGES[currency]
    if value > yearly[1]:
        return None
    if value >= yearly[0]:
        return value
    if hint:
        period = hint
    elif hourly[0] <= value <= hourly[1]:
        period = "hour"
    elif monthly[0] <= value <= monthly[1]:
        period = "month"
    else:
        return None
    result = value * PER_YEAR[period]
    return result if yearly[0] <= result <= yearly[1] else None


def yearly_salary(posting: dict, currency: str) -> tuple[float | None, str]:
    """(yearly midpoint, status). Status: ok | none | predicted | unusable."""
    raw = [v for v in (posting.get("salary_min"), posting.get("salary_max")) if v and v > 0]
    if not raw:
        return None, "none"
    if posting.get("salary_is_predicted"):
        return None, "predicted"  # Adzuna's own estimate, not what the employer offers
    hint = stated_period(f"{posting.get('title', '')} {posting.get('description', '')}")
    values = [annualise(v, currency, hint) for v in raw]
    values = [v for v in values if v is not None]
    if not values:
        return None, "unusable"
    return sum(values) / len(values), "ok"
