"""Exchange rates from the free Frankfurter API (European Central Bank reference rates)."""
import requests


def get_rate(source: str, target: str) -> tuple[float, str] | None:
    """(rate, rate date), or None if unavailable. No hard-coded fallback rates:
    reporting in the local currency is better than reporting a stale conversion."""
    try:
        response = requests.get("https://api.frankfurter.dev/v1/latest",
                                params={"base": source, "symbols": target}, timeout=10)
        response.raise_for_status()
        data = response.json()
        return float(data["rates"][target]), data["date"]
    except (requests.RequestException, KeyError, ValueError):
        return None
