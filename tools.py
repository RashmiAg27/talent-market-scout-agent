"""The outside world: the Adzuna jobs API, exposed to the model as a tool, and exchange rates."""
import os
import re
import threading
import time
from typing import Annotated

import requests
from langchain_core.tools import InjectedToolArg, tool

MIN_PAGES = 3              # per search; paging stops early when results run out


# =============================================================================
# ADZUNA API
# =============================================================================
ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs"
PAGE_SIZE = 50
MAX_ATTEMPTS = 4
MIN_INTERVAL = 2.5   # seconds between calls; keeps us under about 25 requests a minute
_throttle_lock = threading.Lock()   # ToolNode can run several searches in parallel
_last_call = 0.0


class AdzunaError(RuntimeError):
    """The message is safe to show: it never contains the request URL or the keys."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class AdzunaAuthError(AdzunaError):
    pass


def clean_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def public_url(url: str) -> str:
    """Adzuna adds our application id to every link as utm_source, so remove it."""
    return re.sub(r"(?<=[?&])utm_source=[^&]*&?", "", url or "").rstrip("?&")


def to_posting(raw: dict) -> dict:
    return {
        "id": str(raw.get("id", "")),
        "title": clean_html(raw.get("title")),
        "company": (raw.get("company") or {}).get("display_name") or "",
        "location": (raw.get("location") or {}).get("display_name") or "",
        "description": clean_html(raw.get("description")),
        "created": raw.get("created") or "",
        "url": public_url(raw.get("redirect_url")),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
    }


def adzuna_get(country: str, page: int, params: dict) -> dict:
    """One API request, retried on rate limits, server errors and timeouts."""
    global _last_call
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not (app_id and app_key):
        raise AdzunaAuthError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example).")
    query = {"app_id": app_id, "app_key": app_key, **params}
    problem, status = "no response", None

    for attempt in range(MAX_ATTEMPTS):
        with _throttle_lock:
            wait = MIN_INTERVAL - (time.monotonic() - _last_call)
            if wait > 0:
                time.sleep(wait)
            _last_call = time.monotonic()
        delay = 2 ** (attempt + 1)
        try:
            response = requests.get(f"{ADZUNA_URL}/{country}/search/{page}", params=query, timeout=20)
            status = response.status_code
            if status == 200:
                return response.json()
            if status in (401, 403):
                raise AdzunaAuthError("Adzuna rejected the API credentials.", status)
            problem = f"Adzuna returned HTTP {status}"
            if status == 429:
                header = response.headers.get("Retry-After", "")
                delay = min(int(header), 60) if header.isdigit() else 15 * (attempt + 1)
            elif status < 500:
                raise AdzunaError(problem, status)  # retrying will not help
        except requests.RequestException as exc:
            problem, status = f"network error ({type(exc).__name__})", None
        except ValueError:
            problem = "Adzuna returned a response that was not JSON"
        if attempt + 1 < MAX_ATTEMPTS:
            time.sleep(delay)
    raise AdzunaError(f"{problem}; gave up after {MAX_ATTEMPTS} attempts", status)


def adzuna_search(country: str, title: str, where: str, max_days_old: int, pages: int) -> dict:
    """Returns {"postings", "count", "error"}. Pages already read are kept if a later one fails."""
    params = {"title_only": title, "results_per_page": PAGE_SIZE, "max_days_old": max_days_old,
              "content-type": "application/json"}
    if where:
        params["where"] = where

    postings, total, error = [], 0, None
    for page in range(1, pages + 1):
        try:
            try:
                data = adzuna_get(country, page, params)
            except AdzunaError as exc:
                if exc.status != 400 or "title_only" not in params:
                    raise
                params["what"] = params.pop("title_only")  # the endpoint refused title_only
                data = adzuna_get(country, page, params)
        except AdzunaAuthError:
            raise
        except AdzunaError as exc:
            if not postings:
                raise
            error = f"stopped at page {page}: {exc}"
            break
        results = data.get("results") or []
        total = data.get("count") or total
        postings += [to_posting(r) for r in results]
        if len(results) < PAGE_SIZE:
            break
    return {"postings": postings, "count": total, "error": error}


def run_search(plan: dict, country: str, title: str, pages: int) -> tuple[str, dict]:
    """One job search. The area, dates and country always come from the plan, so the model
    cannot silently search somewhere the user did not ask for.
    Returns (short text for the model, data for the graph)."""
    titles = max(len(plan["title_variants"]), 1)
    needed = -(-plan["target_postings"] // (PAGE_SIZE * titles))  # round up
    pages = min(max(pages, needed, MIN_PAGES), 5)  # the model tends to ask for too few

    log = {"title": title, "where": plan["where"], "max_days_old": plan["max_days_old"]}
    try:
        result = adzuna_search(country, title, plan["where"], plan["max_days_old"], pages)
    except AdzunaError as exc:
        log |= {"error": str(exc), "fatal": isinstance(exc, AdzunaAuthError)}
        return f"Search failed: {exc}", {"postings": [], "log": log}

    postings = result["postings"]
    log |= {"count": result["count"], "returned": len(postings)}
    if result.get("error"):
        log["error"] = result["error"]
    samples = "; ".join(sorted({p["title"] for p in postings[:15]})[:6])
    content = (f"{len(postings)} postings returned (the board reports {result['count']} matches). "
               f"Sample titles: {samples or 'none'}")
    return content, {"postings": postings, "log": log}


# =============================================================================
# EXCHANGE RATES
# =============================================================================
def get_rate(source: str, target: str) -> tuple[float, str] | None:
    """Exchange rate from Frankfurter (European Central Bank): (rate, date) or None."""
    try:
        response = requests.get("https://api.frankfurter.dev/v1/latest",
                                params={"base": source, "symbols": target}, timeout=10)
        response.raise_for_status()
        data = response.json()
        return float(data["rates"][target]), data["date"]
    except (requests.RequestException, KeyError, ValueError):
        return None  # reporting local currency is better than a stale conversion


# =============================================================================
# THE TOOL THE MODEL CAN CALL
# =============================================================================
@tool(response_format="content_and_artifact")
def search_jobs(
    title: str,
    pages: int = 2,
    plan: Annotated[dict, InjectedToolArg] = None,
    country: Annotated[str, InjectedToolArg] = "",
) -> tuple[str, dict]:
    """Search live job postings by job title.

    Args:
        title: job title to match, e.g. "data analyst".
        pages: result pages to read, 50 postings each (1-5).
    """
    # The model sees only `title` and `pages`; the graph fills in the other two.
    return run_search(plan, country, title, pages)
