"""Adzuna search client with throttling, retries and partial results."""
import os
import re
import time

import requests

BASE = "https://api.adzuna.com/v1/api/jobs"
PAGE_SIZE = 50
MAX_ATTEMPTS = 4
MIN_INTERVAL = 2.5   # seconds between calls; keeps us under ~25 requests a minute


class AdzunaError(RuntimeError):
    """Message is safe to show: it never contains the request URL or keys."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class AdzunaAuthError(AdzunaError):
    pass


def _clean(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def public_url(url: str) -> str:
    """Adzuna adds the caller's application id to every link as utm_source; drop it."""
    return re.sub(r"(?<=[?&])utm_source=[^&]*&?", "", url or "").rstrip("?&")


def to_posting(raw: dict) -> dict:
    return {
        "id": str(raw.get("id", "")),
        "title": _clean(raw.get("title")),
        "company": (raw.get("company") or {}).get("display_name") or "",
        "location": (raw.get("location") or {}).get("display_name") or "",
        "description": _clean(raw.get("description")),
        "created": raw.get("created") or "",
        "url": public_url(raw.get("redirect_url")),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
    }


class AdzunaClient:
    def __init__(self, app_id=None, app_key=None, session=None, sleep=time.sleep,
                 min_interval: float = MIN_INTERVAL):
        self.app_id = app_id or os.getenv("ADZUNA_APP_ID")
        self.app_key = app_key or os.getenv("ADZUNA_APP_KEY")
        if not (self.app_id and self.app_key):
            raise AdzunaAuthError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example).")
        self.session = session or requests.Session()
        self.sleep = sleep
        self.min_interval = min_interval
        self._last_call = 0.0

    def _get(self, country: str, page: int, params: dict) -> dict:
        query = {"app_id": self.app_id, "app_key": self.app_key, **params}
        problem, status = "no response", None
        for attempt in range(MAX_ATTEMPTS):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                self.sleep(wait)
            self._last_call = time.monotonic()
            delay = 2 ** (attempt + 1)
            try:
                response = self.session.get(f"{BASE}/{country}/search/{page}", params=query, timeout=20)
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
                self.sleep(delay)
        raise AdzunaError(f"{problem}; gave up after {MAX_ATTEMPTS} attempts", status)

    def search(self, country: str, title: str, where: str = "", max_days_old: int = 30,
               pages: int = 1) -> dict:
        """Returns {"postings", "count", "error"}. Pages already read are kept if a
        later page fails."""
        params = {"title_only": title, "results_per_page": PAGE_SIZE, "max_days_old": max_days_old,
                  "content-type": "application/json"}
        if where:
            params["where"] = where
        postings, total, error = [], 0, None
        for page in range(1, pages + 1):
            try:
                try:
                    data = self._get(country, page, params)
                except AdzunaError as exc:
                    if exc.status != 400 or "title_only" not in params:
                        raise
                    params["what"] = params.pop("title_only")  # endpoint refused title_only
                    data = self._get(country, page, params)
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
