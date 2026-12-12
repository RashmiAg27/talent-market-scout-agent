"""Minimal Adzuna search client."""
import os
import re

import requests

BASE = "https://api.adzuna.com/v1/api/jobs"
PAGE_SIZE = 50


class AdzunaError(RuntimeError):
    """Message is safe to show: it never contains the request URL or keys."""


class AdzunaAuthError(AdzunaError):
    pass


def _clean(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def to_posting(raw: dict) -> dict:
    return {
        "id": str(raw.get("id", "")),
        "title": _clean(raw.get("title")),
        "company": (raw.get("company") or {}).get("display_name") or "",
        "location": (raw.get("location") or {}).get("display_name") or "",
        "description": _clean(raw.get("description")),
        "created": raw.get("created") or "",
        "url": raw.get("redirect_url") or "",
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
    }


class AdzunaClient:
    def __init__(self, app_id: str | None = None, app_key: str | None = None, session=None):
        self.app_id = app_id or os.getenv("ADZUNA_APP_ID")
        self.app_key = app_key or os.getenv("ADZUNA_APP_KEY")
        if not (self.app_id and self.app_key):
            raise AdzunaAuthError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example).")
        self.session = session or requests.Session()

    def _get(self, country: str, page: int, params: dict) -> dict:
        query = {"app_id": self.app_id, "app_key": self.app_key, **params}
        try:
            response = self.session.get(f"{BASE}/{country}/search/{page}", params=query, timeout=20)
        except requests.RequestException as exc:
            raise AdzunaError(f"network error ({type(exc).__name__})") from None
        if response.status_code in (401, 403):
            raise AdzunaAuthError("Adzuna rejected the API credentials.")
        if response.status_code != 200:
            raise AdzunaError(f"Adzuna returned HTTP {response.status_code}")
        return response.json()

    def search(self, country: str, title: str, where: str = "", max_days_old: int = 30,
               pages: int = 1) -> dict:
        params = {"title_only": title, "results_per_page": PAGE_SIZE, "max_days_old": max_days_old,
                  "content-type": "application/json"}
        if where:
            params["where"] = where
        postings, total = [], 0
        for page in range(1, pages + 1):
            data = self._get(country, page, params)
            results = data.get("results") or []
            total = data.get("count") or total
            postings += [to_posting(r) for r in results]
            if len(results) < PAGE_SIZE:
                break
        return {"postings": postings, "count": total}
