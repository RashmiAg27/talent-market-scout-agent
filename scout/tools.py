"""The jobs API exposed as a LangChain tool the model can call."""
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool

from scout.adzuna import AdzunaAuthError, AdzunaError


def make_search_tool(client):
    @tool(response_format="content_and_artifact")
    def search_jobs(
        title: str,
        pages: int = 2,
        where: Annotated[str, InjectedToolArg] = "",
        max_days_old: Annotated[int, InjectedToolArg] = 30,
        country: Annotated[str, InjectedToolArg] = "gb",
    ) -> tuple[str, dict]:
        """Search live job postings by job title.

        Args:
            title: job title to match, e.g. "data analyst".
            pages: result pages to read, 50 postings each (1-5).
        """
        log = {"title": title, "where": where, "max_days_old": max_days_old}
        try:
            result = client.search(country, title, where, max_days_old, max(1, min(pages, 5)))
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

    return search_jobs
