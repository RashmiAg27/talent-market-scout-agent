"""Command line entry point: python cli.py "Data Analyst" "Bangalore" """
import argparse
import json
import sys
import uuid

from langgraph.types import Command

from scout.adzuna import AdzunaClient, AdzunaError
from scout.graph import build_graph
from scout.llm import LLMError, default_llm


def ask(payload: dict) -> list[str]:
    print("\nI need a bit more detail:")
    return [input(f"  {question}\n  > ") for question in payload["questions"]]


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # currency symbols on Windows consoles
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("role")
    parser.add_argument("location")
    parser.add_argument("--seniority")
    parser.add_argument("--work-mode", choices=["remote", "hybrid", "on-site"])
    parser.add_argument("--currency", help="report pay in this currency, e.g. USD")
    parser.add_argument("--country", help="two-letter country code, if you want to force one")
    args = parser.parse_args()

    try:
        graph = build_graph(default_llm(), AdzunaClient())
    except (LLMError, AdzunaError) as exc:
        raise SystemExit(f"Setup problem: {exc}")

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke(vars(args), config)
    while "__interrupt__" in result:
        answers = ask(result["__interrupt__"][0].value)
        result = graph.invoke(Command(resume=answers), config)  # same thread: resumes where it paused

    print(json.dumps(result["brief"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
