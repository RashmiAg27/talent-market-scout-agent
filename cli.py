"""Command line entry point: python cli.py "Data Analyst" "Bangalore" """
import argparse
import sys
import uuid

from langgraph.types import Command

from scout.adzuna import AdzunaClient, AdzunaError
from scout.config import llm_concurrency
from scout.graph import build_graph
from scout.llm import LLMError, default_llm
from scout.memory import open_store
from scout.render import save_run, to_markdown


def ask(payload: dict):
    """Turn one interrupt into the value the graph is resumed with."""
    if payload["type"] == "plan":
        print("\nSearch plan:")
        for key, value in payload["plan"].items():
            print(f"  {key}: {value}")
        return input("Press Enter to approve, or edit like  where=Pune; days=60; titles=a, b\n> ")
    print("\nI need a bit more detail:")
    return [input(f"  {question}\n  > ") for question in payload["questions"]]


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # non-ASCII text on Windows consoles
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("role")
    parser.add_argument("location")
    parser.add_argument("--seniority")
    parser.add_argument("--work-mode", choices=["remote", "hybrid", "on-site"])
    parser.add_argument("--currency", help="report pay in this currency, e.g. USD; 'local' forgets it")
    parser.add_argument("--country", help="two-letter country code, if you want to force one")
    parser.add_argument("--details", help="anything else about the role")
    parser.add_argument("--user", dest="user_id", default="default", help="whose preferences to use")
    parser.add_argument("--approve-plan", action="store_true", help="review the search plan first")
    parser.add_argument("--save", metavar="FOLDER", help="write JSON, Markdown and evidence here")
    args = parser.parse_args()
    request = {k: v for k, v in vars(args).items() if k != "save"}

    try:
        graph = build_graph(default_llm(), AdzunaClient(), store=open_store())
    except (LLMError, AdzunaError) as exc:
        raise SystemExit(f"Setup problem: {exc}")

    config = {"configurable": {"thread_id": str(uuid.uuid4())},
              "max_concurrency": llm_concurrency()}
    print("Working...")
    result = graph.invoke(request, config)
    while "__interrupt__" in result:
        answer = ask(result["__interrupt__"][0].value)
        result = graph.invoke(Command(resume=answer), config)  # same thread: resumes where it paused

    print("\n" + to_markdown(result["brief"]))
    if args.save:
        print(f"Saved to {save_run(args.save, result)}")


if __name__ == "__main__":
    main()
