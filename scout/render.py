"""Markdown rendering and saving a run to disk."""
import csv
import json
from pathlib import Path


def to_markdown(brief: dict) -> str:
    rec, outlook, notes = brief["recommendations"], brief["hiring_outlook"], brief["run_notes"]
    lines = [
        f"# Talent market brief: {brief['role']} in {brief['location']}",
        f"*Generated {brief['generated_on']}. Data: {brief['data_source']}*",
        "", "## Summary", brief["summary"],
        "", "## Hiring outlook", f"**{outlook['rating']}**: {outlook['reason']}",
        "", "## Recommendations",
        f"- **Job title:** {rec['job_title']}. {rec['title_rationale']}",
        f"- **Salary:** {rec['salary_note']}",
        f"- **Lead with these skills:** {', '.join(rec['lead_skills']) or 'not enough data'}",
        "", "## Insights",
        "| Finding | Confidence | Postings | Examples |", "|---|---|---|---|",
    ]
    for i in brief["insights"]:
        links = " ".join(f"[{n}]({url})" for n, url in enumerate(i["evidence"], 1))
        finding = i["finding"].replace("|", "/")
        lines.append(f"| {finding} | {i['confidence']} | {i['postings_count']} | {links} |")

    lines += ["", "## Run notes",
              f"- Postings fetched (after removing duplicates): {notes['postings_fetched']}",
              f"- Relevant postings: {notes['postings_relevant']}",
              f"- Postings analysed for skills: {notes['postings_analysed_for_skills']}",
              f"- Broadening retries: {notes['broadening_retries']}",
              "", "**Questions asked**"]
    lines += [f"- {qa['question']} -> {qa['answer']}" for qa in notes["questions_and_answers"]] or ["- None"]
    lines += ["", "**Searches run**"]
    for s in notes["searches"]:
        outcome = s["error"] if "error" in s and "count" not in s else \
            f"{s.get('returned', 0)} returned of {s.get('count', 0)} matches"
        lines.append(f"- '{s['title']}' in '{s['where'] or 'whole country'}', "
                     f"last {s['max_days_old']} days: {outcome}")
    lines += ["", "**Assumptions**"] + ([f"- {a}" for a in notes["assumptions"]] or ["- None"])
    lines += ["", "**Warnings**"] + ([f"- {w}" for w in notes["warnings"]] or ["- None"])
    return "\n".join(lines) + "\n"


def save_run(folder: str | Path, state: dict) -> Path:
    """brief.json, brief.md, questions.json and the postings behind the numbers."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    brief = state["brief"]
    dump = lambda data: json.dumps(data, indent=2, ensure_ascii=False)
    (folder / "brief.json").write_text(dump(brief), encoding="utf-8")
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
