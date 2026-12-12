"""Merge skill spelling variants, check skills against the ad text, and count them."""
import re
from collections import Counter, defaultdict

# canonical name -> spellings that mean the same thing
ALIASES = {
    "PostgreSQL": ["postgresql", "postgres", "postgre sql"],
    "JavaScript": ["javascript", "js", "java script"],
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
    "Data Analysis": ["data analysis", "data analytics"],
}
_LOOKUP = {alias: name for name, aliases in ALIASES.items() for alias in aliases}


def _key(skill: str) -> str:
    text = re.sub(r"\s+", " ", skill.lower()).strip(" ,:;").rstrip(".")
    return re.sub(r"\s+skills?$", "", text)


def canonical(skill: str) -> str:
    key = _key(skill)
    if key in _LOOKUP:
        return _LOOKUP[key]
    name = skill.strip(" ,:;").rstrip(".")
    return name.upper() if len(key) <= 3 else re.sub(r"(?i)\s+skills?$", "", name)


def _merge_key(name: str) -> str:
    """'Power-BI', 'power bi' and 'PowerBI' collapse; 'C', 'C++' and 'C#' do not."""
    return re.sub(r"[\s\-_./]", "", name.lower())


def _mentions(term: str, text: str, whole: bool) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(term) + (r"(?![a-z0-9+#])" if whole else "")
    return re.search(pattern, text) is not None


def grounded(skill: str, text: str) -> bool:
    """True if the ad really mentions this skill: guards against the model inventing
    skills that are merely typical for the role."""
    text = text.lower()
    name = canonical(skill)
    spellings = {_key(skill), *ALIASES.get(name, [])}
    if any(s and _mentions(s, text, whole=True) for s in spellings):
        return True
    # allow word-form differences such as "analytical" / "analytics"
    words = _key(skill).split()
    return bool(words) and all(
        _mentions(w[:6], text, whole=False) if len(w) > 6 else _mentions(w, text, whole=True)
        for w in words)


def count_skills(skills_by_posting: dict[str, list[str]]) -> list[dict]:
    """Count each skill once per posting, most common first."""
    ids, spellings = defaultdict(set), defaultdict(Counter)
    for posting_id, skills in skills_by_posting.items():
        for skill in skills:
            name = canonical(skill)
            if not name:
                continue
            ids[_merge_key(name)].add(posting_id)
            spellings[_merge_key(name)][name] += 1
    total = len(skills_by_posting)
    rows = [{"skill": spellings[k].most_common(1)[0][0], "count": len(v),
             "share": len(v) / total, "posting_ids": sorted(v)} for k, v in ids.items()]
    return sorted(rows, key=lambda r: (-r["count"], r["skill"].lower()))
