"""All tunable settings in one place."""
import os

from dotenv import load_dotenv

load_dotenv()

# Countries the Adzuna API covers, with the currency its salaries are quoted in.
COUNTRIES = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}

MAX_CLARIFY_ROUNDS = 2     # after this we pick defaults and record the assumption
DEFAULT_TARGET = 250       # postings to aim for
MAX_TARGET = 300
DEFAULT_DAYS_OLD = 30
MAX_TOOL_ROUNDS = 3        # model <-> tool turns per fetch
MAX_TOOL_CALLS = 8         # API searches per fetch (protects the free quota)

# provider -> (default model, API key variable)
PROVIDERS = {
    "google_genai": ("gemini-flash-latest", "GOOGLE_API_KEY"),
    "groq": ("openai/gpt-oss-120b", "GROQ_API_KEY"),
    "openai": ("gpt-4.1-mini", "OPENAI_API_KEY"),
}


def llm_concurrency() -> int:
    return max(1, int(os.getenv("LLM_CONCURRENCY") or 4))
