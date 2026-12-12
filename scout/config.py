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
UNKNOWN_ROLE = "unspecified role"

# search
DEFAULT_TARGET = 250       # postings to aim for
MAX_TARGET = 300
DEFAULT_DAYS_OLD = 30
MAX_DAYS_OLD = 90
MAX_TOOL_CALLS = 8         # API searches per fetch (protects the free quota)
# some models make only one tool call per turn, so allow as many turns as calls
MAX_TOOL_ROUNDS = MAX_TOOL_CALLS
MIN_RELEVANT = 30          # fewer relevant postings than this triggers broadening
MAX_RETRIES = 2            # broaden at most twice

# analysis
# postings per skill-extraction call; lower it if a free tier rejects large requests
BATCH_SIZE = int(os.getenv("LLM_BATCH_SIZE") or 40)
TITLE_BATCH = 150          # titles per relevance-screening call

# Confidence: at n=30 a proportion is within about +/-18 points (95%), and medians and
# quartiles stop jumping around; below n=10 a couple of ads can change the answer.
HIGH_N = 30
MEDIUM_N = 10
MIN_PAY_SHARE = 0.20       # pay insights drop a level if fewer ads than this state pay
MAX_PAY_SPREAD = 0.60      # ... or if (p75 - p25) / median is wider than this
MIN_SKILL_SHARE = 0.15     # skills in fewer ads than this drop a level
MIN_PAY_FOR_BAND = 5       # no salary band from fewer salaries than this

# Hiring outlook (demand-side signals only; see the write-up for the limits of this)
HARD_OPEN_ADS = 2000       # this much estimated demand alone means hard to fill
AGEING_OPEN_ADS = 100      # ... or at least this many ads, mostly older than 14 days
AGEING_SHARE = 0.60
COMPETITIVE_OPEN_ADS = 150
COMPETITIVE_EMPLOYERS = 30

# provider -> (default model, API key variable). Order matters: the first provider with
# a key is the main model and the next one with a key is the fallback.
PROVIDERS = {
    "google_genai": ("gemini-3.8-flash", "GOOGLE_API_KEY"),
    "groq": ("openai/gpt-oss-120b", "GROQ_API_KEY"),
}


def llm_concurrency() -> int:
    return max(1, int(os.getenv("LLM_CONCURRENCY") or 4))
