"""Thin wrapper around a LangChain chat model: structured output, tool binding,
retries on bad output and an optional fallback model."""
import os
import time

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import PROVIDERS


RATE_LIMIT_SIGNS = ("429", "rate limit", "ratelimit", "resource_exhausted", "resourceexhausted", "quota")


class LLMError(RuntimeError):
    pass


class ScoutLLM:
    def __init__(self, model, fallback=None, attempts: int = 3, sleep=time.sleep):
        self.models = [m for m in (model, fallback) if m is not None]
        self.attempts = attempts
        self.sleep = sleep

    def structured(self, schema, system: str, user: str):
        """Return an instance of `schema`, or raise LLMError. json_schema mode uses the
        provider's own schema enforcement instead of relying on a tool call."""
        messages = [SystemMessage(system), HumanMessage(user)]
        problem, daily_limit = "no response", False
        for position, model in enumerate(self.models):
            has_fallback = position + 1 < len(self.models)
            runnable = model.with_structured_output(schema, method="json_schema")
            for attempt in range(self.attempts):
                try:
                    result = runnable.invoke(messages)
                    if result is not None:
                        return result
                    problem = "model returned no structured output"
                except Exception as exc:  # malformed output, rate limit, network...
                    problem = f"{type(exc).__name__}: {str(exc)[:200]}"
                    daily_limit = "perday" in str(exc).lower()
                rate_limited = any(sign in problem.lower() for sign in RATE_LIMIT_SIGNS)
                if daily_limit or (rate_limited and has_fallback):
                    break  # move on now: waiting a few seconds cannot restore the quota
                if attempt + 1 < self.attempts:
                    self.sleep((20 if rate_limited else 2) * (attempt + 1))
        raise LLMError(problem)

    def with_tools(self, tools):
        first, *rest = [m.bind_tools(tools) for m in self.models]
        return first.with_fallbacks(rest) if rest else first


def pick_provider() -> str:
    chosen = os.getenv("LLM_PROVIDER")
    if chosen:
        if chosen not in PROVIDERS:
            raise LLMError(f"Unknown LLM_PROVIDER {chosen!r}; use one of {', '.join(PROVIDERS)}")
        return chosen
    for provider, (_, key_var) in PROVIDERS.items():
        if os.getenv(key_var):
            return provider
    raise LLMError("No LLM API key found. Set GOOGLE_API_KEY (and ideally GROQ_API_KEY) in .env.")


def pick_fallback(primary: str) -> tuple[str, str] | None:
    """(provider, model) to use when the main model fails, or None."""
    model = os.getenv("LLM_FALLBACK_MODEL")
    for provider, (default, key_var) in PROVIDERS.items():
        if provider != primary and os.getenv(key_var):
            return provider, model or default
    return (primary, model) if model else None


def make_chat_model(provider: str, model_name: str):
    # No temperature: current models work best with their defaults. Few client-side
    # retries, so that a failing provider hands over to the fallback quickly.
    return init_chat_model(model_name, model_provider=provider, max_retries=2)


def default_llm() -> ScoutLLM:
    provider = pick_provider()
    model = make_chat_model(provider, os.getenv("LLM_MODEL") or PROVIDERS[provider][0])
    fallback = pick_fallback(provider)
    return ScoutLLM(model, make_chat_model(*fallback) if fallback else None)
