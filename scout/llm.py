"""Thin wrapper around a LangChain chat model: structured output, tool binding,
retries on bad output and an optional fallback model."""
import os
import time

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import PROVIDERS


class LLMError(RuntimeError):
    pass


class ScoutLLM:
    def __init__(self, model, fallback=None, attempts: int = 3, sleep=time.sleep):
        self.models = [m for m in (model, fallback) if m is not None]
        self.attempts = attempts
        self.sleep = sleep

    def structured(self, schema, system: str, user: str):
        """Return an instance of `schema`, or raise LLMError. json_schema mode works
        across providers and, unlike forced tool calling, is widely accepted."""
        messages = [SystemMessage(system), HumanMessage(user)]
        problem = "no response"
        for model in self.models:
            runnable = model.with_structured_output(schema, method="json_schema")
            for attempt in range(self.attempts):
                try:
                    result = runnable.invoke(messages)
                    if result is not None:
                        return result
                    problem = "model returned no structured output"
                except Exception as exc:  # malformed output, rate limit, network...
                    problem = f"{type(exc).__name__}: {str(exc)[:200]}"
                if attempt + 1 < self.attempts:
                    rate_limited = "429" in problem or "rate" in problem.lower()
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
    raise LLMError("No LLM API key found. Copy .env.example to .env and fill in one key.")


def make_chat_model(model_name: str | None = None):
    provider = pick_provider()
    name = model_name or os.getenv("LLM_MODEL") or PROVIDERS[provider][0]
    # No temperature: several current models reject it.
    kwargs = {}
    return init_chat_model(name, model_provider=provider, **kwargs)


def default_llm() -> ScoutLLM:
    fallback = os.getenv("LLM_FALLBACK_MODEL")
    return ScoutLLM(make_chat_model(), make_chat_model(fallback) if fallback else None)
