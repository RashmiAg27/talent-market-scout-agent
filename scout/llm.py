"""Thin wrapper around a LangChain chat model: structured output and tool binding."""
import os

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from scout.config import PROVIDERS


class LLMError(RuntimeError):
    pass


class ScoutLLM:
    def __init__(self, model):
        self.model = model

    def structured(self, schema, system: str, user: str):
        """Return an instance of `schema`. json_schema mode works across providers and,
        unlike forced tool calling, is widely accepted."""
        runnable = self.model.with_structured_output(schema, method="json_schema")
        try:
            result = runnable.invoke([SystemMessage(system), HumanMessage(user)])
        except Exception as exc:
            raise LLMError(f"{type(exc).__name__}: {str(exc)[:300]}") from exc
        if result is None:
            raise LLMError("model returned no structured output")
        return result

    def with_tools(self, tools):
        return self.model.bind_tools(tools)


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
    return ScoutLLM(make_chat_model())
