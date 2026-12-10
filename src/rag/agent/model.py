"""The agent's tool-calling model chain: Groq → OpenRouter → local Qwen, all through LangChain's ChatOpenAI (each
provider speaks the OpenAI chat API, Ollama included via /v1).

This is separate from the existing LlmClient chain, which stays for the LLM calls inside tools (extraction,
judging): LlmClient only returns text and cannot call tools."""
from collections.abc import Mapping
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from rag.agent.ledger_callback import LedgerCallbackHandler
from rag.constants import (
    AGENT_LLM_MAX_RETRIES, CLOUD_LLM_TIMEOUT_SECONDS, DEFAULT_AGENT_LLM_CHAIN, GROQ_BASE_URL, GROQ_MODEL,
    LOCAL_LLM_TIMEOUT_SECONDS, OLLAMA_BASE_URL, OLLAMA_MODEL, OPENROUTER_BASE_URL, OPENROUTER_MODEL,
)
from rag.repository.ledger_repository import LedgerRepository

TOOL_CAPABLE_PROVIDERS = ("groq", "openrouter", "ollama")  # gemini has no OpenAI-compatible client here


class AgentModelConfigurationError(Exception):
    """No tool-capable model is configured, or a provider's key is missing."""


def chat_model(provider: str, environ: Mapping[str, str], position: int = 0,
               callbacks: list | None = None) -> ChatOpenAI:
    def setting(name: str, default: str) -> str:
        return (environ.get(name) or default).strip()

    if provider == "groq":
        base_url, key, model = GROQ_BASE_URL, setting("GROQ_API_KEY", ""), setting("GROQ_MODEL", GROQ_MODEL)
    elif provider == "openrouter":
        base_url, key = OPENROUTER_BASE_URL, setting("OPENROUTER_API_KEY", "")
        model = setting("OPENROUTER_MODEL", OPENROUTER_MODEL)
    elif provider == "ollama":
        base_url, key, model = f"{OLLAMA_BASE_URL}/v1", "ollama", setting("OLLAMA_MODEL", OLLAMA_MODEL)
    else:
        raise AgentModelConfigurationError(
            f"{provider!r} cannot be used by the agent: tool calling needs one of {TOOL_CAPABLE_PROVIDERS}.")
    if not key:
        raise AgentModelConfigurationError(f"Missing API key for the agent's {provider} model. Add it to .env.")
    timeout = LOCAL_LLM_TIMEOUT_SECONDS if provider == "ollama" else CLOUD_LLM_TIMEOUT_SECONDS
    # max_retries: the OpenAI client waits (honouring retry-after) and retries 429s. Slow, but keeps the stronger
    # model instead of falling back at the first rate limit.
    role = "primary" if position == 0 else f"fallback_{position}"  # as LoggingLlmClient names the chain positions
    return ChatOpenAI(model=model, base_url=base_url, api_key=key, temperature=0, timeout=timeout,
                      max_retries=AGENT_LLM_MAX_RETRIES, callbacks=callbacks or None,
                      metadata={"provider": provider, "role": role, "model": model})


def agent_chain_providers(environ: Mapping[str, str]) -> list[str]:
    raw = environ.get("AGENT_LLM_CHAIN") or DEFAULT_AGENT_LLM_CHAIN
    providers = [provider.strip().lower() for provider in raw.split(",") if provider.strip()]
    if not providers:
        raise AgentModelConfigurationError("AGENT_LLM_CHAIN names no model.")
    return providers


def build_agent_models(tools: list, environ: Mapping[str, str],
                       ledger_repository: LedgerRepository | None = None) -> tuple[Runnable, Runnable]:
    """(with tools, without tools). Each falls back through the chain in order when a model fails. The one without
    tools is used once the per-turn tool limit is reached, so the model can only reply. With a ledger repository,
    every model call is recorded in llm_calls (purpose "agent")."""
    callbacks = [LedgerCallbackHandler(ledger_repository)] if ledger_repository is not None else None
    models = [chat_model(provider, environ, position, callbacks)
              for position, provider in enumerate(agent_chain_providers(environ))]

    def chain(runnables: list[Runnable]) -> Runnable:
        return runnables[0].with_fallbacks(runnables[1:]) if len(runnables) > 1 else runnables[0]

    return chain([model.bind_tools(tools) for model in models]), chain(models)
