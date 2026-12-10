"""Writes the agent's own model calls to the llm_calls ledger, like LoggingLlmClient does for the calls inside tools.

LangChain calls the handler around every chat model call, including each model of a with_fallbacks chain, so a
fallback shows as one row per model tried. Provider and role come from the metadata build_agent_models attaches to
each model."""
import logging
import time
from uuid import UUID
from langchain_core.callbacks import BaseCallbackHandler
from rag.agent.errors import llm_error_kind
from rag.repository.ledger_repository import LedgerRepository

logger = logging.getLogger(__name__)
PURPOSE = "agent"


class LedgerCallbackHandler(BaseCallbackHandler):
    def __init__(self, ledger_repository: LedgerRepository):
        self.ledger_repository = ledger_repository
        self.started: dict[UUID, tuple[float, dict]] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, metadata=None, **kwargs) -> None:
        self.started[run_id] = (time.perf_counter(), metadata or {})

    def on_llm_end(self, response, *, run_id: UUID, **kwargs) -> None:
        message = response.generations[0][0].message
        usage = getattr(message, "usage_metadata", None) or {}
        model = (getattr(message, "response_metadata", None) or {}).get("model_name")
        self.record(run_id, success=True, error_type=None, model=model,
                    input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"))

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs) -> None:
        self.record(run_id, success=False, error_type=llm_error_kind(error) or "unavailable", model=None,
                    input_tokens=None, output_tokens=None)

    def record(self, run_id: UUID, success: bool, error_type: str | None, model: str | None,
               input_tokens: int | None, output_tokens: int | None) -> None:
        started_at, metadata = self.started.pop(run_id, (time.perf_counter(), {}))
        try:
            self.ledger_repository.insert_llm_call(
                rag_request_id=None, purpose=PURPOSE, provider=metadata.get("provider", "unknown"),
                model=model or metadata.get("model", "unknown"), role=metadata.get("role", "primary"),
                latency_ms=int((time.perf_counter() - started_at) * 1000), input_tokens=input_tokens,
                output_tokens=output_tokens, success=success, error_type=error_type,
            )
        except Exception as error:  # a broken ledger must never break an answer
            logger.warning("Could not record the agent's LLM call: %s", error)
