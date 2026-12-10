"""One place that decides what kind of failure an LLM error is, whether it came from our LlmClient chain (inside the
tools) or from the agent's LangChain models (openai exceptions). The API maps the kind to an HTTP status and the
ledger callback stores it as error_type, using the same words as LoggingLlmClient: timeout / unavailable /
configuration."""
import openai
from rag.llm.base import LlmConfigurationError, LlmTimeoutError, LlmUnavailableError

TIMEOUT, UNAVAILABLE, CONFIGURATION = "timeout", "unavailable", "configuration"

# 4xx answers that retrying or asking another provider cannot fix: a bad key, bad request or unknown model
CONFIGURATION_ERRORS = (openai.AuthenticationError, openai.PermissionDeniedError, openai.BadRequestError,
                        openai.NotFoundError, openai.UnprocessableEntityError)


def llm_error_kind(error: BaseException) -> str | None:
    """timeout / unavailable / configuration, or None when the error is not an LLM failure at all."""
    if isinstance(error, (LlmTimeoutError, openai.APITimeoutError)):  # before APIConnectionError: it is a subclass
        return TIMEOUT
    if isinstance(error, (LlmConfigurationError, *CONFIGURATION_ERRORS)):
        return CONFIGURATION
    if isinstance(error, (LlmUnavailableError, openai.APIError)):  # rate limits, 5xx, connection errors
        return UNAVAILABLE
    return None
