"""Subpacote de abstração de LLM e adaptadores."""

from tsze.llm.chat_model import (
    ProviderChatModelAdapter,
    create_chat_model,
    extract_thoughts,
    extract_token_usage,
    extract_visible_text,
)
from tsze.llm.gemini_provider import (
    DEFAULT_GEMINI_MODEL,
    RECOMMENDED_MODELS,
    GeminiConfig,
    GeminiProvider,
    redact_secrets,
    resolve_gemini_api_key,
)
from tsze.llm.mock_provider import MockLLMProvider
from tsze.llm.protocol import (
    FinishReason,
    LLMAuthError,
    LLMError,
    LLMMalformedResponseError,
    LLMProvider,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "FinishReason",
    "GeminiConfig",
    "GeminiProvider",
    "LLMAuthError",
    "LLMError",
    "LLMMalformedResponseError",
    "LLMProvider",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "Message",
    "MockLLMProvider",
    "ProviderChatModelAdapter",
    "RECOMMENDED_MODELS",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "create_chat_model",
    "extract_thoughts",
    "extract_token_usage",
    "extract_visible_text",
    "redact_secrets",
    "resolve_gemini_api_key",
]
