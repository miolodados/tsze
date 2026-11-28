"""Contrato normalizado e agnóstico de provedor de LLM (Phase 3 — #4).

Diagrama de isolamento:

    TSZeAgent  --->  LLMProvider (Protocol)  <---  GeminiProvider
                           ^                 <---  MockLLMProvider
                           |                 <---  [Qualquer futuro provider]
               Mensagens, ToolCalls, TokenUsage e LLMErrors normalizados
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable


class FinishReason(StrEnum):
    """Motivo normalizado de encerramento da geração do modelo."""

    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    MAX_TOKENS = "max_tokens"
    SAFETY = "safety"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Declaração independente de provedor de uma ferramenta disponível ao agente."""

    name: str
    description: str
    parameters_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Chamada de ferramenta normalizada solicitada pelo modelo."""

    call_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    thought_signature: str | None = None


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Telemetria normalizada de consumo de tokens."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, slots=True)
class Message:
    """Mensagem normalizada no histórico da conversa."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Resposta normalizada retornada por qualquer implementação de `LLMProvider`."""

    text: str
    tool_calls: tuple[ToolCall, ...]
    finish_reason: FinishReason
    usage: TokenUsage
    model: str
    latency_ms: float
    provider_name: str


class LLMError(RuntimeError):
    """Erro base normalizado para integrações de LLM (nunca expõe segredos)."""

    def __init__(self, code: str, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.transient = transient


class LLMAuthError(LLMError):
    """Falha de autenticação ou chave de API ausente/inválida."""

    def __init__(self, message: str) -> None:
        super().__init__("AUTH_ERROR", message, transient=False)


class LLMRateLimitError(LLMError):
    """Cota ou limite de requisições atingido (HTTP 429)."""

    def __init__(self, message: str) -> None:
        super().__init__("RATE_LIMIT", message, transient=True)


class LLMTimeoutError(LLMError):
    """Tempo limite excedido na chamada ao serviço externo."""

    def __init__(self, message: str) -> None:
        super().__init__("TIMEOUT", message, transient=True)


class LLMUnavailableError(LLMError):
    """Serviço externo temporariamente indisponível ou erro de rede (HTTP 5xx)."""

    def __init__(self, message: str) -> None:
        super().__init__("UNAVAILABLE", message, transient=True)


class LLMMalformedResponseError(LLMError):
    """Resposta do provedor não segue o esquema esperado."""

    def __init__(self, message: str) -> None:
        super().__init__("MALFORMED_RESPONSE", message, transient=False)


@runtime_checkable
class LLMProvider(Protocol):
    """Protocolo mínimo que todo adaptador de provedor LLM deve implementar."""

    @property
    def model_name(self) -> str:
        """Identificador do modelo configurado."""
        ...

    @property
    def provider_name(self) -> str:
        """Nome legível do provedor (ex.: 'gemini', 'mock')."""
        ...

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        """Gera a próxima resposta ou chamadas de ferramenta a partir do histórico."""
        ...
