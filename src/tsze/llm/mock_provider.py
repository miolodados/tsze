"""Provider determinístico simulado para testes offline e demonstrações em CPU."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from tsze.llm.protocol import (
    FinishReason,
    LLMResponse,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

ScriptedResponder = Callable[[list[Message], list[ToolDefinition] | None], LLMResponse]


class MockLLMProvider:
    """Implementa `LLMProvider` sem rede ou API externa para testes determinísticos."""

    def __init__(
        self,
        responses: Iterable[LLMResponse] | None = None,
        *,
        responder: ScriptedResponder | None = None,
        model: str = "mock-flash-1.0",
    ) -> None:
        self._responses = list(responses or [])
        self._responder = responder
        self._model = model
        self.recorded_calls: list[dict[str, object]] = []

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "mock"

    @classmethod
    def text_response(cls, text: str, *, model: str = "mock-flash-1.0") -> LLMResponse:
        """Atalho conveniente para criar uma `LLMResponse` puramente textual."""
        return LLMResponse(
            text=text,
            tool_calls=(),
            finish_reason=FinishReason.STOP,
            usage=TokenUsage(
                input_tokens=40, output_tokens=max(1, len(text) // 4), total_tokens=60
            ),
            model=model,
            latency_ms=1.0,
            provider_name="mock",
        )

    @classmethod
    def tool_call_response(cls, *calls: ToolCall, model: str = "mock-flash-1.0") -> LLMResponse:
        """Atalho conveniente para criar uma `LLMResponse` solicitando ferramentas."""
        return LLMResponse(
            text="",
            tool_calls=tuple(calls),
            finish_reason=FinishReason.TOOL_CALLS,
            usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70),
            model=model,
            latency_ms=1.0,
            provider_name="mock",
        )

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        self.recorded_calls.append(
            {
                "message_count": len(messages),
                "tool_names": [t.name for t in (tools or [])],
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
        )
        if self._responder is not None:
            return self._responder(messages, tools)
        if not self._responses:
            return self.text_response(
                "Não foi possível gerar resposta adicional: fila simulada esgotada.",
                model=self._model,
            )
        return self._responses.pop(0)
