"""Testes do contrato LLM e provider Gemini isolado com mocks (Phase 3 — #4)."""

from __future__ import annotations

import urllib.error
from email.message import Message as EmailMessage
from io import BytesIO

import pytest

from tsze.llm import (
    DEFAULT_GEMINI_MODEL,
    FinishReason,
    GeminiConfig,
    GeminiProvider,
    LLMAuthError,
    LLMMalformedResponseError,
    LLMProvider,
    LLMRateLimitError,
    Message,
    MockLLMProvider,
    ToolDefinition,
    extract_thoughts,
    extract_visible_text,
    redact_secrets,
    resolve_gemini_api_key,
)


def test_mock_provider_satisfies_protocol() -> None:
    provider = MockLLMProvider([MockLLMProvider.text_response("ok")])
    assert isinstance(provider, LLMProvider)
    resp = provider.generate([Message(role="user", content="oi")])
    assert resp.text == "ok"
    assert resp.finish_reason == FinishReason.STOP


def test_gemini_provider_text_and_tool_call_and_secret_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TSZE_GEMINI_MODEL", raising=False)
    fake_secret = "AIzaSyFAKE_SECRET_DO_NOT_LEAK_12345"
    fake_aq_secret = "AQ.Ab8FAKE_KEY_DO_NOT_LEAK_67890"
    assert redact_secrets(f"token={fake_aq_secret}") == "token=[REDACTED]"

    def _fake_transport(payload: dict) -> dict:
        if payload.get("tools"):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"functionCall": {"name": "run_query", "args": {"sql": "SELECT 1"}}}
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 20,
                },
            }
        return {
            "candidates": [
                {"content": {"parts": [{"text": "Resposta normalizada."}]}, "finishReason": "STOP"}
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "totalTokenCount": 15,
            },
        }

    provider = GeminiProvider(api_key=fake_secret, transport=_fake_transport)
    assert fake_secret not in repr(provider)
    assert provider.model_name == DEFAULT_GEMINI_MODEL

    r_text = provider.generate([Message(role="user", content="Olá")])
    assert r_text.text == "Resposta normalizada."
    assert r_text.usage.total_tokens == 15

    r_tool = provider.generate(
        [Message(role="user", content="Consulta")],
        tools=[
            ToolDefinition(
                name="run_query", description="SQL", parameters_schema={"type": "object"}
            )
        ],
    )
    assert r_tool.finish_reason == FinishReason.TOOL_CALLS
    assert r_tool.tool_calls[0].name == "run_query"
    assert r_tool.tool_calls[0].arguments == {"sql": "SELECT 1"}


def test_gemini_retries_transient_429_then_succeeds() -> None:
    attempts = {"n": 0}

    def _flaky_transport(_payload: dict) -> dict:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise LLMRateLimitError("HTTP 429 quota exceeded")
        return {
            "candidates": [
                {"content": {"parts": [{"text": "Recuperado após 429."}]}, "finishReason": "STOP"}
            ],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 4,
                "totalTokenCount": 9,
            },
        }

    cfg = GeminiConfig(max_retries=2, initial_backoff_seconds=0.01)
    provider = GeminiProvider(
        api_key="AIzaSyTEST_KEY_00001", config=cfg, transport=_flaky_transport
    )
    resp = provider.generate([Message(role="user", content="Teste")])
    assert attempts["n"] == 2
    assert resp.text == "Recuperado após 429."


def test_gemini_raises_auth_and_malformed_and_http_errors_without_leaking_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_AI_STUDIO", raising=False)
    assert resolve_gemini_api_key(allow_kaggle_secrets=False) is None

    monkeypatch.setenv("GOOGLE_AI_STUDIO", "AQ.Ab8ENV_FALLBACK_TEST_12345")
    assert resolve_gemini_api_key(allow_kaggle_secrets=False) == "AQ.Ab8ENV_FALLBACK_TEST_12345"
    monkeypatch.delenv("GOOGLE_AI_STUDIO", raising=False)

    with pytest.raises(LLMAuthError):
        GeminiProvider.from_env(allow_kaggle_secrets=False)

    # Resposta malformada
    bad_provider = GeminiProvider(
        api_key="AIzaSyBAD_TEST_KEY", transport=lambda _p: {"candidates": []}
    )
    with pytest.raises(LLMMalformedResponseError):
        bad_provider.generate([Message(role="user", content="x")])

    # Erro HTTP 401 via urllib sem vazar a chave
    secret = "AIzaSyULTRA_SECRET_999999"

    def _raise_401(_req, timeout=None):  # noqa: ANN001, ARG001
        raise urllib.error.HTTPError(
            url=f"https://example.com?key={secret}",
            code=401,
            msg="Unauthorized",
            hdrs=EmailMessage(),
            fp=BytesIO(f"Invalid key {secret}".encode()),
        )

    monkeypatch.setattr("urllib.request.urlopen", _raise_401)
    p = GeminiProvider(api_key=secret)
    with pytest.raises(LLMAuthError) as exc_info:
        p.generate([Message(role="user", content="oi")])
    assert secret not in str(exc_info.value)


def test_gemini_thought_filtering_and_thought_signature_roundtrip() -> None:
    captured_payloads: list[dict] = []

    def _thinking_transport(payload: dict) -> dict:
        captured_payloads.append(payload)
        if len(captured_payloads) == 1:
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Raciocínio oculto que NÃO deve vazar.", "thought": True},
                                {
                                    "functionCall": {
                                        "id": "call_g4_1",
                                        "name": "run_query",
                                        "args": {"sql": "SELECT 1"},
                                    },
                                    "thoughtSignature": "sig_opaque_gemma4_abc",
                                },
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 18,
                },
            }
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Pensamento interno 2", "thought": True},
                            {"text": "Conclusão limpa em português."},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 6,
                "totalTokenCount": 26,
            },
        }

    provider = GeminiProvider(
        api_key="AQ.Ab8TEST_KEY_999999",
        config=GeminiConfig(model="gemma-4-26b-a4b-it"),
        transport=_thinking_transport,
    )
    t1 = provider.generate(
        [Message(role="system", content="Sys"), Message(role="user", content="Pergunta")],
        tools=[
            ToolDefinition(
                name="run_query",
                description="SQL",
                parameters_schema={"type": "object"},
            )
        ],
    )
    assert t1.text == ""
    assert t1.tool_calls[0].call_id == "call_g4_1"
    assert t1.tool_calls[0].thought_signature == "sig_opaque_gemma4_abc"

    t2 = provider.generate(
        [
            Message(role="user", content="Pergunta"),
            Message(role="assistant", content=t1.text, tool_calls=t1.tool_calls),
            Message(
                role="tool", name="run_query", tool_call_id="call_g4_1", content='{"ok": true}'
            ),
            Message(
                role="tool", name="get_catalog", tool_call_id="call_g4_2", content='{"tables": 28}'
            ),
        ]
    )
    assert t2.text == "Conclusão limpa em português."
    second_contents = captured_payloads[1]["contents"]
    assert second_contents[1]["parts"][0]["thoughtSignature"] == "sig_opaque_gemma4_abc"
    # Múltiplas tool responses consecutivas devem ser agrupadas em 1 turno 'user'
    assert second_contents[2]["role"] == "user"
    assert len(second_contents[2]["parts"]) == 2


def test_extract_visible_text_strips_langchain_thinking_blocks() -> None:
    mixed_content = [
        {"type": "thinking", "thinking": "Internal English chain of thought"},
        {"text": "Hidden thought", "thought": True},
        {"type": "text", "text": "Resumo oficial em português:"},
        {"type": "text", "text": "Comparecimento de 80,1%."},
    ]
    cleaned = extract_visible_text(mixed_content)
    assert cleaned == "Resumo oficial em português:\nComparecimento de 80,1%."
    assert "Internal English" not in cleaned
    assert extract_visible_text("Texto direto") == "Texto direto"

    thoughts = extract_thoughts(
        [
            {
                "type": "thinking",
                "thinking": "Passo 1: usar chave AIzaSyFAKE_SECRET_DO_NOT_LEAK_1.",
            },
            {"text": "Passo 2: verificar turno.", "thought": True},
            {"type": "text", "text": "Texto visível"},
        ]
    )
    assert len(thoughts) == 2
    assert "[REDACTED]" in thoughts[0]
    assert "AIza" not in thoughts[0]
    assert thoughts[1] == "Passo 2: verificar turno."
