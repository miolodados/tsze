"""Provider isolado para a Gemini API (Google AI Studio) (Phase 3 — #4).

Segurança e governança implementadas:
- Chave via variável de ambiente (`GEMINI_API_KEY` / `GOOGLE_API_KEY`) ou Kaggle Secrets.
- Nenhuma credencial é exibida em `__repr__`, logs ou mensagens de exceção.
- Retry exponencial estritamente limitado apenas para erros transitórios (429, 503, timeout).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from tsze.llm.protocol import (
    FinishReason,
    LLMAuthError,
    LLMError,
    LLMMalformedResponseError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

RECOMMENDED_MODELS: tuple[str, ...] = (
    "gemini-flash-latest",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
)
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

_SECRET_PATTERN = re.compile(r"(AQ\.[0-9A-Za-z\-_]{10,}|AIza[0-9A-Za-z\-_]{10,}|key=[^&\s\"']+)")


def redact_secrets(text: str, known_secret: str | None = None) -> str:
    """Remove qualquer vestígio de chaves de API antes de logar ou levantar exceções."""
    cleaned = _SECRET_PATTERN.sub("[REDACTED]", text)
    if known_secret:
        cleaned = cleaned.replace(known_secret, "[REDACTED]")
    return cleaned


def resolve_gemini_api_key(*, allow_kaggle_secrets: bool = True) -> str | None:
    """Resolve a chave da Gemini/AI Studio API via env vars ou Kaggle Secrets sem expô-la."""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_AI_STUDIO"):
        val = os.getenv(env_name, "").strip()
        if val:
            return val
    if allow_kaggle_secrets:
        try:
            from kaggle_secrets import UserSecretsClient

            client = UserSecretsClient()
            for secret_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_AI_STUDIO"):
                try:
                    secret_val = (client.get_secret(secret_name) or "").strip()
                    if secret_val:
                        return secret_val
                except Exception:
                    continue
        except Exception:
            pass
    return None


@dataclass(frozen=True, slots=True)
class GeminiConfig:
    """Configuração declarativa do adaptador Gemini Flash / Gemma 4 (REST v1beta)."""

    model: str = DEFAULT_GEMINI_MODEL
    timeout_seconds: float = 60.0
    max_retries: int = 5
    initial_backoff_seconds: float = 2.0

    @classmethod
    def from_env(cls) -> GeminiConfig:
        """Lê `TSZE_GEMINI_MODEL` e limites opcionais do ambiente."""
        model = os.getenv("TSZE_GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        timeout = float(os.getenv("TSZE_GEMINI_TIMEOUT", "60.0"))
        max_retries = int(os.getenv("TSZE_GEMINI_MAX_RETRIES", "5"))
        return cls(model=model, timeout_seconds=timeout, max_retries=max_retries)


def _convert_messages_to_gemini_payload(
    messages: list[Message],
    tools: list[ToolDefinition] | None,
    *,
    temperature: float,
    max_output_tokens: int,
) -> dict[str, Any]:
    """Converte mensagens e ferramentas para o payload JSON v1beta (Gemini & Gemma 4)."""
    system_parts: list[dict[str, str]] = []
    contents: list[dict[str, Any]] = []

    idx = 0
    while idx < len(messages):
        msg = messages[idx]
        if msg.role == "system":
            if msg.content:
                system_parts.append({"text": msg.content})
            idx += 1
        elif msg.role == "user":
            contents.append({"role": "user", "parts": [{"text": msg.content}]})
            idx += 1
        elif msg.role == "assistant":
            parts: list[dict[str, Any]] = []
            if msg.content:
                parts.append({"text": msg.content})
            for tc in msg.tool_calls:
                fc_part: dict[str, Any] = {
                    "functionCall": {"name": tc.name, "args": dict(tc.arguments)}
                }
                if tc.thought_signature:
                    fc_part["thoughtSignature"] = tc.thought_signature
                parts.append(fc_part)
            if parts:
                contents.append({"role": "model", "parts": parts})
            idx += 1
        elif msg.role == "tool":
            # Agrupa múltiplas respostas de ferramenta consecutivas no mesmo turno 'user'
            tool_parts: list[dict[str, Any]] = []
            while idx < len(messages) and messages[idx].role == "tool":
                tmsg = messages[idx]
                try:
                    parsed_resp = json.loads(tmsg.content) if tmsg.content else {}
                    if not isinstance(parsed_resp, dict):
                        parsed_resp = {"result": parsed_resp}
                except Exception:
                    parsed_resp = {"result": tmsg.content}
                tool_parts.append(
                    {
                        "functionResponse": {
                            "name": tmsg.name or "tool",
                            "response": parsed_resp,
                        }
                    }
                )
                idx += 1
            contents.append({"role": "user", "parts": tool_parts})
        else:
            idx += 1

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    if tools:
        payload["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    }
                    for t in tools
                ]
            }
        ]
    return payload


def _parse_gemini_json_response(
    raw: dict[str, Any], *, model: str, latency_ms: float
) -> LLMResponse:
    """Normaliza uma resposta JSON da Gemini API para `LLMResponse`."""
    candidates = raw.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise LLMMalformedResponseError("Resposta Gemini sem candidatos válidos.")

    cand = candidates[0]
    content = cand.get("content") or {}
    parts = content.get("parts") or []
    if not isinstance(parts, list):
        raise LLMMalformedResponseError("Resposta Gemini com campo 'parts' inválido.")

    text_chunks: list[str] = []
    tool_calls: list[ToolCall] = []
    for idx, part in enumerate(parts):
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            # Modelos com raciocínio interno (Gemma 4 / Gemini Thinking) emitem partes thought=True
            continue
        if isinstance(part.get("text"), str):
            text_chunks.append(part["text"])
        if isinstance(part.get("functionCall"), dict):
            fc = part["functionCall"]
            name = str(fc.get("name") or "").strip()
            if not name:
                raise LLMMalformedResponseError("functionCall sem nome de ferramenta.")
            args = fc.get("args") or {}
            if not isinstance(args, dict):
                raise LLMMalformedResponseError(f"Argumentos inválidos para ferramenta '{name}'.")
            call_id = str(fc.get("id") or f"gemini_call_{idx}")
            raw_sig = part.get("thoughtSignature")
            sig = raw_sig if isinstance(raw_sig, str) and raw_sig else None
            tool_calls.append(
                ToolCall(
                    call_id=call_id,
                    name=name,
                    arguments=args,
                    thought_signature=sig,
                )
            )

    raw_reason = str(cand.get("finishReason") or "STOP").upper()
    if tool_calls:
        finish = FinishReason.TOOL_CALLS
    elif raw_reason == "MAX_TOKENS":
        finish = FinishReason.MAX_TOKENS
    elif raw_reason == "SAFETY":
        finish = FinishReason.SAFETY
    else:
        finish = FinishReason.STOP

    usage_raw = raw.get("usageMetadata") or {}
    in_tok = int(usage_raw.get("promptTokenCount") or 0)
    out_tok = int(usage_raw.get("candidatesTokenCount") or 0)
    tot_tok = int(usage_raw.get("totalTokenCount") or (in_tok + out_tok))

    return LLMResponse(
        text="\n".join(text_chunks).strip(),
        tool_calls=tuple(tool_calls),
        finish_reason=finish,
        usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok, total_tokens=tot_tok),
        model=model,
        latency_ms=round(latency_ms, 2),
        provider_name="gemini",
    )


class GeminiProvider:
    """Adaptador Gemini API independente do core, com retry controlado e redação de segredos."""

    def __init__(
        self,
        api_key: str,
        *,
        config: GeminiConfig | None = None,
        transport: Any | None = None,
    ) -> None:
        key = (api_key or "").strip()
        if not key:
            raise LLMAuthError(
                "Chave Gemini API ausente. Defina GEMINI_API_KEY ou use Kaggle Secrets."
            )
        self._api_key = key
        self.config = config or GeminiConfig.from_env()
        self._transport = transport  # injetável para testes unitários sem rede
        self.call_history: list[dict[str, Any]] = []

    def __repr__(self) -> str:
        return f"GeminiProvider(model={self.config.model!r}, api_key='[REDACTED]')"

    @property
    def model_name(self) -> str:
        return self.config.model

    @property
    def provider_name(self) -> str:
        return "gemini"

    @classmethod
    def from_env(
        cls,
        *,
        config: GeminiConfig | None = None,
        allow_kaggle_secrets: bool = True,
    ) -> GeminiProvider:
        """Instancia `GeminiProvider` a partir de variáveis de ambiente ou Kaggle Secrets."""
        key = resolve_gemini_api_key(allow_kaggle_secrets=allow_kaggle_secrets)
        if not key:
            raise LLMAuthError(
                "Nenhuma chave GEMINI_API_KEY / GOOGLE_API_KEY encontrada no ambiente."
            )
        return cls(api_key=key, config=config)

    def _default_rest_call(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Executa chamada HTTPS na Gemini REST API v1beta usando biblioteca padrão."""
        url = f"{GEMINI_REST_BASE}/{self.config.model}:generateContent"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url=url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                raw_text = resp.read().decode("utf-8")
                return json.loads(raw_text)
        except urllib.error.HTTPError as exc:
            err_body = ""
            with contextlib.suppress(Exception):
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            safe_msg = redact_secrets(err_body, self._api_key)
            if exc.code in (401, 403):
                raise LLMAuthError(
                    f"Autenticação Gemini recusada (HTTP {exc.code}): {safe_msg}"
                ) from exc
            if exc.code == 429:
                raise LLMRateLimitError(
                    f"Cota/rate limit da Gemini API atingido (HTTP 429): {safe_msg}"
                ) from exc
            if 500 <= exc.code < 600:
                raise LLMUnavailableError(
                    f"Gemini API temporariamente indisponível (HTTP {exc.code}): {safe_msg}"
                ) from exc
            raise LLMMalformedResponseError(
                f"Erro HTTP {exc.code} da Gemini API: {safe_msg}"
            ) from exc
        except TimeoutError as exc:
            raise LLMTimeoutError(
                f"Timeout ({self.config.timeout_seconds}s) aguardando resposta do Gemini."
            ) from exc
        except urllib.error.URLError as exc:
            safe_reason = redact_secrets(str(exc.reason), self._api_key)
            if "timed out" in safe_reason.lower():
                raise LLMTimeoutError(f"Timeout na conexão com Gemini: {safe_reason}") from exc
            raise LLMUnavailableError(f"Falha de rede ao acessar Gemini: {safe_reason}") from exc
        except json.JSONDecodeError as exc:
            raise LLMMalformedResponseError(f"JSON inválido retornado pelo Gemini: {exc}") from exc

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        payload = _convert_messages_to_gemini_payload(
            messages, tools, temperature=temperature, max_output_tokens=max_output_tokens
        )
        caller = self._transport or self._default_rest_call

        attempt = 0
        while True:
            t0 = time.monotonic()
            try:
                raw_json = caller(payload)
                latency_ms = (time.monotonic() - t0) * 1000.0
                if not isinstance(raw_json, dict):
                    raise LLMMalformedResponseError(
                        "Payload de resposta do provedor não é um objeto JSON."
                    )
                response = _parse_gemini_json_response(
                    raw_json, model=self.config.model, latency_ms=latency_ms
                )
                self.call_history.append(
                    {
                        "model": response.model,
                        "latency_ms": response.latency_ms,
                        "input_tokens": response.usage.input_tokens,
                        "output_tokens": response.usage.output_tokens,
                        "finish_reason": response.finish_reason.value,
                        "error": None,
                    }
                )
                return response
            except LLMError as exc:
                latency_ms = (time.monotonic() - t0) * 1000.0
                safe_msg = redact_secrets(exc.message, self._api_key)
                self.call_history.append(
                    {
                        "model": self.config.model,
                        "latency_ms": round(latency_ms, 2),
                        "error_code": exc.code,
                        "error_message": safe_msg,
                    }
                )
                if exc.transient and attempt < self.config.max_retries:
                    backoff = min(20.0, self.config.initial_backoff_seconds * (2**attempt))
                    attempt += 1
                    time.sleep(backoff)
                    continue
                if type(exc) is LLMError:
                    raise LLMError(exc.code, safe_msg, transient=exc.transient) from exc
                raise exc from exc
