"""Camada LangChain de modelos de chat para o TS-Zé (Gemini Flash & Gemma 4).

Diagrama didático do que acontece dentro de uma chamada `ChatGoogleGenerativeAI`:

    TSZeAgent (LangGraph)
           |
           |  [SystemMessage, HumanMessage, AIMessage, ToolMessage]
           v
    +---------------------------------------------------------------+
    |  ChatGoogleGenerativeAI  (langchain-google-genai)             |
    |   1. Converte mensagens LangChain -> JSON `contents` v1beta   |
    |   2. Serializa ferramentas `@tool` -> `functionDeclarations`  |
    |   3. Gerencia `thoughtSignature` e blocos `thinking`         |
    |   4. Extrai `tool_calls` estruturados e `usage_metadata`      |
    +---------------------------------------------------------------+
           |
           v  HTTPS + X-goog-api-key (nunca impressa em logs)
    Google AI Studio API (gemini-flash-latest | gemma-4-26b-a4b-it)
"""

from __future__ import annotations

import os
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from tsze.llm.gemini_provider import DEFAULT_GEMINI_MODEL, redact_secrets, resolve_gemini_api_key
from tsze.llm.protocol import (
    LLMAuthError,
    LLMProvider,
    Message,
    ToolCall,
    ToolDefinition,
)

_THINK_RE = re.compile(
    r"<(?:think|thought)>(.*?)</(?:think|thought)>"
    r"|<\|thought\|>(.*?)<\|thought\|>"
    r"|<unused94>thought(.*?)<unused95>",
    re.DOTALL | re.IGNORECASE,
)


def extract_visible_text(content: Any) -> str:
    """Extrai apenas texto visível de `AIMessage.content`, descartando raciocínio interno."""
    if isinstance(content, str):
        return _THINK_RE.sub("", content).strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                cleaned = _THINK_RE.sub("", item).strip()
                if cleaned:
                    chunks.append(cleaned)
            elif isinstance(item, dict):
                if item.get("thought") is True or item.get("type") in ("thinking", "reasoning"):
                    continue
                text_val = item.get("text")
                if isinstance(text_val, str):
                    cleaned = _THINK_RE.sub("", text_val).strip()
                    if cleaned:
                        chunks.append(cleaned)
        return "\n".join(chunks).strip()
    return str(content).strip() if content is not None else ""


def extract_thoughts(content: Any) -> list[str]:
    """Extrai blocos de raciocínio interno de `AIMessage.content` (Gemini, Gemma 4, vLLM, Qwen)."""
    thoughts: list[str] = []
    if isinstance(content, str):
        for match in _THINK_RE.findall(content):
            block = next((g for g in match if g), "") if isinstance(match, tuple) else match
            if block.strip():
                thoughts.append(redact_secrets(block.strip()))
        return thoughts
    if isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                thoughts.extend(extract_thoughts(item))
                continue
            if not isinstance(item, dict):
                continue
            is_thought = item.get("thought") is True or item.get("type") in ("thinking", "reasoning")
            if not is_thought:
                continue
            raw_txt = item.get("thinking") or item.get("reasoning") or item.get("text")
            if isinstance(raw_txt, str) and raw_txt.strip():
                thoughts.append(redact_secrets(raw_txt.strip()))
    return thoughts


def extract_message_thoughts(ai_message: AIMessage) -> list[str]:
    """Extrai pensamentos de qualquer campo de `AIMessage` (cloud Gemini ou local vLLM/llama.cpp)."""
    found: list[str] = []

    def _add(raw: Any) -> None:
        if isinstance(raw, str) and raw.strip():
            cleaned = redact_secrets(raw.strip())
            if cleaned not in found:
                found.append(cleaned)

    for block in extract_thoughts(getattr(ai_message, "content", None)):
        _add(block)

    for mapping in (
        getattr(ai_message, "additional_kwargs", None),
        getattr(ai_message, "response_metadata", None),
    ):
        if not isinstance(mapping, dict):
            continue
        for key in ("reasoning_content", "reasoning", "thought"):
            val = mapping.get(key)
            if isinstance(val, str):
                _add(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str):
                        _add(item)
                    elif isinstance(item, dict):
                        _add(item.get("text") or item.get("reasoning") or item.get("thinking"))

    # LangChain >= 1.0 standard `content_blocks`
    try:
        blocks = getattr(ai_message, "content_blocks", None)
        if isinstance(blocks, list):
            for blk in blocks:
                if isinstance(blk, dict) and blk.get("type") in ("reasoning", "thinking"):
                    _add(blk.get("reasoning") or blk.get("thinking") or blk.get("text"))
    except Exception:
        pass

    return found


def extract_token_usage(ai_message: AIMessage) -> int:
    """Lê de forma segura o total de tokens em `AIMessage.usage_metadata`."""
    meta = getattr(ai_message, "usage_metadata", None)
    if isinstance(meta, dict):
        total = meta.get("total_tokens")
        if isinstance(total, int) and total >= 0:
            return total
        inp = int(meta.get("input_tokens") or 0)
        out = int(meta.get("output_tokens") or 0)
        return max(0, inp + out)
    return 0


def create_chat_model(
    model: str = DEFAULT_GEMINI_MODEL,
    *,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_output_tokens: int = 4096,
    timeout: float = 120.0,
    max_retries: int = 2,
    allow_kaggle_secrets: bool = True,
    include_thoughts: bool = False,
    thinking_level: str | None = None,
    provider: str | None = None,
    base_url: str | None = None,
) -> BaseChatModel:
    """Instancia o modelo de chat LangChain (`gemini` via AI Studio ou `local` OpenAI-compatível).

    `provider="gemini"` (padrão): `ChatGoogleGenerativeAI` com leitura segura da chave.
    `provider="local"`: `ChatOpenAI` apontando para um servidor local (vLLM TPU ou
    llama.cpp) em `TSZE_LOCAL_BASE_URL` (padrão `http://127.0.0.1:8000/v1`); nenhuma chave
    de nuvem é necessária. `TSZE_LLM_BACKEND` define o padrão quando `provider` é omitido.

    Compatível com Gemini (`gemini-flash-latest`) e Gemma 4 (`gemma-4-26b-a4b-it`).
    """
    chosen = (provider or os.getenv("TSZE_LLM_BACKEND") or "gemini").strip().lower()
    if chosen == "local":
        from langchain_openai import ChatOpenAI

        class _LocalReasoningChatOpenAI(ChatOpenAI):
            """Preserva `reasoning_content` / `reasoning` do vLLM que o `ChatOpenAI` padrão descarta."""

            def _create_chat_result(self, response: Any, generation_info: dict[str, Any] | None = None) -> ChatResult:
                result = super()._create_chat_result(response, generation_info=generation_info)
                raw = (
                    response.model_dump()
                    if hasattr(response, "model_dump")
                    else (response if isinstance(response, dict) else {})
                )
                for gen, choice in zip(result.generations, raw.get("choices") or [], strict=False):
                    msg_dict = choice.get("message") or {}
                    reasoning = msg_dict.get("reasoning_content") or msg_dict.get("reasoning")
                    if isinstance(reasoning, str) and reasoning.strip():
                        gen.message.additional_kwargs["reasoning_content"] = reasoning.strip()
                return result

        local_extra: dict[str, Any] = {}
        if include_thoughts:
            local_extra["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
        return _LocalReasoningChatOpenAI(
            model=model,
            base_url=base_url or os.getenv("TSZE_LOCAL_BASE_URL") or "http://127.0.0.1:8000/v1",
            api_key="local",  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_output_tokens,  # type: ignore[call-arg]
            timeout=timeout,
            max_retries=max_retries,
            **local_extra,
        )
    if chosen != "gemini":
        raise ValueError(f"provider inválido: {chosen!r} (use 'gemini' ou 'local').")
    from langchain_google_genai import ChatGoogleGenerativeAI

    resolved_key = (api_key or "").strip() or resolve_gemini_api_key(
        allow_kaggle_secrets=allow_kaggle_secrets
    )
    if not resolved_key:
        raise LLMAuthError(
            "Chave de API ausente. Defina GEMINI_API_KEY, GOOGLE_API_KEY ou GOOGLE_AI_STUDIO."
        )
    extra_kwargs: dict[str, Any] = {}
    if include_thoughts or thinking_level is not None:
        thinking_cfg: dict[str, Any] = {}
        if include_thoughts:
            thinking_cfg["include_thoughts"] = True
        if thinking_level is not None:
            lvl = thinking_level.strip().lower()
            if lvl:
                thinking_cfg["thinking_level"] = lvl
        elif include_thoughts and "flash-lite" in model.lower():
            # Flash-Lite defaults to minimal/off thinking; explicitly enable so thoughts appear
            if "2.5" in model:
                thinking_cfg["thinking_budget"] = 4096
            else:
                thinking_cfg["thinking_level"] = "medium"
        extra_kwargs["thinking_config"] = thinking_cfg
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=resolved_key,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        timeout=timeout,
        max_retries=max_retries,
        **extra_kwargs,
    )


def _lc_to_tsze_messages(messages: list[BaseMessage]) -> list[Message]:
    converted: list[Message] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            converted.append(Message(role="system", content=extract_visible_text(msg.content)))
        elif isinstance(msg, HumanMessage):
            converted.append(Message(role="user", content=extract_visible_text(msg.content)))
        elif isinstance(msg, AIMessage):
            tcs = tuple(
                ToolCall(
                    call_id=str(tc.get("id") or f"call_{idx}"),
                    name=str(tc.get("name") or ""),
                    arguments=dict(tc.get("args") or {}),
                    thought_signature=(
                        msg.additional_kwargs.get("thought_signatures", {}).get(
                            str(tc.get("id") or f"call_{idx}")
                        )
                        if isinstance(msg.additional_kwargs.get("thought_signatures"), dict)
                        else None
                    ),
                )
                for idx, tc in enumerate(msg.tool_calls or [])
            )
            converted.append(
                Message(
                    role="assistant",
                    content=extract_visible_text(msg.content),
                    tool_calls=tcs,
                )
            )
        elif isinstance(msg, ToolMessage):
            converted.append(
                Message(
                    role="tool",
                    content=extract_visible_text(msg.content),
                    tool_call_id=msg.tool_call_id,
                    name=msg.name,
                )
            )
    return converted


class ProviderChatModelAdapter(BaseChatModel):
    """Adaptador fino LangChain `BaseChatModel` para qualquer `tsze.llm.LLMProvider`.

    Permite rodar exatamente o mesmo grafo LangGraph com `MockLLMProvider` em CI
    ou com `GeminiProvider` via REST sem depender de SDKs proprietários extras.
    """

    provider: Any
    bound_tools: list[ToolDefinition] = []
    default_temperature: float = 0.0
    default_max_output_tokens: int = 4096

    @property
    def _llm_type(self) -> str:
        name = getattr(self.provider, "provider_name", "custom")
        return f"tsze-{name}"

    def bind_tools(  # type: ignore[override]
        self,
        tools: list[BaseTool | dict[str, Any]],
        **kwargs: Any,  # noqa: ARG002
    ) -> ProviderChatModelAdapter:
        """Converte ferramentas LangChain `@tool` em `ToolDefinition` do TS-Zé."""
        defs: list[ToolDefinition] = []
        for tool_obj in tools:
            schema = convert_to_openai_tool(tool_obj).get("function", {})
            defs.append(
                ToolDefinition(
                    name=str(schema.get("name") or getattr(tool_obj, "name", "tool")),
                    description=str(schema.get("description") or ""),
                    parameters_schema=dict(schema.get("parameters") or {"type": "object"}),
                )
            )
        return ProviderChatModelAdapter(
            provider=self.provider,
            bound_tools=defs,
            default_temperature=self.default_temperature,
            default_max_output_tokens=self.default_max_output_tokens,
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,  # noqa: ARG002
        run_manager: CallbackManagerForLLMRun | None = None,  # noqa: ARG002
        **kwargs: Any,
    ) -> ChatResult:
        tsze_msgs = _lc_to_tsze_messages(messages)
        temperature = float(kwargs.get("temperature", self.default_temperature))
        max_tokens = int(kwargs.get("max_output_tokens", self.default_max_output_tokens))

        prov: LLMProvider = self.provider
        resp = prov.generate(
            tsze_msgs,
            tools=self.bound_tools or None,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        lc_tool_calls = [
            {"id": tc.call_id, "name": tc.name, "args": dict(tc.arguments)}
            for tc in resp.tool_calls
        ]
        sigs = {tc.call_id: tc.thought_signature for tc in resp.tool_calls if tc.thought_signature}
        ai_msg = AIMessage(
            content=redact_secrets(resp.text),
            tool_calls=lc_tool_calls,
            additional_kwargs={"thought_signatures": sigs} if sigs else {},
            usage_metadata={
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
                "total_tokens": resp.usage.total_tokens,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])
