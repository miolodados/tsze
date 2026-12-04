"""Grafo de estados do agente TS-Zé construído com LangGraph (`StateGraph`).

Diagrama do grafo compilado e do fluxo interno do LangGraph:

                      +-----------+
                      |  __start__ |
                      +-----+-----+
                            |
                            v
                 +---------------------+
                 |     agent_node      |<-------------------+
                 |  Checa limites:     |                    |
                 |  iter/tempo/tokens  |                    |
                 |  + ChatModel.invoke |                    |
                 +----------+----------+                    |
                            |                               |
            [tool_calls? & !stop_status]                    |
                   /              \\                         |
                SIM               NÃO                       |
                 /                  \\                       |
                v                    v                      |
      +------------------+      +---------+                 |
      |    tools_node    |      | __end__ |                 |
      |  ToolRouter AST  |      +---------+                 |
      |  + DuckDB RO     |           ^                      |
      +--------+---------+           |                      |
               |                     | [stop_status!=None]  |
               +---[route_after_tools]+---------------------+

O que o LangGraph gerencia automaticamente em cada ciclo ("superstep"):
1. `TSZeGraphState`: estado tipado (`TypedDict`) compartilhado entre todos os nós.
2. Reducer `add_messages`: anexa novas `AIMessage` e `ToolMessage` sem sobrescrever o histórico.
3. Roteamento condicional (`add_conditional_edges`): decide ir para `tools`, voltar ao `agent`
   ou encerrar em `END` ao atingir resposta final, abstenção ou bloqueio de segurança.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tsze.agent.compaction import compact_messages_for_llm
from tsze.agent.tools import ToolRouter, build_langchain_tools
from tsze.llm.chat_model import extract_message_thoughts, extract_token_usage
from tsze.llm.gemini_provider import redact_secrets
from tsze.llm.protocol import LLMError

logger = logging.getLogger("tsze.agent.graph")

_RETRY_DELAY_RE = re.compile(
    r"retryDelay['\":\s]+(\d+(?:\.\d+)?)s|retry in (\d+(?:\.\d+)?)s",
    re.IGNORECASE,
)


def _classify_llm_error(message: str) -> tuple[str, bool, float | None]:
    """Classifica erros da API LLM em `(codigo, transitorio, retry_delay_seg)`.

    Evita falsos positivos (ex.: `'403'` dentro de `'18403s'`) e diferencia
    estouro de cota diária (`PerDay` / delay > 90s -> `QUOTA_EXHAUSTED`, não
    retentável) de limite por minuto (`RATE_LIMIT`, retentável após espera curta).
    """
    upper = message.upper()
    if any(
        tok in upper
        for tok in (
            "PERMISSION_DENIED",
            "UNAUTHENTICATED",
            "API_KEY_INVALID",
            "HTTP 401",
            "HTTP 403",
            "'CODE': 401",
            "'CODE': 403",
            '"CODE": 401',
            '"CODE": 403',
        )
    ):
        return ("AUTH_ERROR", False, None)

    parsed_delay: float | None = None
    match = _RETRY_DELAY_RE.search(message)
    if match:
        raw_s = match.group(1) or match.group(2)
        if raw_s:
            parsed_delay = float(raw_s)

    if "429" in message or "RESOURCE_EXHAUSTED" in upper:
        if "PERDAY" in upper or (parsed_delay is not None and parsed_delay > 90.0):
            return ("QUOTA_EXHAUSTED", False, None)
        wait_sec = 25.0 if parsed_delay is None else min(68.0, max(5.0, parsed_delay + 2.0))
        return ("RATE_LIMIT", True, wait_sec)

    if any(
        tok in upper
        for tok in ("503", "504", "UNAVAILABLE", "DEADLINE_EXCEEDED", "TIMED OUT", "TIMEOUT")
    ):
        return ("UNAVAILABLE", True, None)

    return ("LLM_ERROR", False, None)


class TSZeGraphState(TypedDict):
    """Estado auditável propagado entre os nós `agent` e `tools` no LangGraph."""

    messages: Annotated[list[BaseMessage], add_messages]
    iterations: int
    tool_calls_used: int
    sql_failures: int
    blocked_hits: int
    total_tokens: int
    seen_signatures: list[str]
    stop_status: str | None
    stop_reason: str | None
    trace: list[dict[str, object]]
    thoughts: list[str]


def _compute_backoff_seconds(attempt: int, parsed_delay: float | None) -> float:
    """Calcula espera com backoff exponencial (`5s -> 10s -> 20s -> 40s -> 60s`)."""
    exp_delay = min(60.0, 5.0 * (2**attempt))
    if parsed_delay is not None:
        return min(90.0, max(parsed_delay, exp_delay))
    return exp_delay


def build_tsze_graph(
    chat_model: BaseChatModel,
    router: ToolRouter,
    *,
    max_iterations: int,
    max_tool_calls: int,
    max_sql_repairs: int,
    max_duration_seconds: float,
    max_total_tokens: int,
    start_time: float,
    retry_budget_seconds: float = 600.0,
    auto_compact_context: bool = True,
) -> Any:
    """Constrói e compila o `StateGraph` de raciocínio SQL auditável em DuckDB."""
    tools: list[BaseTool] = build_langchain_tools(router)
    tool_map: dict[str, BaseTool] = {t.name: t for t in tools}
    bound_model = chat_model.bind_tools(tools)

    def agent_node(state: TSZeGraphState) -> dict[str, Any]:
        if state["iterations"] >= max_iterations:
            return {
                "stop_status": "ABSTAINED",
                "stop_reason": "Número máximo de iterações atingido sem resposta conclusiva.",
            }
        if (time.monotonic() - start_time) > max_duration_seconds:
            return {
                "stop_status": "ABSTAINED",
                "stop_reason": "Tempo limite de execução do agente excedido antes da conclusão.",
            }
        if state["total_tokens"] > max_total_tokens:
            return {
                "stop_status": "ABSTAINED",
                "stop_reason": "Orçamento de tokens da sessão excedido.",
            }

        next_iter = state["iterations"] + 1
        trace = list(state["trace"])
        ai_msg: Any = None
        last_code = "LLM_ERROR"
        last_msg = ""
        retry_started = time.monotonic()
        retry_attempt = 0

        llm_messages = state["messages"]
        if auto_compact_context:
            llm_messages, saved_chars = compact_messages_for_llm(llm_messages)
            if saved_chars > 0:
                logger.info(
                    "[iter %d] Compactação segura economizou %d chars de contexto",
                    next_iter,
                    saved_chars,
                )
        logger.info("[iter %d] Enviando %d mensagem(ns) ao LLM...", next_iter, len(llm_messages))
        _llm_t0 = time.monotonic()
        while True:
            try:
                ai_msg = bound_model.invoke(llm_messages)
                break
            except LLMError as exc:
                last_msg = redact_secrets(exc.message)
                last_code, retryable, parsed_delay = _classify_llm_error(last_msg)
                if exc.code in {"AUTH_ERROR", "RATE_LIMIT", "UNAVAILABLE", "TIMEOUT"}:
                    last_code = exc.code
                    retryable = exc.transient
            except Exception as exc:
                last_msg = redact_secrets(str(exc))
                last_code, retryable, parsed_delay = _classify_llm_error(last_msg)

            now = time.monotonic()
            elapsed_retry = now - retry_started
            budget_left = retry_budget_seconds - elapsed_retry
            session_left = max_duration_seconds - (now - start_time)
            max_wait = min(budget_left, session_left - 5.0)
            if retryable and max_wait > 1.0:
                wait_sec = min(_compute_backoff_seconds(retry_attempt, parsed_delay), max_wait)
                trace.append(
                    {
                        "iteration": next_iter,
                        "transient_retry": retry_attempt + 1,
                        "code": last_code,
                        "sleep_sec": round(wait_sec, 1),
                        "elapsed_retry_sec": round(elapsed_retry, 1),
                    }
                )
                time.sleep(wait_sec)
                retry_attempt += 1
                continue

            trace.append({"iteration": next_iter, "llm_error": last_code, "message": last_msg})
            return {
                "iterations": next_iter,
                "trace": trace,
                "stop_status": "ERROR",
                "stop_reason": f"Erro no provedor de LLM ({last_code}): {last_msg}",
            }

        if not isinstance(ai_msg, AIMessage):
            ai_msg = AIMessage(content=str(ai_msg))
        added_tokens = extract_token_usage(ai_msg)
        thoughts = list(state.get("thoughts") or [])
        new_thoughts = extract_message_thoughts(ai_msg)
        thoughts.extend(new_thoughts)
        _tcs = getattr(ai_msg, "tool_calls", None) or []
        logger.info(
            "[iter %d] LLM respondeu em %.1fs (tokens=+%d, tool_calls=%d, pensamentos=+%d)",
            next_iter,
            time.monotonic() - _llm_t0,
            added_tokens,
            len(_tcs),
            len(new_thoughts),
        )
        return {
            "messages": [ai_msg],
            "iterations": next_iter,
            "total_tokens": state["total_tokens"] + added_tokens,
            "trace": trace,
            "thoughts": thoughts,
        }

    def tools_node(state: TSZeGraphState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = list(getattr(last_msg, "tool_calls", None) or [])
        tool_messages: list[ToolMessage] = []
        trace = list(state["trace"])
        seen = list(state["seen_signatures"])
        calls_used = state["tool_calls_used"]
        sql_failures = state["sql_failures"]
        blocked_hits = state["blocked_hits"]

        for idx, tc in enumerate(tool_calls):
            name = str(tc.get("name") or "")
            args = dict(tc.get("args") or {})
            call_id = str(tc.get("id") or f"call_{state['iterations']}_{idx}")

            if calls_used >= max_tool_calls:
                return {
                    "messages": tool_messages,
                    "tool_calls_used": calls_used,
                    "trace": trace,
                    "stop_status": "ABSTAINED",
                    "stop_reason": "Limite máximo de chamadas de ferramentas atingido; abstenção.",
                }

            sig_name = f"{name}@{len(router.sql_attempts)}" if name in ("make_chart", "make_interactive_chart") else name
            sig = f"{sig_name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
            if sig in seen:
                if name in ("load_skill", "get_catalog") and seen.count(sig) == 1:
                    seen.append(sig)
                    calls_used += 1
                    trace.append(
                        {"iteration": state["iterations"], "tool": name, "ok": True, "cached_hint": True}
                    )
                    hint_payload = {
                        "ok": True,
                        "already_loaded": True,
                        "note": (
                            f"A chamada `{name}` com os mesmos argumentos já foi executada nesta sessão "
                            "e o conteúdo completo está disponível nas mensagens anteriores. "
                            "Não repita esta chamada; prossiga com `run_query`, `make_interactive_chart` "
                            "ou escreva a resposta final."
                        ),
                    }
                    tool_messages.append(
                        ToolMessage(
                            content=ToolRouter.serialize_tool_result(hint_payload),
                            tool_call_id=call_id,
                            name=name,
                        )
                    )
                    continue
                trace.append({"iteration": state["iterations"], "repeated_tool_call": name})
                return {
                    "messages": tool_messages,
                    "tool_calls_used": calls_used,
                    "seen_signatures": seen,
                    "trace": trace,
                    "stop_status": "ABSTAINED",
                    "stop_reason": (
                        "Detecção de chamada repetida de ferramenta sem progresso; "
                        "encerrando com abstenção segura."
                    ),
                }

            seen.append(sig)
            calls_used += 1
            _preview = args.get("sql") or args.get("table_name") or args.get("kind") or ""
            logger.info("[iter %d] Tool #%d `%s` -> %s", state["iterations"], calls_used, name, str(_preview)[:140])
            if name in tool_map:
                try:
                    raw_out = tool_map[name].invoke(args)
                    payload = json.loads(raw_out) if isinstance(raw_out, str) else dict(raw_out)
                except Exception as exc:
                    payload = {
                        "ok": False,
                        "error_code": "INVALID_ARGUMENTS",
                        "error": redact_secrets(str(exc)[:400]),
                    }
            else:
                payload = {
                    "ok": False,
                    "error_code": "UNKNOWN_TOOL",
                    "error": f"Ferramenta desconhecida: '{name}'.",
                }

            args_preview = ""
            if name == "run_query" and isinstance(args.get("sql"), str):
                args_preview = redact_secrets(
                    str(payload.get("executed_sql") or args["sql"]).strip()
                )
            elif name == "get_catalog":
                tname = args.get("table_name")
                args_preview = f"table_name={tname}" if tname else "catálogo resumido"
            elif name == "make_chart":
                args_preview = redact_secrets(
                    f"kind={args.get('kind')} x={args.get('x')} y={args.get('y')}"
                )

            trace_entry: dict[str, object] = {
                "iteration": state["iterations"],
                "tool": name,
                "ok": payload.get("ok"),
                "error_code": payload.get("error_code"),
            }
            if args_preview:
                trace_entry["args_preview"] = args_preview
            if payload.get("row_count") is not None:
                trace_entry["row_count"] = payload["row_count"]
            if payload.get("elapsed_ms") is not None:
                trace_entry["elapsed_ms"] = payload["elapsed_ms"]
            if not payload.get("ok") and payload.get("error"):
                trace_entry["message"] = redact_secrets(str(payload["error"])[:240])
            trace.append(trace_entry)
            tool_messages.append(
                ToolMessage(
                    content=ToolRouter.serialize_tool_result(payload),
                    name=name,
                    tool_call_id=call_id,
                )
            )

            if not payload.get("ok") and name == "run_query":
                sql_failures += 1
                if payload.get("blocked"):
                    blocked_hits += 1
                if sql_failures > max_sql_repairs:
                    return {
                        "messages": tool_messages,
                        "tool_calls_used": calls_used,
                        "sql_failures": sql_failures,
                        "blocked_hits": blocked_hits,
                        "seen_signatures": seen,
                        "trace": trace,
                        "stop_status": "BLOCKED" if blocked_hits > 0 else "ABSTAINED",
                        "stop_reason": (
                            "A consulta SQL foi bloqueada ou excedeu o limite de "
                            f"correções ({payload.get('error_code')}: {payload.get('error')})."
                        ),
                    }

        return {
            "messages": tool_messages,
            "tool_calls_used": calls_used,
            "sql_failures": sql_failures,
            "blocked_hits": blocked_hits,
            "seen_signatures": seen,
            "trace": trace,
        }

    def route_after_agent(state: TSZeGraphState) -> str:
        if state.get("stop_status"):
            return END
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return END

    def route_after_tools(state: TSZeGraphState) -> str:
        if state.get("stop_status"):
            return END
        return "agent"

    workflow = StateGraph(TSZeGraphState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tools_node)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    workflow.add_conditional_edges("tools", route_after_tools, {"agent": "agent", END: END})
    return workflow.compile()


def describe_graph_ascii(compiled_graph: Any) -> str:
    """Retorna representação ASCII do grafo LangGraph compilado."""
    try:
        return str(compiled_graph.get_graph().draw_ascii())
    except Exception:
        return (
            "__start__ --> agent_node --(tool_calls?)--> tools_node --(loop)--> agent_node\n"
            "                  |                                 |\n"
            "                  +--(resposta final / stop)---> __end__"
        )
