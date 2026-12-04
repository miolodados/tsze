"""Cache local de sessão (`tsze.continua`) e compactação segura de contexto por tipo e tamanho.

Princípios arquiteturais (ver `docs/adr_continua_e_contexto.md`):
1. **100% determinístico em Python** — zero chamadas extras ao LLM, zero risco de alterar números.
2. **Nunca compacta `run_query` pequeno (`<= 10` linhas ou `<= 1.500` chars)** dentro da mesma
   pergunta, preservando integralmente toda evidência numérica para síntese multi-etapa.
3. **Compacta apenas o que é volumoso ou descartável:** erros já resolvidos, miolo de `run_query`
   grandes antigos (mantendo top 3 + bottom 2 linhas), `get_catalog` / `load_skill` antigos sob
   pressão de contexto.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage

from tsze.execution.models import QueryResult

SMALL_QUERY_MAX_ROWS = 10
SMALL_QUERY_MAX_CHARS = 1_500
LARGE_QUERY_MIN_CHARS = 2_000
DEFAULT_COMPACTION_CHAR_THRESHOLD = 24_000


@dataclass(frozen=True, slots=True)
class TurnSnapshot:
    """Resumo factual e auditável de um turno concluído na sessão local."""

    turn_index: int
    question: str
    conclusion: str
    status: str
    executed_sqls: tuple[str, ...]
    query_summaries: tuple[str, ...]


@dataclass
class SessionCache:
    """Cache local em memória mantido em `TSZeAgent` para suportar `tsze.continua(...)`."""

    turns: list[TurnSnapshot] = field(default_factory=list)
    query_results: dict[int, QueryResult] = field(default_factory=dict)
    loaded_skills: list[str] = field(default_factory=list)
    max_turns: int = 5
    max_cached_queries: int = 12

    def clear(self) -> None:
        self.turns.clear()
        self.query_results.clear()
        self.loaded_skills.clear()

    def record_turn(
        self,
        *,
        question: str,
        conclusion: str,
        status: str,
        executed_sqls: tuple[str, ...],
        query_results: dict[int, QueryResult],
        loaded_skills: list[str],
    ) -> None:
        self.query_results = dict(query_results)
        # Política FIFO para limitar uso de RAM em sessões muito longas
        if len(self.query_results) > self.max_cached_queries:
            keep_ids = sorted(self.query_results)[-self.max_cached_queries :]
            self.query_results = {qid: self.query_results[qid] for qid in keep_ids}

        for sk in loaded_skills:
            if sk not in self.loaded_skills:
                self.loaded_skills.append(sk)

        q_summaries = tuple(
            f"query_id={qid}: ({', '.join(res.columns[:8])}) — {res.row_count} linhas"
            for qid, res in sorted(self.query_results.items())
        )
        snap = TurnSnapshot(
            turn_index=len(self.turns) + 1,
            question=question.strip(),
            conclusion=conclusion.strip(),
            status=status,
            executed_sqls=executed_sqls,
            query_summaries=q_summaries,
        )
        self.turns.append(snap)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]


def build_continuation_context(session: SessionCache) -> str:
    """Constrói bloco compacto de memória factual para injetar em `tsze.continua(...)`."""
    if not session.turns:
        return ""

    lines = [
        "CONTEXTO DA SESSÃO ANTERIOR (`tsze.continua`):",
        "Use os fatos verificados abaixo como continuidade direta da conversa. "
        "Os `query_id` listados continuam carregados em memória e podem ser referenciados "
        "diretamente em `make_interactive_chart(query_id=...)` ou `make_chart(query_id=...)` "
        "sem reexecutar a consulta SQL. Caso precise de recortes ou valores individuais não "
        "listados na conclusão anterior, execute uma nova consulta via `run_query`.",
        "",
    ]
    for snap in session.turns:
        conc_clip = snap.conclusion[:1800]
        if len(snap.conclusion) > 1800:
            conc_clip += " [...]"
        lines.append(f"--- Turno #{snap.turn_index} ({snap.status}) ---")
        lines.append(f"Pergunta anterior: {snap.question}")
        lines.append(f"Conclusão anterior: {conc_clip}")
        if snap.executed_sqls:
            lines.append(f"SQLs executadas ({len(snap.executed_sqls)}): {snap.executed_sqls[-1][:400]}")
        lines.append("")

    if session.query_results:
        lines.append("Consultas já materializadas em memória (reutilizáveis em gráficos):")
        for qid, res in sorted(session.query_results.items()):
            cols_txt = ", ".join(res.columns[:10])
            if len(res.columns) > 10:
                cols_txt += f", ... (+{len(res.columns) - 10})"
            lines.append(f"- query_id={qid}: {res.row_count} linhas | colunas: [{cols_txt}]")

    return "\n".join(lines).strip()


def _parse_json_dict(content: Any) -> dict[str, Any] | None:
    if not isinstance(content, str):
        return None
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def compact_messages_for_llm(
    messages: list[BaseMessage],
    *,
    char_threshold: int = DEFAULT_COMPACTION_CHAR_THRESHOLD,
) -> tuple[list[BaseMessage], int]:
    """Compacta de forma segura e determinística `ToolMessage`s antigos antes de enviar ao LLM.

    Retorna `(mensagens_para_llm, chars_economizados)`. Não muta `messages` original.
    """
    tool_indices = [idx for idx, m in enumerate(messages) if isinstance(m, ToolMessage)]
    if len(tool_indices) <= 2:
        return list(messages), 0

    recent_tool_set = set(tool_indices[-2:])
    total_chars = sum(len(str(getattr(m, "content", "") or "")) for m in messages)
    above_threshold = total_chars > char_threshold

    # Rastreia o último índice de sucesso por ferramenta e de gráficos gerados
    last_ok_by_tool: dict[str, int] = {}
    last_chart_ok_idx = -1
    for idx in tool_indices:
        msg = messages[idx]
        tname = str(getattr(msg, "name", "") or "")
        payload = _parse_json_dict(msg.content)
        if payload and payload.get("ok") is True:
            last_ok_by_tool[tname] = idx
            if tname in ("make_interactive_chart", "make_chart"):
                last_chart_ok_idx = idx

    out: list[BaseMessage] = []
    saved_chars = 0

    for idx, msg in enumerate(messages):
        if not isinstance(msg, ToolMessage) or idx in recent_tool_set:
            out.append(msg)
            continue

        raw_content = str(msg.content or "")
        orig_len = len(raw_content)
        tname = str(getattr(msg, "name", "") or "")
        payload = _parse_json_dict(raw_content)
        if payload is None:
            out.append(msg)
            continue

        new_payload: dict[str, Any] | None = None

        # Regra 1: Erros já resolvidos ou run_query com 0 linhas já superado por consulta posterior
        is_failed = payload.get("ok") is False
        is_empty_query = tname == "run_query" and payload.get("ok") is True and payload.get("row_count") == 0
        if (is_failed or is_empty_query) and last_ok_by_tool.get(tname, -1) > idx:
            new_payload = {
                "ok": payload.get("ok"),
                "compacted": True,
                "note": f"Resultado anterior de `{tname}` ({payload.get('error_code') or '0 linhas'}) já superado por chamada posterior.",
            }

        # Regra 2: `run_query` grande (> 10 linhas E > 2.000 chars) antigo -> mantém top 3 + bottom 2
        # `run_query` pequeno (<= 10 linhas ou <= 1.500 chars) NUNCA é compactado!
        elif tname == "run_query" and payload.get("ok") is True:
            rows = payload.get("rows")
            if (
                isinstance(rows, list)
                and len(rows) > SMALL_QUERY_MAX_ROWS
                and orig_len > LARGE_QUERY_MIN_CHARS
            ):
                new_payload = {
                    "ok": True,
                    "compacted": True,
                    "query_id": payload.get("query_id"),
                    "columns": payload.get("columns"),
                    "row_count": payload.get("row_count"),
                    "rows_head": rows[:3],
                    "rows_tail": rows[-2:],
                    "note": (
                        f"Amostra compactada (3 primeiras + 2 últimas de {payload.get('row_count')} linhas). "
                        f"Todos os dados continuam intactos em query_id={payload.get('query_id')} para gráficos."
                    ),
                }

        # Regra 3 (sob limiar): `get_catalog` antigo após já haver `run_query` bem-sucedido
        elif (
            above_threshold
            and tname == "get_catalog"
            and payload.get("ok") is True
            and last_ok_by_tool.get("run_query", -1) > idx
            and orig_len > SMALL_QUERY_MAX_CHARS
        ):
            new_payload = {
                "ok": True,
                "compacted": True,
                "note": "Catálogo já consultado nesta sessão; chame `get_catalog(table_name=...)` apenas se precisar de outra tabela.",
            }

        # Regra 4 (sob limiar): `load_skill` antigo após gráfico já gerado com sucesso
        elif (
            above_threshold
            and tname == "load_skill"
            and payload.get("ok") is True
            and last_chart_ok_idx > idx
            and orig_len > SMALL_QUERY_MAX_CHARS
        ):
            new_payload = {
                "ok": True,
                "compacted": True,
                "skill_name": payload.get("skill_name"),
                "note": f"Skill `{payload.get('skill_name')}` já aplicada nesta sessão.",
            }

        if new_payload is not None:
            compacted_str = json.dumps(new_payload, default=str, ensure_ascii=False)
            if len(compacted_str) < orig_len:
                saved_chars += orig_len - len(compacted_str)
                out.append(
                    ToolMessage(
                        content=compacted_str,
                        tool_call_id=msg.tool_call_id,
                        name=msg.name,
                    )
                )
                continue

        out.append(msg)

    return out, saved_chars
