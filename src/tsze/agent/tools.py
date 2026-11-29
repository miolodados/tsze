"""Roteador e validação estrita das ferramentas expostas ao agente TS-Zé (Phase 4 — #5)."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import BaseTool, tool

from tsze.agent.charts import (
    CHART_KINDS,
    ChartError,
    ChartImage,
    parse_chart_spec,
    render_chart_png,
)
from tsze.agent.tracing import traceable
from tsze.catalog.models import Catalog
from tsze.execution.duckdb_executor import DuckDBExecutor
from tsze.execution.models import ExecutionError, QueryResult
from tsze.guidelines.methodology import get_methodological_guidelines
from tsze.llm.protocol import ToolCall, ToolDefinition
from tsze.sql.validator import SQLValidationError


def get_agent_tool_definitions() -> list[ToolDefinition]:
    """Declaração canônica das ferramentas autorizadas ao agente."""
    return [
        ToolDefinition(
            name="get_guidelines",
            description=("Retorna as diretrizes metodológicas e avisos de governança do TSE 2026."),
            parameters_schema={"type": "object", "properties": {}, "required": []},
        ),
        ToolDefinition(
            name="get_catalog",
            description=(
                "Retorna o esquema semântico autorizado. Passe `table_name` para detalhes "
                "ou omita para receber o resumo compacto de todas as tabelas."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "table_name": {
                        "type": "string",
                        "description": "Nome opcional da tabela para detalhar colunas e limites.",
                    }
                },
                "required": [],
            },
        ),
        ToolDefinition(
            name="run_query",
            description=(
                "Valida via AST e executa uma única consulta SELECT/WITH read-only "
                "no DuckDB sobre as views autorizadas. Retorna um `query_id` numérico "
                "que pode ser referenciado depois em `make_chart`."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "Consulta DuckDB SELECT usando apenas views do catálogo.",
                    }
                },
                "required": ["sql"],
            },
        ),
        ToolDefinition(
            name="make_chart",
            description=(
                "Gera um gráfico PNG a partir de um resultado de `run_query` (padrão: o último). "
                "Passe `query_id` para plotar uma consulta anterior específica; "
                "informe apenas nomes de colunas desse resultado; nenhum código é executado."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(CHART_KINDS)},
                    "x": {"type": "string", "description": "Coluna do eixo X (categorias)."},
                    "y": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Uma ou mais colunas numéricas do eixo Y.",
                    },
                    "title": {"type": "string"},
                    "series": {
                        "type": "string",
                        "description": "Coluna opcional que separa séries (exige 1 coluna em y).",
                    },
                    "query_id": {
                        "type": "integer",
                        "description": (
                            "ID numérico opcional retornado por `run_query` "
                            "(omita para usar o resultado mais recente)."
                        ),
                    },
                },
                "required": ["kind", "x", "y"],
            },
        ),
    ]


class ToolRouter:
    """Executa chamadas de ferramenta garantindo que `run_query` passe sempre pelo core."""

    def __init__(self, catalog: Catalog, executor: DuckDBExecutor) -> None:
        self.catalog = catalog
        self.executor = executor
        self.last_query_result: QueryResult | None = None
        self.query_results: dict[int, QueryResult] = {}
        self._chart_signatures: set[tuple[int, str, str, tuple[str, ...], str | None]] = set()
        self.sql_attempts: list[dict[str, Any]] = []
        self.charts: list[ChartImage] = []

    def dispatch(self, call: ToolCall) -> dict[str, Any]:
        """Valida nome e argumentos da ferramenta e retorna um payload JSON estruturado."""
        if not isinstance(call.arguments, dict):
            return {
                "ok": False,
                "error_code": "INVALID_ARGUMENTS",
                "error": "Argumentos devem ser JSON objeto.",
            }

        if call.name == "make_chart":
            chart_args = dict(call.arguments)
            raw_qid = chart_args.pop("query_id", None)
            if raw_qid is None:
                if self.query_results:
                    resolved_qid = max(self.query_results)
                    target_result: QueryResult | None = self.query_results[resolved_qid]
                else:
                    resolved_qid = 0
                    target_result = self.last_query_result
            else:
                if isinstance(raw_qid, bool) or not isinstance(raw_qid, int):
                    return {
                        "ok": False,
                        "error_code": "INVALID_ARGUMENTS",
                        "error": "`query_id` deve ser um número inteiro retornado por `run_query`.",
                    }
                if raw_qid not in self.query_results:
                    return {
                        "ok": False,
                        "error_code": "CHART_ERROR",
                        "error": (
                            f"`query_id={raw_qid}` não encontrado. "
                            f"IDs disponíveis: {sorted(self.query_results)}."
                        ),
                    }
                resolved_qid = raw_qid
                target_result = self.query_results[resolved_qid]

            try:
                chart_spec = parse_chart_spec(chart_args)
            except ChartError as exc:
                return {"ok": False, "error_code": "CHART_ERROR", "error": str(exc)}

            sig = (resolved_qid, chart_spec.kind, chart_spec.x, chart_spec.y, chart_spec.series)
            if resolved_qid > 0 and sig in self._chart_signatures:
                return {
                    "ok": False,
                    "error_code": "CHART_ERROR",
                    "error": (
                        f"Já existe um gráfico '{chart_spec.kind}' com as mesmas colunas "
                        f"(x={chart_spec.x!r}, y={list(chart_spec.y)}, series={chart_spec.series!r}) "
                        f"gerado para query_id={resolved_qid}. "
                        f"Para evitar gráficos duplicados com os mesmos dados, informe outro `query_id` "
                        f"(disponíveis: {sorted(self.query_results)}) ou execute um novo `run_query` antes."
                    ),
                }

            try:
                png = render_chart_png(target_result, chart_spec)
            except ChartError as exc:
                return {"ok": False, "error_code": "CHART_ERROR", "error": str(exc)}
            if resolved_qid > 0:
                self._chart_signatures.add(sig)
            self.charts.append(ChartImage(png, chart_spec))
            return {
                "ok": True,
                "chart_id": len(self.charts),
                "query_id": resolved_qid,
                "kind": chart_spec.kind,
                "x": chart_spec.x,
                "y": list(chart_spec.y),
                "note": "Gráfico gerado e anexado à resposta; descreva-o na conclusão.",
            }

        if call.name == "get_guidelines":
            if call.arguments:
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": "`get_guidelines` não aceita argumentos.",
                }
            return {"ok": True, "guidelines": get_methodological_guidelines(self.catalog)}

        if call.name == "get_catalog":
            unknown_keys = set(call.arguments.keys()) - {"table_name"}
            if unknown_keys:
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": f"Argumentos desconhecidos em get_catalog: {sorted(unknown_keys)}.",
                }
            tname = call.arguments.get("table_name")
            if tname is None:
                return {"ok": True, "catalog_summary": self.catalog.to_compact_summary()}
            if not isinstance(tname, str) or not tname.strip():
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": "`table_name` deve ser uma string não vazia.",
                }
            t_key = tname.strip()
            if t_key not in self.catalog.tables:
                return {
                    "ok": False,
                    "error_code": "TABLE_NOT_FOUND",
                    "error": f"Tabela '{t_key}' não existe no catálogo.",
                    "available_tables": sorted(self.catalog.allowed_tables),
                }
            spec = self.catalog.tables[t_key]
            return {
                "ok": True,
                "table": {
                    "name": spec.name,
                    "layer": spec.layer,
                    "grain": spec.grain,
                    "primary_key": list(spec.primary_key),
                    "description": spec.description,
                    "limitations": list(spec.limitations),
                    "columns": [f"{c.name} ({c.dtype}): {c.description}" for c in spec.columns],
                },
            }

        if call.name == "run_query":
            unknown_keys = set(call.arguments.keys()) - {"sql"}
            if unknown_keys or "sql" not in call.arguments:
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": "`run_query` exige exatamente o parâmetro `sql`.",
                }
            raw_sql = call.arguments["sql"]
            if not isinstance(raw_sql, str) or not raw_sql.strip():
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": "`sql` deve ser uma string SQL não vazia.",
                }

            try:
                validated = self.executor.validator.validate(raw_sql)
            except SQLValidationError as exc:
                self.sql_attempts.append(
                    {"sql": raw_sql, "ok": False, "stage": "validation", "error_code": exc.code}
                )
                return {
                    "ok": False,
                    "error_code": exc.code,
                    "error": exc.message,
                    "blocked": exc.code
                    in {
                        "FORBIDDEN_STATEMENT",
                        "FORBIDDEN_NODE",
                        "FORBIDDEN_FUNCTION",
                        "MULTI_STATEMENT",
                    },
                }

            try:
                result = self.executor.execute(validated)
            except ExecutionError as exc:
                self.sql_attempts.append(
                    {
                        "sql": validated.sql,
                        "ok": False,
                        "stage": "execution",
                        "error_code": exc.code,
                    }
                )
                return {
                    "ok": False,
                    "error_code": exc.code,
                    "error": exc.message,
                    "executed_sql": validated.sql,
                }

            query_id = len(self.query_results) + 1
            self.query_results[query_id] = result
            self.last_query_result = result
            self.sql_attempts.append(
                {
                    "query_id": query_id,
                    "sql": result.executed_sql,
                    "ok": True,
                    "rows": result.row_count,
                }
            )
            return {
                "ok": True,
                "query_id": query_id,
                "executed_sql": result.executed_sql,
                "columns": list(result.columns),
                "row_count": result.row_count,
                "truncated": result.truncated,
                "truncation_reason": result.truncation_reason,
                "elapsed_ms": result.elapsed_ms,
                "rows": result.to_dicts()[:25],
            }

        return {
            "ok": False,
            "error_code": "UNKNOWN_TOOL",
            "error": f"Ferramenta desconhecida: '{call.name}'.",
        }

    @staticmethod
    def serialize_tool_result(payload: dict[str, Any]) -> str:
        """Serializa o retorno da ferramenta em JSON compacto."""
        return json.dumps(payload, default=str, ensure_ascii=False)


def build_langchain_tools(router: ToolRouter) -> list[BaseTool]:
    """Cria as ferramentas LangChain (`@tool`) ligadas com segurança ao `ToolRouter`.

    O que acontece internamente no LangChain:
    - O decorador `@tool` lê a assinatura tipada e a docstring de cada função para
      gerar o esquema JSON entregue em `chat_model.bind_tools(...)`.
    - O decorador `@traceable` registra latência, SQL e erros no LangSmith quando ativo.
    """

    @tool
    @traceable(name="tsze.tool.get_guidelines", run_type="tool")
    def get_guidelines() -> str:
        """Retorna diretrizes metodológicas, limites de uso e política Zero PII do TSE 2026."""
        return ToolRouter.serialize_tool_result(router.dispatch(ToolCall("lc_g", "get_guidelines")))

    @tool
    @traceable(name="tsze.tool.get_catalog", run_type="tool")
    def get_catalog(table_name: str | None = None) -> str:
        """Consulta o catálogo autorizado; passe `table_name` para detalhes ou omita para resumo."""
        args = {"table_name": table_name} if table_name is not None else {}
        return ToolRouter.serialize_tool_result(
            router.dispatch(ToolCall("lc_c", "get_catalog", args))
        )

    @tool
    @traceable(name="tsze.duckdb.run_query", run_type="tool")
    def run_query(sql: str) -> str:
        """Valida via AST SQLGlot e executa uma única consulta SELECT/WITH read-only no DuckDB.

        Retorna um `query_id` numérico que pode ser passado depois para `make_chart`.
        """
        return ToolRouter.serialize_tool_result(
            router.dispatch(ToolCall("lc_q", "run_query", {"sql": sql}))
        )

    @tool
    @traceable(name="tsze.chart.make_chart", run_type="tool")
    def make_chart(
        kind: str,
        x: str,
        y: list[str] | str,
        title: str = "",
        series: str | None = None,
        query_id: int | None = None,
    ) -> str:
        """Gera gráfico (bar|barh|line|hist|scatter|stacked_area|stacked_bar) de um run_query.

        Passe `query_id` para escolher um resultado específico de `run_query` (padrão: o último).
        Use `y` com 1+ colunas numéricas (para barras/áreas empilhadas ou agrupadas, passe 2+ colunas
        em `y` e deixe `series` vazio; use `series` apenas quando houver 1 única coluna de agrupamento em `str`).
        """
        args: dict[str, Any] = {"kind": kind, "x": x, "y": y, "title": title}
        if series:
            args["series"] = series
        if query_id is not None:
            args["query_id"] = query_id
        payload = router.dispatch(ToolCall("lc_m", "make_chart", args))
        return ToolRouter.serialize_tool_result(payload)

    return [get_guidelines, get_catalog, run_query, make_chart]
