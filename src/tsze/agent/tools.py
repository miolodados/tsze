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
    """Declaração canônica das 3 ferramentas autorizadas ao agente."""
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
                "no DuckDB sobre as views autorizadas."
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
                "Gera um gráfico PNG a partir do ÚLTIMO resultado de `run_query`. "
                "Informe apenas nomes de colunas desse resultado; nenhum código é executado."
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
            try:
                chart_spec = parse_chart_spec(call.arguments)
                png = render_chart_png(self.last_query_result, chart_spec)
            except ChartError as exc:
                return {"ok": False, "error_code": "CHART_ERROR", "error": str(exc)}
            self.charts.append(ChartImage(png, chart_spec))
            return {
                "ok": True,
                "chart_id": len(self.charts),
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

            self.last_query_result = result
            self.sql_attempts.append(
                {"sql": result.executed_sql, "ok": True, "rows": result.row_count}
            )
            return {
                "ok": True,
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
    """Cria as 3 ferramentas LangChain (`@tool`) ligadas com segurança ao `ToolRouter`.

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
        """Valida via AST SQLGlot e executa uma única consulta SELECT/WITH read-only no DuckDB."""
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
    ) -> str:
        """Gera gráfico (bar|barh|line|hist|scatter) do último run_query.

        Use `y` com 1+ colunas numéricas (para barras agrupadas, passe 2+ colunas em `y` e deixe
        `series` vazio; use `series` apenas quando houver 1 única coluna de agrupamento em `str`).
        """
        args: dict[str, Any] = {"kind": kind, "x": x, "y": y, "title": title}
        if series:
            args["series"] = series
        payload = router.dispatch(ToolCall("lc_m", "make_chart", args))
        return ToolRouter.serialize_tool_result(payload)

    return [get_guidelines, get_catalog, run_query, make_chart]
