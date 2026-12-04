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
from tsze.agent.interactive_charts import (
    INTERACTIVE_CHART_KINDS,
    InteractiveChart,
    parse_interactive_chart_spec,
    render_interactive_chart,
)
from tsze.agent.tracing import traceable
from tsze.catalog.models import Catalog
from tsze.execution.duckdb_executor import DuckDBExecutor
from tsze.execution.models import ExecutionError, QueryResult
from tsze.guidelines.methodology import get_methodological_guidelines
from tsze.llm.protocol import ToolCall, ToolDefinition
from tsze.skills.loader import SkillRegistry, load_default_skill_registry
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
            name="load_skill",
            description=(
                "Carrega sob demanda as instruções completas de uma skill disponível "
                "(ex.: `ztd-charts`, `brazil-electoral-visuals`)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "skill_name": {
                        "type": "string",
                        "description": "Nome exato da skill listada no índice do prompt.",
                    }
                },
                "required": ["skill_name"],
            },
        ),
        ToolDefinition(
            name="run_query",
            description=(
                "Valida via AST e executa uma única consulta SELECT/WITH read-only "
                "no DuckDB sobre as views autorizadas. Retorna um `query_id` numérico "
                "que pode ser referenciado depois em `make_chart` ou `make_interactive_chart`."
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
                "Gera um gráfico PNG estático a partir de um resultado de `run_query` "
                "(padrão: o último). Passe `query_id` para plotar uma consulta anterior específica."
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
        ToolDefinition(
            name="make_interactive_chart",
            description=(
                "Gera um gráfico INTERATIVO (`brazil_map` para mapa das 27 UFs ou qualquer tipo "
                "`ztd-charts` em React) a partir de um resultado de `run_query`."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(INTERACTIVE_CHART_KINDS)},
                    "x": {"type": "string", "description": "Coluna do eixo X, UF ou categoria."},
                    "y": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Uma ou mais colunas numéricas do eixo Y.",
                    },
                    "title": {"type": "string"},
                    "subtitle": {"type": "string"},
                    "takeaway": {
                        "type": "string",
                        "description": "Frase curta destacando o principal achado numérico.",
                    },
                    "series": {"type": "string"},
                    "facet_by": {"type": "string"},
                    "highlight": {"type": "string"},
                    "stack": {"type": "string"},
                    "query_id": {"type": "integer"},
                },
                "required": ["kind", "x", "y"],
            },
        ),
    ]


class ToolRouter:
    """Executa chamadas de ferramenta garantindo que `run_query` passe sempre pelo core."""

    def __init__(
        self,
        catalog: Catalog,
        executor: DuckDBExecutor,
        *,
        skill_registry: SkillRegistry | None = None,
        initial_query_results: dict[int, QueryResult] | None = None,
        initial_loaded_skills: list[str] | None = None,
    ) -> None:
        self.catalog = catalog
        self.executor = executor
        self.skill_registry = (
            skill_registry if skill_registry is not None else load_default_skill_registry()
        )
        self.query_results: dict[int, QueryResult] = dict(initial_query_results or {})
        self.last_query_result: QueryResult | None = (
            self.query_results[max(self.query_results)] if self.query_results else None
        )
        self._chart_signatures: set[tuple[str, int, str, str, tuple[str, ...], str | None]] = set()
        self.sql_attempts: list[dict[str, Any]] = []
        self.charts: list[ChartImage] = []
        self.interactive_charts: list[InteractiveChart] = []
        self.loaded_skills: list[str] = list(initial_loaded_skills or [])

    def _resolve_query_result(
        self, raw_qid: Any
    ) -> tuple[int, QueryResult | None, dict[str, Any] | None]:
        if raw_qid is None:
            if self.query_results:
                qid = max(self.query_results)
                return qid, self.query_results[qid], None
            return 0, self.last_query_result, None
        if isinstance(raw_qid, bool) or not isinstance(raw_qid, int):
            return (
                0,
                None,
                {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": "`query_id` deve ser um número inteiro retornado por `run_query`.",
                },
            )
        if raw_qid not in self.query_results:
            return (
                0,
                None,
                {
                    "ok": False,
                    "error_code": "CHART_ERROR",
                    "error": (
                        f"`query_id={raw_qid}` não encontrado. "
                        f"IDs disponíveis: {sorted(self.query_results)}."
                    ),
                },
            )
        return raw_qid, self.query_results[raw_qid], None

    def dispatch(self, call: ToolCall) -> dict[str, Any]:
        """Valida nome e argumentos da ferramenta e retorna um payload JSON estruturado."""
        if not isinstance(call.arguments, dict):
            return {
                "ok": False,
                "error_code": "INVALID_ARGUMENTS",
                "error": "Argumentos devem ser JSON objeto.",
            }

        if call.name == "load_skill":
            unknown_keys = set(call.arguments.keys()) - {"skill_name"}
            if unknown_keys or "skill_name" not in call.arguments:
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": "`load_skill` exige exatamente o parâmetro `skill_name`.",
                }
            sname = call.arguments["skill_name"]
            if not isinstance(sname, str) or not sname.strip():
                return {
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS",
                    "error": "`skill_name` deve ser uma string não vazia.",
                }
            doc = self.skill_registry.get(sname)
            if doc is None:
                return {
                    "ok": False,
                    "error_code": "SKILL_NOT_FOUND",
                    "error": f"Skill '{sname}' não encontrada.",
                    "available_skills": list(self.skill_registry.names),
                }
            if doc.meta.name not in self.loaded_skills:
                self.loaded_skills.append(doc.meta.name)
            return {
                "ok": True,
                "skill_name": doc.meta.name,
                "description": doc.meta.description,
                "instructions": doc.body,
            }

        if call.name == "make_chart":
            chart_args = dict(call.arguments)
            resolved_qid, target_result, err = self._resolve_query_result(
                chart_args.pop("query_id", None)
            )
            if err is not None:
                return err

            try:
                chart_spec = parse_chart_spec(chart_args)
            except ChartError as exc:
                return {"ok": False, "error_code": "CHART_ERROR", "error": str(exc)}

            sig = ("png", resolved_qid, chart_spec.kind, chart_spec.x, chart_spec.y, chart_spec.series)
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

        if call.name == "make_interactive_chart":
            chart_args = dict(call.arguments)
            resolved_qid, target_result, err = self._resolve_query_result(
                chart_args.pop("query_id", None)
            )
            if err is not None:
                return err

            try:
                ispec = parse_interactive_chart_spec(chart_args)
            except ChartError as exc:
                return {"ok": False, "error_code": "CHART_ERROR", "error": str(exc)}

            sig = ("interactive", resolved_qid, ispec.kind, ispec.x, ispec.y, ispec.series)
            if resolved_qid > 0 and sig in self._chart_signatures:
                return {
                    "ok": False,
                    "error_code": "CHART_ERROR",
                    "error": (
                        f"Já existe um gráfico interativo '{ispec.kind}' com as mesmas colunas "
                        f"para query_id={resolved_qid}. Informe outro `query_id` "
                        f"(disponíveis: {sorted(self.query_results)}) ou execute um novo `run_query`."
                    ),
                }

            try:
                ichart = render_interactive_chart(target_result, ispec, query_id=resolved_qid)
            except ChartError as exc:
                return {"ok": False, "error_code": "CHART_ERROR", "error": str(exc)}
            if resolved_qid > 0:
                self._chart_signatures.add(sig)
            self.interactive_charts.append(ichart)
            return {
                "ok": True,
                "interactive_chart_id": len(self.interactive_charts),
                "query_id": resolved_qid,
                "kind": ispec.kind,
                "x": ispec.x,
                "y": list(ispec.y),
                "entity_type": ichart.entity_type,
                "note": (
                    "Gráfico interativo anexado à resposta. Escreva uma conclusão curta e objetiva "
                    "destacando os números-chave para o usuário explorar no gráfico."
                ),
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

            query_id = max(self.query_results, default=0) + 1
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
            preview_limit = 35
            preview_rows = result.to_dicts()[:preview_limit]
            payload: dict[str, Any] = {
                "ok": True,
                "query_id": query_id,
                "executed_sql": result.executed_sql,
                "columns": list(result.columns),
                "row_count": result.row_count,
                "rows_shown": len(preview_rows),
                "truncated": result.truncated,
                "truncation_reason": result.truncation_reason,
                "elapsed_ms": result.elapsed_ms,
                "rows": preview_rows,
            }
            if result.row_count > len(preview_rows):
                payload["preview_note"] = (
                    f"Exibindo apenas as primeiras {len(preview_rows)} de {result.row_count} linhas; "
                    "`make_interactive_chart` e `make_chart` recebem todas as linhas do `query_id`."
                )
            return payload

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
    """Cria as ferramentas LangChain (`@tool`) ligadas com segurança ao `ToolRouter`."""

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
    @traceable(name="tsze.tool.load_skill", run_type="tool")
    def load_skill(skill_name: str) -> str:
        """Carrega sob demanda as instruções completas de uma skill (ex.: `ztd-charts`)."""
        return ToolRouter.serialize_tool_result(
            router.dispatch(ToolCall("lc_s", "load_skill", {"skill_name": skill_name}))
        )

    @tool
    @traceable(name="tsze.duckdb.run_query", run_type="tool")
    def run_query(sql: str) -> str:
        """Valida via AST SQLGlot e executa uma única consulta SELECT/WITH read-only no DuckDB.

        Retorna um `query_id` numérico que pode ser passado depois para `make_chart`
        ou `make_interactive_chart`.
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
        """Gera gráfico PNG estático (bar|barh|line|hist|scatter|stacked_area|stacked_bar).

        Passe `query_id` para escolher um resultado específico de `run_query` (padrão: o último).
        """
        args: dict[str, Any] = {"kind": kind, "x": x, "y": y, "title": title}
        if series:
            args["series"] = series
        if query_id is not None:
            args["query_id"] = query_id
        payload = router.dispatch(ToolCall("lc_m", "make_chart", args))
        return ToolRouter.serialize_tool_result(payload)

    @tool
    @traceable(name="tsze.chart.make_interactive_chart", run_type="tool")
    def make_interactive_chart(
        kind: str,
        x: str,
        y: list[str] | str,
        title: str = "",
        subtitle: str = "",
        takeaway: str = "",
        series: str | None = None,
        facet_by: str | None = None,
        highlight: str | None = None,
        stack: str | None = None,
        query_id: int | None = None,
    ) -> str:
        """Gera gráfico INTERATIVO (`brazil_map` ou qualquer tipo `ztd-charts` em React).

        Carregue a skill `ztd-charts` com `load_skill("ztd-charts")` para escolher o melhor
        `kind` para cada pergunta. Passe `query_id` quando houver múltiplas consultas.
        """
        args: dict[str, Any] = {
            "kind": kind,
            "x": x,
            "y": y,
            "title": title,
            "subtitle": subtitle,
            "takeaway": takeaway,
        }
        if series:
            args["series"] = series
        if facet_by:
            args["facet_by"] = facet_by
        if highlight:
            args["highlight"] = highlight
        if stack:
            args["stack"] = stack
        if query_id is not None:
            args["query_id"] = query_id
        payload = router.dispatch(ToolCall("lc_mi", "make_interactive_chart", args))
        return ToolRouter.serialize_tool_result(payload)

    return [get_guidelines, get_catalog, load_skill, run_query, make_chart, make_interactive_chart]
