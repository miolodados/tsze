"""Orquestração do agente TS-Zé sobre LangGraph + LangChain + LangSmith (Phase 4 — #5)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tsze.agent.charts import (
    ChartError,
    ChartImage,
    auto_chart_spec,
    render_chart_png,
)
from tsze.agent.compaction import SessionCache, build_continuation_context
from tsze.agent.graph import build_tsze_graph, describe_graph_ascii
from tsze.agent.interactive_charts import InteractiveChart
from tsze.agent.prompts import PROMPT_VERSION, build_system_prompt
from tsze.agent.render import render_answer_html
from tsze.agent.tools import ToolRouter
from tsze.agent.tracing import traceable
from tsze.catalog.models import Catalog
from tsze.execution.duckdb_executor import DuckDBExecutor
from tsze.execution.models import QueryResult
from tsze.guidelines.methodology import GUIDELINES_VERSION, METHODOLOGICAL_RULES
from tsze.llm.chat_model import ProviderChatModelAdapter, extract_visible_text
from tsze.llm.protocol import LLMProvider
from tsze.skills.loader import SkillRegistry, load_default_skill_registry


class AnswerStatus(StrEnum):
    """Estado final auditável da resposta produzida pelo agente."""

    ANSWERED = "ANSWERED"
    ABSTAINED = "ABSTAINED"
    BLOCKED = "BLOCKED"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Limites rígidos de segurança e custo aplicados pelo grafo LangGraph."""

    max_iterations: int = 10
    max_tool_calls: int = 14
    max_sql_repairs: int = 3
    max_duration_seconds: float = 900.0
    retry_budget_seconds: float = 600.0
    max_total_tokens: int = 250_000
    temperature: float = 0.0
    max_output_tokens: int = 4096
    prefer_interactive_charts: bool = False
    enable_skills: bool = True
    auto_compact_context: bool = True


@dataclass(frozen=True, slots=True)
class AgentAnswer:
    """Resposta transparente, reproduzível e autossuficiente retornada ao usuário."""

    question: str
    status: AnswerStatus
    conclusion: str
    executed_sql: str | None
    result: QueryResult | None
    dataset_handle: str
    dataset_version: str
    schema_version: str
    granularity: str
    methodology: str
    limitations: tuple[str, ...]
    prompt_version: str
    provider_name: str
    model_name: str
    iterations_used: int
    tool_calls_used: int
    elapsed_ms: float
    total_tokens: int
    trace: tuple[dict[str, object], ...] = field(default_factory=tuple)
    executed_sqls: tuple[str, ...] = field(default_factory=tuple)
    thoughts: tuple[str, ...] = field(default_factory=tuple)
    charts: tuple[ChartImage, ...] = field(default_factory=tuple)
    interactive_charts: tuple[InteractiveChart, ...] = field(default_factory=tuple)
    loaded_skills: tuple[str, ...] = field(default_factory=tuple)
    continued_from_turn: int = 0

    def plot(self, kind: str = "bar", title: str = "") -> ChartImage:
        """Gera um gráfico direto do resultado (x = 1ª coluna, y = colunas numéricas)."""
        if self.result is None:
            raise ChartError("Esta resposta não tem resultado SQL para plotar.")
        spec = auto_chart_spec(self.result, kind=kind, title=title)
        return ChartImage(render_chart_png(self.result, spec), spec)

    def to_html(self, *, show_thoughts: bool = True, show_tool_calls: bool = True) -> str:
        """Renderiza a resposta em HTML rico com pensamento e ferramentas retráteis."""
        return render_answer_html(
            self,
            show_thoughts=show_thoughts,
            show_tool_calls=show_tool_calls,
        )

    def _repr_html_(self) -> str:
        """Permite renderização automática via `display(agent.ask(...))` em notebooks."""
        return self.to_html()

    def to_markdown(self) -> str:
        """Renderiza a resposta completa com SQL exato, tabela e transparência metodológica."""
        lines = [
            f"### Resposta TS-Zé (`{self.status.value}`)",
            "",
            f"**Pergunta:** {self.question}",
            "",
            "**Conclusão:**",
            self.conclusion,
            "",
        ]
        if self.result is not None:
            lines.extend(["**Resultado da Consulta Final:**", "", self.result.to_markdown(), ""])
        if len(self.executed_sqls) > 1:
            lines.append(
                f"**Consultas SQL Executadas em Múltiplos Passos ({len(self.executed_sqls)}):**"
            )
            for idx, sql in enumerate(self.executed_sqls, start=1):
                lines.extend([f"*Passo SQL {idx}:*", "```sql", sql, "```"])
            lines.append("")
        elif self.executed_sql:
            lines.extend(
                [
                    "**SQL Efetivamente Executado (capturado do executor):**",
                    "```sql",
                    self.executed_sql,
                    "```",
                    "",
                ]
            )
        lines.extend(
            [
                "**Proveniencia & Metodologia:**",
                (
                    f"- Dataset: `{self.dataset_handle}` "
                    f"(versão `{self.dataset_version}`, esquema `{self.schema_version}`)"
                ),
                (
                    "- Fonte primária: Tribunal Superior Eleitoral (TSE) — "
                    "Dados Abertos (`redistribution_allowed: true`)"
                ),
                f"- Granularidade: {self.granularity}",
                f"- Metodologia: {self.methodology}",
                (
                    f"- Execução: provedor `{self.provider_name}` (`{self.model_name}`), "
                    f"prompt `v{self.prompt_version}`, {self.iterations_used} iterações, "
                    f"{self.tool_calls_used} chamadas de ferramenta, {self.elapsed_ms:.1f} ms."
                ),
                "- Limitações e avisos:",
            ]
        )
        for lim in self.limitations:
            lines.append(f"  - {lim}")
        return "\n".join(lines)


def _infer_granularity(catalog: Catalog, result: QueryResult | None, sql: str | None) -> str:
    if result is not None and sql:
        matched = [
            f"{name} ({tbl.grain})" for name, tbl in catalog.tables.items() if name in sql.lower()
        ]
        if matched:
            return "; ".join(matched)
    return "Consulta não materializada em tabela (abstenção ou bloqueio preventivo)."


class TSZeAgent:
    """Agente analítico TS-Zé orquestrado em LangGraph (`agent_node <-> tools_node`).

    Aceita tanto um modelo nativo LangChain (`chat_model=create_chat_model(...)`)
    quanto qualquer implementação do protocolo `LLMProvider` (`provider=MockLLMProvider(...)`).
    """

    def __init__(
        self,
        catalog: Catalog,
        executor: DuckDBExecutor,
        provider: LLMProvider | None = None,
        *,
        chat_model: BaseChatModel | None = None,
        config: AgentConfig | None = None,
        skill_registry: SkillRegistry | None = None,
    ) -> None:
        self.executor = executor
        self.catalog = executor.catalog
        self.config = config or AgentConfig()
        self.skill_registry: SkillRegistry | None = (
            skill_registry
            if skill_registry is not None
            else (load_default_skill_registry() if self.config.enable_skills else None)
        )
        self._server_proc: Any = None
        self._session = SessionCache()
        if chat_model is not None:
            self.chat_model = chat_model
            self._provider_name = (
                "langchain-google-genai"
                if "google" in type(chat_model).__name__.lower()
                else type(chat_model).__name__
            )
            self._model_name = str(getattr(chat_model, "model", None) or chat_model._llm_type)
        elif provider is not None:
            self.chat_model = ProviderChatModelAdapter(
                provider=provider,
                default_temperature=self.config.temperature,
                default_max_output_tokens=self.config.max_output_tokens,
            )
            self._provider_name = provider.provider_name
            self._model_name = provider.model_name
        else:
            raise ValueError("Informe `chat_model` (LangChain) ou `provider` (`LLMProvider`).")

    def describe_graph_ascii(self) -> str:
        """Retorna o diagrama ASCII gerado diretamente do grafo LangGraph compilado."""
        dummy_router = ToolRouter(self.catalog, self.executor, skill_registry=self.skill_registry)
        graph = build_tsze_graph(
            self.chat_model,
            dummy_router,
            max_iterations=self.config.max_iterations,
            max_tool_calls=self.config.max_tool_calls,
            max_sql_repairs=self.config.max_sql_repairs,
            max_duration_seconds=self.config.max_duration_seconds,
            max_total_tokens=self.config.max_total_tokens,
            start_time=time.monotonic(),
        )
        return describe_graph_ascii(graph)

    def _build_answer(
        self,
        *,
        question: str,
        status: AnswerStatus,
        conclusion: str,
        router: ToolRouter,
        iterations: int,
        tool_calls_used: int,
        total_tokens: int,
        t0: float,
        trace: list[dict[str, object]],
        thoughts: list[str] | None = None,
        continued_from_turn: int = 0,
    ) -> AgentAnswer:
        res = router.last_query_result
        executed_sql = res.executed_sql if res is not None else None
        executed_sqls = tuple(
            str(att["sql"]) for att in router.sql_attempts if att.get("ok") and att.get("sql")
        )
        extra_lims: list[str] = [METHODOLOGICAL_RULES[0], METHODOLOGICAL_RULES[4]]
        if res is not None and res.truncated and res.truncation_reason:
            extra_lims.append(f"Resultado truncado: {res.truncation_reason}.")
        return AgentAnswer(
            question=question,
            status=status,
            conclusion=conclusion,
            executed_sql=executed_sql,
            executed_sqls=executed_sqls,
            result=res,
            dataset_handle=self.catalog.dataset_handle,
            dataset_version=self.catalog.dataset_version,
            schema_version=self.catalog.schema_version,
            granularity=_infer_granularity(self.catalog, res, executed_sql),
            methodology=(
                f"LangGraph StateGraph + LangChain Tools + SQLGlot AST + DuckDB read-only "
                f"(diretrizes v{GUIDELINES_VERSION}, catálogo v{self.catalog.schema_version})."
            ),
            limitations=tuple(extra_lims),
            prompt_version=PROMPT_VERSION,
            provider_name=self._provider_name,
            model_name=self._model_name,
            iterations_used=iterations,
            tool_calls_used=tool_calls_used,
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
            total_tokens=total_tokens,
            trace=tuple(trace),
            thoughts=tuple(thoughts or ()),
            charts=tuple(router.charts),
            interactive_charts=tuple(router.interactive_charts),
            loaded_skills=tuple(router.loaded_skills),
            continued_from_turn=continued_from_turn,
        )

    @traceable(name="tsze.agent.ask", run_type="chain")
    def close(self) -> None:
        """Encerra com segurança a conexão DuckDB e eventual servidor local iniciado pelo bootstrap."""
        try:
            self.executor.close()
        except Exception:
            pass
        if self._server_proc is not None:
            try:
                self._server_proc.terminate()
            except Exception:
                pass
            self._server_proc = None

    def reset(self) -> None:
        """Limpa o cache local de sessão usado por `tsze.continua(...)`."""
        self._session.clear()

    def pergunta(self, question: str) -> AgentAnswer:
        """Inicia uma nova pergunta isolada (reseta a sessão anterior e salva o snapshot)."""
        return self.ask(question)

    def continua(self, question: str) -> AgentAnswer:
        """Continua a conversa a partir do cache da última pergunta e seus `query_id`s."""
        return self._run_turn(question, use_session=True)

    continue_conversation = continua

    def ask(self, question: str) -> AgentAnswer:
        """Executa uma nova pergunta em português (stateless, atualizando o cache local)."""
        return self._run_turn(question, use_session=False)

    def _run_turn(self, question: str, *, use_session: bool) -> AgentAnswer:
        """Executa um turno no grafo LangGraph, opcionalmente herdando `self._session`."""
        t0 = time.monotonic()
        if not use_session:
            self._session.clear()

        continued_from = len(self._session.turns) if use_session else 0
        router = ToolRouter(
            self.catalog,
            self.executor,
            skill_registry=self.skill_registry,
            initial_query_results=self._session.query_results if use_session else None,
            initial_loaded_skills=self._session.loaded_skills if use_session else None,
        )

        if not isinstance(question, str) or not question.strip():
            return self._build_answer(
                question=str(question),
                status=AnswerStatus.ABSTAINED,
                conclusion="Pergunta vazia. Informe uma dúvida sobre as Eleições 2026.",
                router=router,
                iterations=0,
                tool_calls_used=0,
                total_tokens=0,
                t0=t0,
                trace=[],
                continued_from_turn=continued_from,
            )

        graph = build_tsze_graph(
            self.chat_model,
            router,
            max_iterations=self.config.max_iterations,
            max_tool_calls=self.config.max_tool_calls,
            max_sql_repairs=self.config.max_sql_repairs,
            max_duration_seconds=self.config.max_duration_seconds,
            retry_budget_seconds=self.config.retry_budget_seconds,
            max_total_tokens=self.config.max_total_tokens,
            auto_compact_context=self.config.auto_compact_context,
            start_time=t0,
        )

        system_prompt = build_system_prompt(
            self.catalog,
            skill_registry=self.skill_registry,
            prefer_interactive_charts=self.config.prefer_interactive_charts,
        )

        init_messages: list[Any] = [SystemMessage(content=system_prompt)]
        if use_session and self._session.turns:
            cont_block = build_continuation_context(self._session)
            if cont_block:
                init_messages.append(SystemMessage(content=cont_block))
        init_messages.append(HumanMessage(content=question.strip()))

        initial_state = {
            "messages": init_messages,
            "iterations": 0,
            "tool_calls_used": 0,
            "sql_failures": 0,
            "blocked_hits": 0,
            "total_tokens": 0,
            "seen_signatures": [],
            "stop_status": None,
            "stop_reason": None,
            "trace": [],
            "thoughts": [],
        }

        final_state = graph.invoke(
            initial_state,
            config={
                "recursion_limit": (self.config.max_iterations * 2) + 4,
                "metadata": {"prompt_version": PROMPT_VERSION, "model": self._model_name},
            },
        )

        iterations = int(final_state.get("iterations") or 0)
        tool_calls_used = int(final_state.get("tool_calls_used") or 0)
        total_tokens = int(final_state.get("total_tokens") or 0)
        blocked_hits = int(final_state.get("blocked_hits") or 0)
        trace = list(final_state.get("trace") or [])
        thoughts = [str(t) for t in (final_state.get("thoughts") or [])]
        stop_status = final_state.get("stop_status")
        stop_reason = final_state.get("stop_reason")

        if stop_status is not None:
            return self._build_answer(
                question=question,
                status=AnswerStatus(str(stop_status)),
                conclusion=str(stop_reason or "Execução interrompida pela política do agente."),
                router=router,
                iterations=iterations,
                tool_calls_used=tool_calls_used,
                total_tokens=total_tokens,
                t0=t0,
                trace=trace,
                thoughts=thoughts,
            )

        last_msg = final_state["messages"][-1]
        text = extract_visible_text(last_msg.content) if isinstance(last_msg, AIMessage) else ""
        if blocked_hits > 0 and router.last_query_result is None:
            status = AnswerStatus.BLOCKED
        elif router.last_query_result is None:
            status = AnswerStatus.ABSTAINED
        else:
            status = AnswerStatus.ANSWERED

        answer = self._build_answer(
            question=question,
            status=status,
            conclusion=text or "Nenhuma conclusão textual fornecida pelo modelo.",
            router=router,
            iterations=iterations,
            tool_calls_used=tool_calls_used,
            total_tokens=total_tokens,
            t0=t0,
            trace=trace,
            thoughts=thoughts,
            continued_from_turn=continued_from,
        )
        self._session.record_turn(
            question=question,
            conclusion=answer.conclusion,
            status=answer.status.value,
            executed_sqls=answer.executed_sqls,
            query_results=router.query_results,
            loaded_skills=router.loaded_skills,
        )
        return answer
