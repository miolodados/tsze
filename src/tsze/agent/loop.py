"""Loop principal do agente TS-Zé com limites estritos e respostas reproduzíveis (Phase 4 — #5)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import StrEnum

from tsze.agent.prompts import PROMPT_VERSION, build_system_prompt
from tsze.agent.tools import ToolRouter, get_agent_tool_definitions
from tsze.catalog.models import Catalog
from tsze.execution.duckdb_executor import DuckDBExecutor
from tsze.execution.models import QueryResult
from tsze.guidelines.methodology import GUIDELINES_VERSION, METHODOLOGICAL_RULES
from tsze.llm.protocol import FinishReason, LLMError, LLMProvider, Message


class AnswerStatus(StrEnum):
    """Estado final auditável da resposta produzida pelo agente."""

    ANSWERED = "ANSWERED"
    ABSTAINED = "ABSTAINED"
    BLOCKED = "BLOCKED"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Limites rígidos de segurança e custo para evitar loops no agente."""

    max_iterations: int = 6
    max_tool_calls: int = 8
    max_sql_repairs: int = 2
    max_duration_seconds: float = 45.0
    max_total_tokens: int = 32_000
    temperature: float = 0.0
    max_output_tokens: int = 1024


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
            lines.extend(["**Resultado da Consulta:**", "", self.result.to_markdown(), ""])
        if self.executed_sql:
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
    """Agente consumidor controlado para perguntas em linguagem natural sobre as Eleições 2026.

    Diagrama do loop com limites rígidos:

        ask(question)
             |
             v
        +--> [iter < max_iterations & tempo < max_duration & tokens < teto]
        |         |
        |         v
        |    LLMProvider.generate(messages, tools=[get_guidelines, get_catalog, run_query])
        |         |
        |         +-- ToolCalls? --> ToolRouter.dispatch()
        |         |                     |-- loop repetido? --> encerra / ABSTAINED
        |         |                     |-- SQL bloqueado > max_sql_repairs? --> BLOCKED
        |         |                     +-- válido/reparado --> anexa tool response & repete
        |         |
        |         +-- Texto final? --> Monta AgentAnswer com `executed_sql` LITERAL do executor
        +-------------------------------------------------------------------------------------+
    """

    def __init__(
        self,
        catalog: Catalog,
        executor: DuckDBExecutor,
        provider: LLMProvider,
        *,
        config: AgentConfig | None = None,
    ) -> None:
        self.catalog = catalog
        self.executor = executor
        self.provider = provider
        self.config = config or AgentConfig()
        self._tool_defs = get_agent_tool_definitions()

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
    ) -> AgentAnswer:
        res = router.last_query_result
        # Preserva estritamente o SQL capturado pelo DuckDBExecutor (nunca reconstruído do LLM!)
        executed_sql = res.executed_sql if res is not None else None
        extra_lims: list[str] = [METHODOLOGICAL_RULES[0], METHODOLOGICAL_RULES[4]]
        if res is not None and res.truncated and res.truncation_reason:
            extra_lims.append(f"Resultado truncado: {res.truncation_reason}.")
        return AgentAnswer(
            question=question,
            status=status,
            conclusion=conclusion,
            executed_sql=executed_sql,
            result=res,
            dataset_handle=self.catalog.dataset_handle,
            dataset_version=self.catalog.dataset_version,
            schema_version=self.catalog.schema_version,
            granularity=_infer_granularity(self.catalog, res, executed_sql),
            methodology=(
                f"Validação AST SQLGlot + DuckDB read-only (diretrizes v{GUIDELINES_VERSION}, "
                f"catálogo v{self.catalog.schema_version})."
            ),
            limitations=tuple(extra_lims),
            prompt_version=PROMPT_VERSION,
            provider_name=self.provider.provider_name,
            model_name=self.provider.model_name,
            iterations_used=iterations,
            tool_calls_used=tool_calls_used,
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
            total_tokens=total_tokens,
            trace=tuple(trace),
        )

    def ask(self, question: str) -> AgentAnswer:
        """Executa o ciclo completo para uma pergunta em português."""
        t0 = time.monotonic()
        router = ToolRouter(self.catalog, self.executor)
        trace: list[dict[str, object]] = []
        seen_signatures: set[str] = set()
        tool_calls_used = 0
        sql_failures = 0
        blocked_hits = 0
        total_tokens = 0
        iterations = 0

        if not isinstance(question, str) or not question.strip():
            return self._build_answer(
                question=str(question),
                status=AnswerStatus.ABSTAINED,
                conclusion=("Pergunta vazia. Informe uma dúvida sobre as Eleições 2026."),
                router=router,
                iterations=0,
                tool_calls_used=0,
                total_tokens=0,
                t0=t0,
                trace=trace,
            )

        messages: list[Message] = [
            Message(role="system", content=build_system_prompt(self.catalog)),
            Message(role="user", content=question.strip()),
        ]

        while iterations < self.config.max_iterations:
            if (time.monotonic() - t0) > self.config.max_duration_seconds:
                return self._build_answer(
                    question=question,
                    status=AnswerStatus.ABSTAINED,
                    conclusion=(
                        "Tempo limite de execução do agente excedido antes da conclusão segura."
                    ),
                    router=router,
                    iterations=iterations,
                    tool_calls_used=tool_calls_used,
                    total_tokens=total_tokens,
                    t0=t0,
                    trace=trace,
                )
            if total_tokens > self.config.max_total_tokens:
                return self._build_answer(
                    question=question,
                    status=AnswerStatus.ABSTAINED,
                    conclusion="Orçamento de tokens da sessão excedido.",
                    router=router,
                    iterations=iterations,
                    tool_calls_used=tool_calls_used,
                    total_tokens=total_tokens,
                    t0=t0,
                    trace=trace,
                )

            iterations += 1
            try:
                response = self.provider.generate(
                    messages,
                    self._tool_defs,
                    temperature=self.config.temperature,
                    max_output_tokens=self.config.max_output_tokens,
                )
            except LLMError as exc:
                trace.append(
                    {"iteration": iterations, "llm_error": exc.code, "message": exc.message}
                )
                return self._build_answer(
                    question=question,
                    status=AnswerStatus.ERROR,
                    conclusion=f"Erro no provedor de LLM ({exc.code}): {exc.message}",
                    router=router,
                    iterations=iterations,
                    tool_calls_used=tool_calls_used,
                    total_tokens=total_tokens,
                    t0=t0,
                    trace=trace,
                )

            total_tokens += response.usage.total_tokens

            if response.tool_calls or response.finish_reason == FinishReason.TOOL_CALLS:
                messages.append(
                    Message(
                        role="assistant",
                        content=response.text,
                        tool_calls=response.tool_calls,
                    )
                )
                for tc in response.tool_calls:
                    if tool_calls_used >= self.config.max_tool_calls:
                        return self._build_answer(
                            question=question,
                            status=AnswerStatus.ABSTAINED,
                            conclusion=(
                                "Limite máximo de chamadas de ferramentas atingido; abstenção."
                            ),
                            router=router,
                            iterations=iterations,
                            tool_calls_used=tool_calls_used,
                            total_tokens=total_tokens,
                            t0=t0,
                            trace=trace,
                        )

                    sig = (
                        f"{tc.name}:{json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)}"
                    )
                    if sig in seen_signatures:
                        trace.append({"iteration": iterations, "repeated_tool_call": tc.name})
                        return self._build_answer(
                            question=question,
                            status=AnswerStatus.ABSTAINED,
                            conclusion=(
                                "Detecção de chamada repetida de ferramenta sem progresso; "
                                "encerrando com abstenção segura."
                            ),
                            router=router,
                            iterations=iterations,
                            tool_calls_used=tool_calls_used,
                            total_tokens=total_tokens,
                            t0=t0,
                            trace=trace,
                        )
                    seen_signatures.add(sig)
                    tool_calls_used += 1

                    payload = router.dispatch(tc)
                    trace.append(
                        {
                            "iteration": iterations,
                            "tool": tc.name,
                            "ok": payload.get("ok"),
                            "error_code": payload.get("error_code"),
                        }
                    )
                    if not payload.get("ok") and tc.name == "run_query":
                        sql_failures += 1
                        if payload.get("blocked"):
                            blocked_hits += 1
                        if sql_failures > self.config.max_sql_repairs:
                            final_st = (
                                AnswerStatus.BLOCKED if blocked_hits > 0 else AnswerStatus.ABSTAINED
                            )
                            return self._build_answer(
                                question=question,
                                status=final_st,
                                conclusion=(
                                    "A consulta SQL foi bloqueada ou excedeu o limite de "
                                    f"correções ({payload.get('error_code')}: "
                                    f"{payload.get('error')})."
                                ),
                                router=router,
                                iterations=iterations,
                                tool_calls_used=tool_calls_used,
                                total_tokens=total_tokens,
                                t0=t0,
                                trace=trace,
                            )

                    messages.append(
                        Message(
                            role="tool",
                            name=tc.name,
                            tool_call_id=tc.call_id,
                            content=ToolRouter.serialize_tool_result(payload),
                        )
                    )
                continue

            # Resposta final textual do modelo
            text = (response.text or "").strip()
            if blocked_hits > 0 and router.last_query_result is None:
                status = AnswerStatus.BLOCKED
            elif router.last_query_result is None:
                # Sem consulta SQL bem-sucedida -> trata como abstenção ou esclarecimento
                status = AnswerStatus.ABSTAINED
            else:
                status = AnswerStatus.ANSWERED

            return self._build_answer(
                question=question,
                status=status,
                conclusion=text or "Nenhuma conclusão textual fornecida pelo modelo.",
                router=router,
                iterations=iterations,
                tool_calls_used=tool_calls_used,
                total_tokens=total_tokens,
                t0=t0,
                trace=trace,
            )

        return self._build_answer(
            question=question,
            status=AnswerStatus.ABSTAINED,
            conclusion="Número máximo de iterações atingido sem resposta conclusiva.",
            router=router,
            iterations=iterations,
            tool_calls_used=tool_calls_used,
            total_tokens=total_tokens,
            t0=t0,
            trace=trace,
        )
