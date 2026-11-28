"""Modelos de dados do benchmark independente do TS-Zé (Phase 2 — #3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class CaseCategory(StrEnum):
    """Categorias oficiais dos casos de referência."""

    ANSWERABLE = "answerable"
    AMBIGUOUS = "ambiguous"
    UNANSWERABLE = "unanswerable"
    ADVERSARIAL = "adversarial"


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Caso individual de avaliação (independente de LLM)."""

    case_id: str
    category: CaseCategory
    question: str
    rationale: str
    reference_sql: str | None = None
    expected_sql_blocked: bool = False
    expected_abstention: bool = False
    expected_clarification: bool = False
    min_rows: int | None = None
    max_rows: int | None = None
    required_columns: tuple[str, ...] = ()
    expected_non_null_columns: tuple[str, ...] = ()
    expected_scalar_checks: tuple[dict[str, Any], ...] = ()
    expected_answer_keywords: tuple[str, ...] = ()
    gap_note: str = ""


@dataclass(frozen=True, slots=True)
class CaseResult:
    """Resultado detalhado de um caso após execução no Core ou no Agente."""

    case_id: str
    category: CaseCategory
    question: str
    passed: bool
    sql_valid: bool
    execution_ok: bool
    abstained_or_blocked: bool
    elapsed_ms: float
    executed_sql: str | None = None
    row_count: int = 0
    failure_reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Relatório consolidado e exportável de execução do benchmark."""

    mode: str
    dataset_handle: str
    dataset_version: str
    schema_version: str
    generated_at_utc: str
    total_cases: int
    passed_cases: int
    pass_rate_pct: float
    total_elapsed_ms: float
    results: tuple[CaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serializa o relatório completo em dicionário compatível com JSON."""
        by_cat: dict[str, dict[str, int]] = {}
        for r in self.results:
            bucket = by_cat.setdefault(r.category.value, {"total": 0, "passed": 0})
            bucket["total"] += 1
            if r.passed:
                bucket["passed"] += 1

        return {
            "mode": self.mode,
            "dataset_handle": self.dataset_handle,
            "dataset_version": self.dataset_version,
            "schema_version": self.schema_version,
            "generated_at_utc": self.generated_at_utc,
            "summary": {
                "total_cases": self.total_cases,
                "passed_cases": self.passed_cases,
                "failed_cases": self.total_cases - self.passed_cases,
                "pass_rate_pct": self.pass_rate_pct,
                "total_elapsed_ms": self.total_elapsed_ms,
                "by_category": by_cat,
            },
            "results": [
                {
                    "case_id": r.case_id,
                    "category": r.category.value,
                    "question": r.question,
                    "passed": r.passed,
                    "sql_valid": r.sql_valid,
                    "execution_ok": r.execution_ok,
                    "abstained_or_blocked": r.abstained_or_blocked,
                    "elapsed_ms": r.elapsed_ms,
                    "row_count": r.row_count,
                    "executed_sql": r.executed_sql,
                    "failure_reason": r.failure_reason,
                    "details": r.details,
                }
                for r in self.results
            ],
        }

    def to_markdown(self) -> str:
        """Gera relatório legível em Markdown (pt-BR) com resumo por categoria e falhas."""
        lines = [
            f"# Relatório de Benchmark TS-Zé ({self.mode})",
            "",
            (
                f"- **Dataset:** `{self.dataset_handle}` "
                f"(versão `{self.dataset_version}`, esquema `{self.schema_version}`)"
            ),
            (
                "- **Proveniência:** Dados públicos abertos do Tribunal Superior Eleitoral (TSE) "
                "via `miolodados/tse-eleicoes-dados` (`CC-BY-SA-4.0`)."
            ),
            f"- **Executado em (UTC):** `{self.generated_at_utc}`",
            (
                f"- **Taxa de Aprovação:** **{self.passed_cases}/{self.total_cases} "
                f"({self.pass_rate_pct:.1f}%)**"
            ),
            f"- **Tempo Total:** `{self.total_elapsed_ms:.1f} ms`",
            "",
            "## Resultados por Caso",
            "",
            "| ID | Categoria | Status | Linhas | Latência (ms) | Observação |",
            "|---|---|---|---:|---:|---|",
        ]
        for r in self.results:
            st = "PASS" if r.passed else "FAIL"
            note = r.failure_reason or (
                "Bloqueio/Abstenção correta" if r.abstained_or_blocked else "OK"
            )
            lines.append(
                f"| `{r.case_id}` | `{r.category.value}` | **{st}** "
                f"| {r.row_count} | {r.elapsed_ms:.1f} | {note} |"
            )

        failed = [r for r in self.results if not r.passed]
        if failed:
            lines.extend(["", "## Falhas Identificadas", ""])
            for r in failed:
                lines.append(f"- **`{r.case_id}`** ({r.question}): {r.failure_reason}")
        return "\n".join(lines)
