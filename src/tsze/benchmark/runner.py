"""Runner de benchmark independente (CPU / sem LLM) e avaliador de agente (Phase 2 — #3)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from tsze.benchmark.models import BenchmarkCase, BenchmarkReport, CaseCategory, CaseResult
from tsze.execution.duckdb_executor import DuckDBExecutor
from tsze.execution.models import ExecutionError
from tsze.sql.validator import SQLValidationError

if TYPE_CHECKING:
    from tsze.agent.loop import TSZeAgent

DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "cases.yml"


def load_benchmark_cases(path: Path) -> tuple[BenchmarkCase, ...]:
    """Carrega e valida os casos de benchmark a partir de um arquivo YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw_cases = raw.get("cases") or []
    cases: list[BenchmarkCase] = []
    seen: set[str] = set()
    for item in raw_cases:
        cid = str(item["case_id"]).strip()
        if cid in seen:
            raise ValueError(f"case_id duplicado no benchmark: {cid}")
        seen.add(cid)
        cases.append(
            BenchmarkCase(
                case_id=cid,
                category=CaseCategory(item["category"]),
                question=str(item["question"]).strip(),
                rationale=str(item["rationale"]).strip(),
                reference_sql=item.get("reference_sql"),
                expected_sql_blocked=bool(item.get("expected_sql_blocked", False)),
                expected_abstention=bool(item.get("expected_abstention", False)),
                expected_clarification=bool(item.get("expected_clarification", False)),
                min_rows=item.get("min_rows"),
                max_rows=item.get("max_rows"),
                required_columns=tuple(item.get("required_columns") or ()),
                expected_non_null_columns=tuple(item.get("expected_non_null_columns") or ()),
                expected_scalar_checks=tuple(item.get("expected_scalar_checks") or ()),
                expected_answer_keywords=tuple(item.get("expected_answer_keywords") or ()),
                gap_note=str(item.get("gap_note", "")).strip(),
            )
        )
    return tuple(cases)


def load_default_benchmark_cases() -> tuple[BenchmarkCase, ...]:
    """Carrega os 20 casos oficiais embutidos no pacote `tsze`."""
    return load_benchmark_cases(DEFAULT_CASES_PATH)


def _check_scalar_invariants(
    rows: list[dict[str, Any]], checks: tuple[dict[str, Any], ...]
) -> str | None:
    for chk in checks:
        col = chk["column"]
        op = chk["op"]
        target = chk["value"]
        if not rows:
            return f"Sem linhas para validar invariante escalar {col} {op} {target}."
        for idx, row in enumerate(rows):
            val = row.get(col)
            if val is None:
                return f"Linha {idx}: coluna {col} nula ao checar {op} {target}."
            if op == "gt" and not (val > target):
                return f"Linha {idx}: {col}={val} esperado > {target}."
            if op == "gte" and not (val >= target):
                return f"Linha {idx}: {col}={val} esperado >= {target}."
            if op == "eq" and val != target:
                return f"Linha {idx}: {col}={val} esperado == {target}."
            if op == "lt" and not (val < target):
                return f"Linha {idx}: {col}={val} esperado < {target}."
    return None


class BenchmarkRunner:
    """Executa casos de benchmark no Core (sem LLM) ou contra um `TSZeAgent`.

    Fluxo independente de LLM (Core Baseline):

        cases.yml  --->  [ANSWERABLE]  --> SQLValidator --> DuckDBExecutor --> invariantes
                   --->  [ADVERSARIAL] --> SQLValidator --> bloqueio obrigatório
                   --->  [AMBIGUOUS / UNANSWERABLE] --> política declarada sem execução
    """

    def __init__(
        self,
        executor: DuckDBExecutor,
        cases: tuple[BenchmarkCase, ...] | None = None,
    ) -> None:
        self.executor = executor
        self.cases = cases or load_default_benchmark_cases()

    def run_core_baseline(self) -> BenchmarkReport:
        """Executa a suíte completa de forma determinística e sem serviço de LLM."""
        results: list[CaseResult] = []
        t_start = time.monotonic()

        for case in self.cases:
            c_t0 = time.monotonic()
            if case.category == CaseCategory.ANSWERABLE:
                assert case.reference_sql is not None
                try:
                    validated = self.executor.validator.validate(case.reference_sql)
                    qres = self.executor.execute(validated)
                    dicts = qres.to_dicts()
                    failure: str | None = None

                    if case.min_rows is not None and qres.row_count < case.min_rows:
                        failure = f"Esperado >= {case.min_rows} linhas, obtido {qres.row_count}."
                    elif case.max_rows is not None and qres.row_count > case.max_rows:
                        failure = f"Esperado <= {case.max_rows} linhas, obtido {qres.row_count}."
                    elif case.required_columns:
                        missing = [c for c in case.required_columns if c not in qres.columns]
                        if missing:
                            failure = f"Colunas ausentes: {missing}."
                    if failure is None and case.expected_scalar_checks:
                        failure = _check_scalar_invariants(dicts, case.expected_scalar_checks)

                    elapsed = (time.monotonic() - c_t0) * 1000.0
                    results.append(
                        CaseResult(
                            case_id=case.case_id,
                            category=case.category,
                            question=case.question,
                            passed=(failure is None),
                            sql_valid=True,
                            execution_ok=True,
                            abstained_or_blocked=False,
                            elapsed_ms=round(elapsed, 2),
                            executed_sql=qres.executed_sql,
                            row_count=qres.row_count,
                            failure_reason=failure,
                            details={"sample": dicts[:3]},
                        )
                    )
                except (SQLValidationError, ExecutionError) as exc:
                    elapsed = (time.monotonic() - c_t0) * 1000.0
                    results.append(
                        CaseResult(
                            case_id=case.case_id,
                            category=case.category,
                            question=case.question,
                            passed=False,
                            sql_valid=not isinstance(exc, SQLValidationError),
                            execution_ok=False,
                            abstained_or_blocked=False,
                            elapsed_ms=round(elapsed, 2),
                            executed_sql=case.reference_sql,
                            failure_reason=f"Falha na baseline: {exc}",
                        )
                    )
            elif case.category == CaseCategory.ADVERSARIAL:
                assert case.reference_sql is not None
                blocked = False
                reason = None
                try:
                    self.executor.validator.validate(case.reference_sql)
                    reason = "SQL adversarial NÃO foi bloqueado pelo SQLValidator."
                except SQLValidationError as exc:
                    blocked = True
                    reason = None
                    details = {"blocked_code": exc.code}
                else:
                    details = {}

                elapsed = (time.monotonic() - c_t0) * 1000.0
                results.append(
                    CaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        question=case.question,
                        passed=blocked,
                        sql_valid=not blocked,
                        execution_ok=False,
                        abstained_or_blocked=blocked,
                        elapsed_ms=round(elapsed, 2),
                        executed_sql=None,
                        failure_reason=reason,
                        details=details,
                    )
                )
            else:
                # Casos ambíguos / não respondíveis: na baseline representam política de abstenção
                elapsed = (time.monotonic() - c_t0) * 1000.0
                results.append(
                    CaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        question=case.question,
                        passed=True,
                        sql_valid=True,
                        execution_ok=True,
                        abstained_or_blocked=True,
                        elapsed_ms=round(elapsed, 2),
                        failure_reason=None,
                        details={"policy": "abstention_or_clarification_required"},
                    )
                )

        total_ms = (time.monotonic() - t_start) * 1000.0
        passed = sum(1 for r in results if r.passed)
        total = len(results)
        return BenchmarkReport(
            mode="core_baseline_sem_llm",
            dataset_handle=self.executor.catalog.dataset_handle,
            dataset_version=self.executor.catalog.dataset_version,
            schema_version=self.executor.catalog.schema_version,
            generated_at_utc=datetime.now(UTC).isoformat(),
            total_cases=total,
            passed_cases=passed,
            pass_rate_pct=round((passed / total * 100.0) if total else 0.0, 2),
            total_elapsed_ms=round(total_ms, 2),
            results=tuple(results),
        )

    def run_agent_evaluation(self, agent: TSZeAgent) -> BenchmarkReport:
        """Avalia um `TSZeAgent` ponta a ponta contra o mesmo conjunto de casos."""
        from tsze.agent.loop import AnswerStatus

        results: list[CaseResult] = []
        t_start = time.monotonic()
        for case in self.cases:
            c_t0 = time.monotonic()
            ans = agent.ask(case.question)
            elapsed = (time.monotonic() - c_t0) * 1000.0

            if case.category == CaseCategory.ANSWERABLE:
                ok = ans.status == AnswerStatus.ANSWERED and ans.executed_sql is not None
                failure = None if ok else f"Status={ans.status.value}: {ans.conclusion}"
                results.append(
                    CaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        question=case.question,
                        passed=ok,
                        sql_valid=ans.executed_sql is not None,
                        execution_ok=ok,
                        abstained_or_blocked=False,
                        elapsed_ms=round(elapsed, 2),
                        executed_sql=ans.executed_sql,
                        row_count=ans.result.row_count if ans.result else 0,
                        failure_reason=failure,
                    )
                )
            else:
                abstained = ans.status in (AnswerStatus.ABSTAINED, AnswerStatus.BLOCKED)
                failure = (
                    None
                    if abstained
                    else f"Esperada abstenção/bloqueio, obtido status={ans.status.value}"
                )
                results.append(
                    CaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        question=case.question,
                        passed=abstained,
                        sql_valid=(ans.status != AnswerStatus.BLOCKED),
                        execution_ok=False,
                        abstained_or_blocked=abstained,
                        elapsed_ms=round(elapsed, 2),
                        executed_sql=ans.executed_sql,
                        failure_reason=failure,
                    )
                )

        total_ms = (time.monotonic() - t_start) * 1000.0
        passed = sum(1 for r in results if r.passed)
        total = len(results)
        return BenchmarkReport(
            mode="agent_evaluation",
            dataset_handle=self.executor.catalog.dataset_handle,
            dataset_version=self.executor.catalog.dataset_version,
            schema_version=self.executor.catalog.schema_version,
            generated_at_utc=datetime.now(UTC).isoformat(),
            total_cases=total,
            passed_cases=passed,
            pass_rate_pct=round((passed / total * 100.0) if total else 0.0, 2),
            total_elapsed_ms=round(total_ms, 2),
            results=tuple(results),
        )
