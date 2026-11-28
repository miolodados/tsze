"""Testes do benchmark independente em CPU e sem LLM (Phase 2 — #3)."""

from __future__ import annotations

from pathlib import Path

from tsze.benchmark import BenchmarkRunner, CaseCategory, load_default_benchmark_cases
from tsze.catalog import load_default_catalog
from tsze.execution import DuckDBExecutor


def test_default_benchmark_has_at_least_15_cases_and_runs_offline(
    mini_dataset_root: Path,
) -> None:
    cases = load_default_benchmark_cases()
    assert len(cases) >= 20
    categories = {c.category for c in cases}
    assert categories == {
        CaseCategory.ANSWERABLE,
        CaseCategory.AMBIGUOUS,
        CaseCategory.UNANSWERABLE,
        CaseCategory.ADVERSARIAL,
    }

    catalog = load_default_catalog()
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        runner = BenchmarkRunner(ex, cases=cases)
        report = runner.run_core_baseline()

    assert report.total_cases == len(cases)
    assert report.passed_cases == len(cases)
    assert report.pass_rate_pct == 100.0
    md = report.to_markdown()
    assert "daniellmattos/tse-eleicoes-dados-v2" in md
    assert "Tribunal Superior Eleitoral" in md
