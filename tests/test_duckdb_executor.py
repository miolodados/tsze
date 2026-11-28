"""Testes do executor DuckDB isolado e limites físicos (Phase 1 — #2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tsze.catalog import load_default_catalog
from tsze.execution import DuckDBExecutor, ExecutionError, ExecutionLimits


def test_executor_registers_views_and_executes_safely(mini_dataset_root: Path) -> None:
    catalog = load_default_catalog()
    with DuckDBExecutor(
        dataset_root=mini_dataset_root,
        catalog=catalog,
        limits=ExecutionLimits(max_rows=10, threads=2, memory_limit="512MB"),
        require_all_tables=True,
    ) as ex:
        assert len(ex.registered_views) == 9
        res = ex.execute(
            "SELECT uf, SUM(qt_comparecimento) AS comp "
            "FROM gold_municipality_turn_summary WHERE turn = 1 GROUP BY uf ORDER BY comp DESC"
        )
        assert res.row_count == 2
        assert res.columns == ("uf", "comp")
        assert res.dataset_handle == "daniellmattos/tse-eleicoes-dados-v2"
        assert "SÃO PAULO" not in res.executed_sql
        assert "LIMIT 10" in res.executed_sql
        assert "uf" in res.to_markdown()


def test_executor_blocks_external_access_and_truncates_bytes(mini_dataset_root: Path) -> None:
    catalog = load_default_catalog()
    with DuckDBExecutor(
        dataset_root=mini_dataset_root,
        catalog=catalog,
        limits=ExecutionLimits(max_rows=50, max_result_bytes=120),
    ) as ex:
        with pytest.raises(ExecutionError, match="proibida|Tabela|externa|SELECT"):
            ex.execute("SELECT * FROM read_parquet('/etc/passwd')")

        res = ex.execute("SELECT * FROM gold_section_turn_summary")
        assert res.truncated is True
        assert res.truncation_reason is not None
        assert res.row_count < 3 or "limite" in res.truncation_reason
