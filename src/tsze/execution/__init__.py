"""Subpacote de execução DuckDB restrita."""

from tsze.execution.duckdb_executor import DuckDBExecutor
from tsze.execution.models import ExecutionError, ExecutionLimits, QueryResult

__all__ = [
    "DuckDBExecutor",
    "ExecutionError",
    "ExecutionLimits",
    "QueryResult",
]
