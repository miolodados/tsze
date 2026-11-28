"""Modelos de execução e resultados controlados do DuckDB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ExecutionLimits:
    """Limites físicos e operacionais impostos ao executor DuckDB."""

    memory_limit: str = "2GB"
    threads: int = 4
    timeout_seconds: float = 15.0
    max_rows: int = 200
    max_result_bytes: int = 65_536


class ExecutionError(RuntimeError):
    """Erro padronizado lançado por falhas de inicialização, timeout ou execução no DuckDB."""

    def __init__(self, code: str, message: str, sql: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.sql = sql


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Estrutura estável e auditável retornada por toda consulta executada."""

    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    row_count: int
    truncated: bool
    truncation_reason: str | None
    executed_sql: str
    elapsed_ms: float
    dataset_handle: str
    dataset_version: str
    schema_version: str

    def to_dicts(self) -> list[dict[str, Any]]:
        """Converte as linhas retornadas em uma lista de dicionários coluna -> valor."""
        return [dict(zip(self.columns, row, strict=True)) for row in self.rows]

    def to_markdown(self, max_display_rows: int = 20) -> str:
        """Formata o resultado em tabela Markdown legível para notebooks e relatórios."""
        if not self.columns:
            return "_Consulta executada sem colunas retornadas._"
        if not self.rows:
            return f"Sem linhas retornadas ({self.elapsed_ms:.1f} ms)."

        shown = self.rows[:max_display_rows]
        header = "| " + " | ".join(self.columns) + " |"
        sep = "| " + " | ".join("---" for _ in self.columns) + " |"
        body = ["| " + " | ".join("" if v is None else str(v) for v in row) + " |" for row in shown]
        lines = [header, sep, *body]
        if self.row_count > max_display_rows or self.truncated:
            reason = f" ({self.truncation_reason})" if self.truncation_reason else ""
            lines.append("")
            lines.append(
                f"_Exibindo {len(shown)} de {self.row_count} linhas retornadas"
                f"{reason}; tempo: {self.elapsed_ms:.1f} ms._"
            )
        return "\n".join(lines)
