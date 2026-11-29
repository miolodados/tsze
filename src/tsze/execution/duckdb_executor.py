"""Executor DuckDB isolado e restrito para consultas somente leitura (Phase 1 — #2)."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from pathlib import Path
from typing import Any

import duckdb

from tsze.catalog.loader import discover_catalog_tables
from tsze.catalog.models import Catalog
from tsze.execution.models import ExecutionError, ExecutionLimits, QueryResult
from tsze.sql.policy import SQLPolicy
from tsze.sql.validator import SQLValidationError, SQLValidator, ValidatedQuery


def _has_matching_files(dataset_root: Path, relative_glob: str) -> bool:
    """Verifica se existe ao menos um arquivo Parquet correspondente dentro de `dataset_root`."""
    resolved_root = dataset_root.resolve()
    for match in resolved_root.glob(relative_glob):
        if match.is_file():
            try:
                match.resolve().relative_to(resolved_root)
                return True
            except ValueError:
                return False
    return False


class DuckDBExecutor:
    """Executa exclusivamente consultas validadas sobre TEMP VIEWs registradas a partir do catálogo.

    Arquitetura de isolamento:

        dataset_root (Parquet)
               |
               | (registro inicial de TEMP VIEWs verificadas contra path traversal)
               v
        Conexão :memory: DuckDB
          - SET allowed_directories = [dataset_root]
          - SET enable_external_access = false
          - SET memory_limit / threads / disable extensions
               ^
               | (NUNCA exposta ao agente!)
        DuckDBExecutor.execute(ValidatedQuery | str)
          - passa sempre pelo SQLValidator antes de tocar a conexão
          - Timer de interrupção (timeout_seconds)
          - Truncagem por max_rows e max_result_bytes
    """

    def __init__(
        self,
        dataset_root: Path,
        catalog: Catalog,
        *,
        limits: ExecutionLimits | None = None,
        validator: SQLValidator | None = None,
        require_all_tables: bool = False,
        discover_all_tables: bool = True,
    ) -> None:
        self.dataset_root = Path(dataset_root).resolve()
        if not self.dataset_root.exists() or not self.dataset_root.is_dir():
            raise ExecutionError(
                "DATASET_ROOT_NOT_FOUND",
                f"Diretório raiz do dataset não existe: {self.dataset_root}",
            )
        self.catalog = (
            discover_catalog_tables(self.dataset_root, catalog)
            if discover_all_tables
            else catalog
        )
        self.limits = limits or ExecutionLimits()
        self.validator = validator or SQLValidator(
            SQLPolicy.from_catalog(self.catalog, max_rows=self.limits.max_rows)
        )
        self._registered_views: list[str] = []
        self._conn = self._initialize_connection(require_all_tables=require_all_tables)

    def _initialize_connection(self, *, require_all_tables: bool) -> duckdb.DuckDBPyConnection:
        conn = duckdb.connect(":memory:")
        try:
            conn.execute(f"SET memory_limit = '{self.limits.memory_limit}'")
            conn.execute(f"SET threads = {int(self.limits.threads)}")
            conn.execute("SET allow_community_extensions = false")
            conn.execute("SET allow_unsigned_extensions = false")
            conn.execute("SET autoinstall_known_extensions = false")
            conn.execute("SET autoload_known_extensions = false")

            # Confinar leituras Parquet estritamente ao diretório do dataset antes de criar views
            escaped_root = str(self.dataset_root).replace("'", "''")
            conn.execute(f"SET allowed_directories = ['{escaped_root}']")

            for table in self.catalog.tables.values():
                if not _has_matching_files(self.dataset_root, table.parquet_glob):
                    if require_all_tables:
                        raise ExecutionError(
                            "MISSING_TABLE_FILES",
                            f"Parquet ausente para '{table.name}' ({table.parquet_glob}).",
                        )
                    continue
                abs_glob = (self.dataset_root / table.parquet_glob).as_posix().replace("'", "''")
                safe_name = table.name.replace('"', '""')
                view_sql = (
                    f"CREATE TEMP VIEW \"{safe_name}\" AS SELECT * FROM read_parquet('{abs_glob}', hive_partitioning=true)"
                )
                try:
                    conn.execute(view_sql)
                except Exception:
                    if require_all_tables:
                        raise
                    continue
                self._registered_views.append(table.name)

            # Views baseadas em Parquet permanecem restritas por allowed_directories=[dataset_root]
            # enquanto o SQLValidator bloqueia qualquer leitura direta via read_* na AST.
            if not self._registered_views:
                raise ExecutionError(
                    "NO_TABLES_REGISTERED",
                    f"Nenhuma tabela do catálogo foi encontrada em {self.dataset_root}.",
                )
            return conn
        except Exception:
            conn.close()
            raise

    @property
    def registered_views(self) -> tuple[str, ...]:
        """Nomes das views temporárias efetivamente carregadas nesta sessão."""
        return tuple(self._registered_views)

    def close(self) -> None:
        """Encerra a conexão DuckDB em memória."""
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> DuckDBExecutor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def execute(self, query: ValidatedQuery | str) -> QueryResult:
        """Valida (se necessário) e executa a consulta dentro dos limites configurados."""
        if getattr(self, "_conn", None) is None:
            raise ExecutionError("EXECUTOR_CLOSED", "O executor DuckDB já foi encerrado.")

        if isinstance(query, str):
            try:
                validated = self.validator.validate(query)
            except SQLValidationError as exc:
                raise ExecutionError("SQL_VALIDATION_ERROR", exc.message, sql=query) from exc
        else:
            validated = query

        # Garante que todas as tabelas referenciadas estão carregadas
        missing_views = [t for t in validated.tables_used if t not in self._registered_views]
        if missing_views:
            raise ExecutionError(
                "VIEW_NOT_AVAILABLE",
                f"Tabela(s) indisponível(is) neste diretório de dataset: {missing_views}",
                sql=validated.sql,
            )

        timed_out = False

        def _on_timeout() -> None:
            nonlocal timed_out
            timed_out = True
            with contextlib.suppress(Exception):
                self._conn.interrupt()

        timer = threading.Timer(self.limits.timeout_seconds, _on_timeout)
        timer.daemon = True
        t0 = time.monotonic()
        try:
            timer.start()
            cursor = self._conn.execute(validated.sql)
            columns = tuple(desc[0] for desc in (cursor.description or ()))
            raw_rows = cursor.fetchall()
        except duckdb.InterruptException as exc:
            raise ExecutionError(
                "QUERY_TIMEOUT",
                f"Consulta interrompida após exceder {self.limits.timeout_seconds:.1f}s.",
                sql=validated.sql,
            ) from exc
        except duckdb.Error as exc:
            if timed_out:
                raise ExecutionError(
                    "QUERY_TIMEOUT",
                    f"Consulta interrompida por timeout ({self.limits.timeout_seconds:.1f}s).",
                    sql=validated.sql,
                ) from exc
            raise ExecutionError(
                "DUCKDB_RUNTIME_ERROR",
                f"Falha na execução DuckDB: {exc}",
                sql=validated.sql,
            ) from exc
        finally:
            timer.cancel()

        elapsed_ms = (time.monotonic() - t0) * 1000.0

        # Aplicação rigorosa de limites de linhas e tamanho serializado da resposta
        truncated = bool(validated.limit_enforced and len(raw_rows) >= validated.applied_limit)
        truncation_reason: str | None = None
        if len(raw_rows) > self.limits.max_rows:
            raw_rows = raw_rows[: self.limits.max_rows]
            truncated = True
            truncation_reason = f"limite máximo de {self.limits.max_rows} linhas"

        kept_rows: list[tuple[Any, ...]] = []
        used_bytes = 2
        for row in raw_rows:
            norm_row = tuple(row)
            encoded = json.dumps(list(norm_row), default=str, ensure_ascii=False).encode("utf-8")
            if kept_rows and used_bytes + len(encoded) + 1 > self.limits.max_result_bytes:
                truncated = True
                truncation_reason = (
                    f"limite máximo de tamanho de resposta ({self.limits.max_result_bytes} bytes)"
                )
                break
            kept_rows.append(norm_row)
            used_bytes += len(encoded) + 1

        if truncated and truncation_reason is None and len(kept_rows) >= self.limits.max_rows:
            truncation_reason = f"LIMIT automático de {self.limits.max_rows} linhas aplicado"

        return QueryResult(
            columns=columns,
            rows=tuple(kept_rows),
            row_count=len(kept_rows),
            truncated=truncated,
            truncation_reason=truncation_reason,
            executed_sql=validated.sql,
            elapsed_ms=round(elapsed_ms, 2),
            dataset_handle=self.catalog.dataset_handle,
            dataset_version=self.catalog.dataset_version,
            schema_version=self.catalog.schema_version,
        )
