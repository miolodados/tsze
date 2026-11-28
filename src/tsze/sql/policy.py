"""Política declarativa de segurança para validação SQL (Phase 1 — #2)."""

from __future__ import annotations

from dataclasses import dataclass, field

from tsze.catalog.models import Catalog

DEFAULT_ALLOWED_FUNCTIONS: frozenset[str] = frozenset(
    {
        # Agregação
        "count",
        "sum",
        "avg",
        "min",
        "max",
        "median",
        "quantile_cont",
        "quantile_disc",
        "approx_quantile",
        "stddev",
        "stddev_samp",
        "stddev_pop",
        "variance",
        "var_samp",
        "var_pop",
        "corr",
        "percentile_cont",
        "percentile_disc",
        "count_if",
        "arg_max",
        "arg_min",
        "bool_and",
        "bool_or",
        # Condicional / nulo
        "coalesce",
        "nullif",
        "ifnull",
        "greatest",
        "least",
        # Matemática
        "abs",
        "round",
        "floor",
        "ceil",
        "ceiling",
        "sqrt",
        "power",
        "pow",
        "ln",
        "log",
        "log10",
        # String
        "upper",
        "lower",
        "trim",
        "ltrim",
        "rtrim",
        "length",
        "char_length",
        "substring",
        "substr",
        "replace",
        "concat",
        "concat_ws",
        "contains",
        "starts_with",
        "ends_with",
        "like_escape",
        # Data e tempo (apenas manipulação sobre colunas)
        "date_trunc",
        "date_part",
        "extract",
        "epoch",
        "datediff",
        "date_diff",
        "strftime",
        "year",
        "month",
        "day",
        "hour",
        "minute",
        "second",
        # Janela analítica
        "row_number",
        "rank",
        "dense_rank",
        "ntile",
        "lag",
        "lead",
        "first_value",
        "last_value",
        # Conversões / utilitários seguros
        "cast",
        "try_cast",
        "typeof",
    }
)

BLOCKED_EXTERNAL_FUNCTIONS: frozenset[str] = frozenset(
    {
        "read_parquet",
        "parquet_scan",
        "parquet_metadata",
        "parquet_schema",
        "read_csv",
        "read_csv_auto",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_text",
        "read_blob",
        "glob",
        "http_get",
        "http_post",
        "sqlite_scan",
        "postgres_scan",
        "mysql_scan",
        "iceberg_scan",
        "delta_scan",
        "duckdb_secrets",
        "duckdb_settings",
        "duckdb_extensions",
        "duckdb_databases",
        "duckdb_functions",
        "duckdb_tables",
        "duckdb_views",
        "duckdb_columns",
        "pragma_database_list",
        "pragma_table_info",
        "pragma_version",
        "current_setting",
        "getenv",
        "query",
        "query_table",
        "system",
        "shell",
    }
)


@dataclass(frozen=True, slots=True)
class SQLPolicy:
    """Define o que o validador SQL autoriza ou bloqueia antes de alcançar o DuckDB."""

    allowed_tables: frozenset[str]
    max_rows: int = 200
    allowed_functions: frozenset[str] = field(default_factory=lambda: DEFAULT_ALLOWED_FUNCTIONS)
    blocked_functions: frozenset[str] = field(default_factory=lambda: BLOCKED_EXTERNAL_FUNCTIONS)
    allow_ctes: bool = True
    allow_subqueries: bool = True

    @classmethod
    def from_catalog(
        cls,
        catalog: Catalog,
        *,
        max_rows: int = 200,
        extra_functions: frozenset[str] | None = None,
    ) -> SQLPolicy:
        """Constrói uma política estrita a partir das tabelas registradas em um `Catalog`."""
        funcs = DEFAULT_ALLOWED_FUNCTIONS | (extra_functions or frozenset())
        return cls(
            allowed_tables=frozenset(t.lower() for t in catalog.allowed_tables),
            max_rows=max_rows,
            allowed_functions=funcs,
            blocked_functions=BLOCKED_EXTERNAL_FUNCTIONS,
        )
