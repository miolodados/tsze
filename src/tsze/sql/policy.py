"""Política declarativa de segurança para validação SQL (Phase 1 — #2)."""

from __future__ import annotations

from dataclasses import dataclass, field

from tsze.catalog.models import Catalog

DEFAULT_ALLOWED_FUNCTIONS: frozenset[str] = frozenset(
    {
        # Agregação & estatística (inclui nomes normalizados pelo SQLGlot)
        "count",
        "sum",
        "avg",
        "min",
        "max",
        "median",
        "quantile",
        "quantile_cont",
        "quantile_disc",
        "approx_quantile",
        "approx_distinct",
        "approx_count_distinct",
        "mode",
        "stddev",
        "stddev_samp",
        "stddev_pop",
        "variance",
        "var_samp",
        "var_pop",
        "covar_pop",
        "covar_samp",
        "corr",
        "regr_slope",
        "regr_r2",
        "percentile_cont",
        "percentile_disc",
        "count_if",
        "arg_max",
        "arg_min",
        "bool_and",
        "bool_or",
        "string_agg",
        "group_concat",
        "list_agg",
        "array_agg",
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
        "trunc",
        "sign",
        "sqrt",
        "power",
        "pow",
        "exp",
        "ln",
        "log",
        "log2",
        "log10",
        "is_nan",
        "isnan",
        "is_inf",
        "isinf",
        "isfinite",
        # String & regex (inclui nomes normalizados pelo SQLGlot)
        "upper",
        "lower",
        "trim",
        "ltrim",
        "rtrim",
        "length",
        "char_length",
        "len",
        "substring",
        "substr",
        "left",
        "right",
        "pad",
        "lpad",
        "rpad",
        "split_part",
        "str_position",
        "strpos",
        "instr",
        "replace",
        "concat",
        "concat_ws",
        "contains",
        "starts_with",
        "ends_with",
        "like_escape",
        "ilike",
        "regexp_like",
        "regexp_matches",
        "regexp_replace",
        "regexp_extract",
        "regexp_full_match",
        # Data e tempo (apenas manipulação pura sobre colunas; inclui nomes normalizados SQLGlot)
        "date_trunc",
        "timestamp_trunc",
        "date_bin",
        "time_bucket",
        "date_part",
        "extract",
        "epoch",
        "epoch_ms",
        "unix_to_time",
        "datediff",
        "date_diff",
        "date_add",
        "date_sub",
        "make_date",
        "make_timestamp",
        "timestamp_from_parts",
        "strftime",
        "time_to_str",
        "strptime",
        "str_to_time",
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
        "percent_rank",
        "cume_dist",
        "ntile",
        "lag",
        "lead",
        "first_value",
        "last_value",
        "nth_value",
        # Coleções & conversões seguras (somente em memória)
        "array",
        "array_contains",
        "list_contains",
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
