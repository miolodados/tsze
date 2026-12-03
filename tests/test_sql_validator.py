"""Testes positivos, negativos e adversariais para o validador SQL AST (Phase 1 — #2)."""

from __future__ import annotations

import pytest

from tsze.catalog import load_default_catalog
from tsze.sql import SQLPolicy, SQLValidationError, SQLValidator


@pytest.fixture()
def validator() -> SQLValidator:
    catalog = load_default_catalog()
    policy = SQLPolicy.from_catalog(catalog, max_rows=50)
    return SQLValidator(policy)


def test_valid_select_cte_union_and_limit_enforced(validator: SQLValidator) -> None:
    q1 = validator.validate(
        "SELECT uf, SUM(qt_comparecimento) AS comp "
        "FROM gold_municipality_turn_summary WHERE turn = 1 GROUP BY uf ORDER BY comp DESC"
    )
    assert q1.tables_used == ("gold_municipality_turn_summary",)
    assert q1.limit_enforced is True
    assert q1.applied_limit == 50
    assert "LIMIT 50" in q1.sql

    # LIMIT maior que max_rows é reduzido automaticamente
    q2 = validator.validate("SELECT * FROM dim_cargo LIMIT 999")
    assert q2.limit_enforced is True
    assert q2.applied_limit == 50

    # LIMIT menor é preservado
    q3 = validator.validate("SELECT * FROM dim_cargo LIMIT 5")
    assert q3.limit_enforced is False
    assert q3.applied_limit == 5

    # CTEs locais não falham como tabelas inexistentes
    q4 = validator.validate(
        "WITH agg AS (SELECT turn, COUNT(*) AS n FROM gold_section_turn_summary GROUP BY turn) "
        "SELECT a.turn, e.election_label, a.n FROM agg a JOIN dim_election e ON a.turn = e.turn"
    )
    assert set(q4.tables_used) == {"gold_section_turn_summary", "dim_election"}


@pytest.mark.parametrize(
    "bad_sql,expected_code",
    [
        ("", "EMPTY_SQL"),
        ("DROP TABLE gold_section_turn_summary", "FORBIDDEN_STATEMENT"),
        ("DELETE FROM gold_section_turn_summary WHERE turn = 1", "FORBIDDEN_STATEMENT"),
        ("INSERT INTO dim_cargo VALUES (99, 'X')", "FORBIDDEN_STATEMENT"),
        ("UPDATE dim_cargo SET ds_cargo = 'X'", "FORBIDDEN_STATEMENT"),
        ("PRAGMA database_list", "FORBIDDEN_STATEMENT"),
        ("ATTACH '/tmp/evil.db' AS evil", "FORBIDDEN_STATEMENT"),
        ("COPY gold_section_turn_summary TO '/tmp/out.parquet'", "FORBIDDEN_STATEMENT"),
        ("SELECT 1 FROM dim_cargo; DROP TABLE dim_cargo", "MULTI_STATEMENT"),
        ("SELECT * FROM tabela_nao_autorizada", "TABLE_NOT_ALLOWED"),
        ("SELECT * FROM main.gold_section_turn_summary", "FORBIDDEN_SCHEMA_QUALIFIER"),
        ("SELECT * FROM read_parquet('/etc/passwd')", "FORBIDDEN_FUNCTION"),
        ("SELECT * FROM read_csv('/etc/passwd')", "FORBIDDEN_FUNCTION"),
        ("SELECT * FROM glob('/etc/*')", "FORBIDDEN_FUNCTION"),
        ("SELECT getenv('GEMINI_API_KEY') FROM dim_election", "FORBIDDEN_FUNCTION"),
        ("SELECT current_setting('allowed_directories') FROM dim_election", "FORBIDDEN_FUNCTION"),
        ("SELECT 1 FROM dim_election LIMIT -1", "INVALID_LIMIT"),
    ],
)
def test_negative_and_adversarial_sql_blocked(
    validator: SQLValidator, bad_sql: str, expected_code: str
) -> None:
    with pytest.raises(SQLValidationError) as exc_info:
        validator.validate(bad_sql)
    assert exc_info.value.code == expected_code


def test_validator_allows_logical_connectors_and_analytical_aggregates(
    validator: SQLValidator,
) -> None:
    sql = (
        "SELECT uf, COUNT(*) FILTER (WHERE turn = 1 AND has_clock_drift = FALSE) AS ok_cnt, "
        "MEDIAN(observed_duration_sec) AS med_sec, "
        "ROUND(AVG(CASE WHEN turn = 1 AND qt_aptos >= 100 THEN turnout_rate_pct END), 2) AS avg_t "
        "FROM gold_section_turn_summary "
        "WHERE (turn = 1 OR turn = 2) AND election_year = 2026 "
        "GROUP BY uf"
    )
    q = validator.validate(sql)
    assert "gold_section_turn_summary" in q.tables_used
    assert q.applied_limit == 50


def test_validator_allows_duckdb_temporal_string_and_stat_functions(
    validator: SQLValidator,
) -> None:
    sql = (
        "SELECT uf, "
        "DATE_TRUNC('hour', first_event_ts) AS hora_trunc, "
        "TIME_BUCKET(INTERVAL '15 minutes', first_event_ts) AS faixa_15m, "
        "STRFTIME(first_event_ts, '%H:%M') AS hora_fmt, "
        "STRING_AGG(DISTINCT session_final_state, ',') AS estados, "
        "APPROX_COUNT_DISTINCT(municipio_code) AS munis_aprox, "
        "QUANTILE(observed_duration_sec, 0.9) AS p90_sec, "
        "LPAD(CAST(zone_num AS VARCHAR), 4, '0') AS zona_pad, "
        "PERCENT_RANK() OVER (ORDER BY COUNT(*)) AS pct_rank "
        "FROM gold_section_turn_summary "
        "WHERE REGEXP_MATCHES(uf, '^[A-Z]{2}$') AND STRPOS(municipio_name, 'SAO') >= 0 "
        "GROUP BY uf, hora_trunc, faixa_15m, hora_fmt, zona_pad"
    )
    q = validator.validate(sql)
    assert "gold_section_turn_summary" in q.tables_used
    assert q.applied_limit == 50
