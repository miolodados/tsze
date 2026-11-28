"""Fixtures sintéticas offline cobrindo todas as 9 views do catálogo TS-Zé."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest


@pytest.fixture()
def mini_dataset_root(tmp_path: Path) -> Path:
    """Materializa um mini-dataset Parquet aderente aos schemas físicos 2026."""
    gold_dir = tmp_path / "gold"
    silver_dir = tmp_path / "silver"
    gold_dir.mkdir(parents=True)

    ts_open = datetime(2026, 10, 4, 8, 0, 0)
    ts_close = datetime(2026, 10, 4, 17, 0, 0)
    ts_drift = datetime(1970, 1, 1, 0, 0, 0)

    # 1. gold_section_turn_summary (2 UFs, 2 turnos, 1 caso de clock drift + 1 troca de urna)
    pl.DataFrame(
        {
            "election_year": pl.Series([2026, 2026, 2026], dtype=pl.Int16),
            "turn": pl.Series([1, 1, 2], dtype=pl.Int8),
            "uf": pl.Series(["AC", "SP", "SP"], dtype=pl.String),
            "municipio_code": pl.Series([1015, 71072, 71072], dtype=pl.Int32),
            "municipio_name": pl.Series(["RIO BRANCO", "SÃO PAULO", "SÃO PAULO"], dtype=pl.String),
            "zone_num": pl.Series([1, 1, 1], dtype=pl.Int16),
            "section_num": pl.Series([10, 20, 20], dtype=pl.Int32),
            "local_votacao_num": pl.Series([1001, 2001, 2001], dtype=pl.Int32),
            "local_votacao_name": pl.Series(["ESCOLA A", "ESCOLA B", "ESCOLA B"], dtype=pl.String),
            "latitude": pl.Series([-9.97, -23.55, -23.55], dtype=pl.Float64),
            "longitude": pl.Series([-67.81, -46.63, -46.63], dtype=pl.Float64),
            "urna_count": pl.Series([1, 1, 1], dtype=pl.Int32),
            "session_final_state": pl.Series(["CLOSED", "CLOSED", "INCOMPLETE"], dtype=pl.String),
            "all_sessions_complete": pl.Series([True, True, False], dtype=pl.Boolean),
            "has_contingency": pl.Series([False, True, False], dtype=pl.Boolean),
            "has_clock_drift": pl.Series([False, True, False], dtype=pl.Boolean),
            "has_timestamp_regression": pl.Series([False, True, False], dtype=pl.Boolean),
            "first_event_ts": pl.Series([ts_open, ts_drift, ts_open]),
            "last_event_ts": pl.Series([ts_close, ts_close, ts_close]),
            "observed_duration_sec": pl.Series([32400, None, 32400], dtype=pl.Int64),
            "total_events": pl.Series([1000, 1200, 900], dtype=pl.Int64),
            "classified_events": pl.Series([980, 1180, 880], dtype=pl.Int64),
            "unknown_events": pl.Series([20, 20, 20], dtype=pl.Int64),
            "voter_enabled_events": pl.Series([200, 300, 280], dtype=pl.Int64),
            "voter_cycles": pl.Series([198, 295, 275], dtype=pl.Int64),
            "biometric_attempt_events": pl.Series([220, 340, 310], dtype=pl.Int64),
            "biometric_recognized_events": pl.Series([180, 270, 250], dtype=pl.Int64),
            "biometric_not_recognized_events": pl.Series([40, 70, 60], dtype=pl.Int64),
            "no_biometric_registered_events": pl.Series([10, 15, 10], dtype=pl.Int64),
            "manual_enable_events": pl.Series([8, 25, 18], dtype=pl.Int64),
            "inactivity_timeout_events": pl.Series([2, 5, 3], dtype=pl.Int64),
            "invalid_key_events": pl.Series([1, 4, 2], dtype=pl.Int64),
            "biometric_recognition_rate_pct": pl.Series([81.82, 79.41, 80.65], dtype=pl.Float64),
            "manual_enable_rate_pct": pl.Series([4.04, 8.47, 6.55], dtype=pl.Float64),
            "qt_aptos": pl.Series([250, 400, 400], dtype=pl.Int64),
            "qt_comparecimento": pl.Series([200, 300, 280], dtype=pl.Int64),
            "qt_abstencoes": pl.Series([50, 100, 120], dtype=pl.Int64),
            "qt_elei_biom_sem_habilitacao": pl.Series([5, 12, 10], dtype=pl.Int64),
            "turnout_rate_pct": pl.Series([80.0, 75.0, 70.0], dtype=pl.Float64),
            "urna_model_desc": pl.Series(["UE2020", "UE2022", "UE2022"], dtype=pl.String),
            "qt_eleitores_perfil": pl.Series([250, 400, 400], dtype=pl.Int64),
            "qt_eleitores_biometria": pl.Series([230, 380, 380], dtype=pl.Int64),
            "biometria_coverage_pct": pl.Series([92.0, 95.0, 95.0], dtype=pl.Float64),
            "qt_eleitores_deficiencia": pl.Series([4, 9, 9], dtype=pl.Int64),
            "corresp_urna_swapped": pl.Series([False, True, False], dtype=pl.Boolean),
            "corresp_divergence_type": pl.Series([None, "SUBSTITUICAO", None], dtype=pl.String),
        }
    ).write_parquet(gold_dir / "gold_section_turn_summary.parquet")

    # 2. gold_municipality_turn_summary
    pl.DataFrame(
        {
            "election_year": pl.Series([2026, 2026, 2026], dtype=pl.Int16),
            "turn": pl.Series([1, 1, 2], dtype=pl.Int8),
            "uf": pl.Series(["AC", "SP", "SP"], dtype=pl.String),
            "municipio_code": pl.Series([1015, 71072, 71072], dtype=pl.Int32),
            "municipio_name": pl.Series(["RIO BRANCO", "SÃO PAULO", "SÃO PAULO"], dtype=pl.String),
            "section_count": pl.Series([1, 1, 1], dtype=pl.Int64),
            "closed_section_count": pl.Series([1, 1, 0], dtype=pl.Int64),
            "urna_swapped_count": pl.Series([0, 1, 0], dtype=pl.Int64),
            "clock_drift_section_count": pl.Series([0, 1, 0], dtype=pl.Int64),
            "qt_aptos": pl.Series([250, 400, 400], dtype=pl.Int64),
            "qt_comparecimento": pl.Series([200, 300, 280], dtype=pl.Int64),
            "qt_abstencoes": pl.Series([50, 100, 120], dtype=pl.Int64),
            "turnout_rate_pct": pl.Series([80.0, 75.0, 70.0], dtype=pl.Float64),
            "voter_cycles": pl.Series([198, 295, 275], dtype=pl.Int64),
            "total_events": pl.Series([1000, 1200, 900], dtype=pl.Int64),
            "biometric_attempt_events": pl.Series([220, 340, 310], dtype=pl.Int64),
            "biometric_recognized_events": pl.Series([180, 270, 250], dtype=pl.Int64),
            "manual_enable_events": pl.Series([8, 25, 18], dtype=pl.Int64),
            "inactivity_timeout_events": pl.Series([2, 5, 3], dtype=pl.Int64),
            "invalid_key_events": pl.Series([1, 4, 2], dtype=pl.Int64),
            "biometric_recognition_rate_pct": pl.Series([81.82, 79.41, 80.65], dtype=pl.Float64),
            "manual_enable_rate_pct": pl.Series([4.04, 8.47, 6.55], dtype=pl.Float64),
            "avg_observed_duration_sec": pl.Series([32400.0, None, 32400.0], dtype=pl.Float64),
            "qt_eleitores_perfil": pl.Series([250, 400, 400], dtype=pl.Int64),
            "qt_eleitores_biometria": pl.Series([230, 380, 380], dtype=pl.Int64),
            "biometria_coverage_pct": pl.Series([92.0, 95.0, 95.0], dtype=pl.Float64),
            "qt_eleitores_deficiencia": pl.Series([4, 9, 9], dtype=pl.Int64),
        }
    ).write_parquet(gold_dir / "gold_municipality_turn_summary.parquet")

    # 3. gold_event_distribution
    pl.DataFrame(
        {
            "event_code": pl.Series(
                ["VOTER_VOTE_COMPUTED", "BIOMETRIC_READ_ATTEMPT", "UNKNOWN_EVENT"], dtype=pl.String
            ),
            "turn": pl.Series([1, 1, 2], dtype=pl.Int8),
            "uf": pl.Series(["SP", "AC", "SP"], dtype=pl.String),
            "event_count": pl.Series([600, 220, 20], dtype=pl.Int64),
            "total_uf_events": pl.Series([1200, 1000, 900], dtype=pl.Int64),
            "percentage": pl.Series([50.0, 22.0, 2.22], dtype=pl.Float64),
            "clock_drift_count": pl.Series([10, 0, 0], dtype=pl.Int64),
        }
    ).write_parquet(gold_dir / "gold_event_distribution.parquet")

    # 4. gold_session_completeness
    pl.DataFrame(
        {
            "turn": pl.Series([1, 2], dtype=pl.Int8),
            "uf": pl.Series(["SP", "SP"], dtype=pl.String),
            "final_state": pl.Series(["CLOSED", "INCOMPLETE"], dtype=pl.String),
            "session_count": pl.Series([2, 1], dtype=pl.Int64),
            "total_sessions_uf": pl.Series([2, 1], dtype=pl.Int64),
            "state_share_pct": pl.Series([100.0, 100.0], dtype=pl.Float64),
            "completion_rate": pl.Series([100.0, 0.0], dtype=pl.Float64),
            "contingency_session_count": pl.Series([1, 0], dtype=pl.Int64),
            "total_voter_cycles": pl.Series([493, 275], dtype=pl.Int64),
            "avg_voter_cycles": pl.Series([246.5, 275.0], dtype=pl.Float64),
            "min_voter_cycles": pl.Series([198, 275], dtype=pl.Int32),
            "max_voter_cycles": pl.Series([295, 275], dtype=pl.Int32),
            "total_events": pl.Series([2200, 900], dtype=pl.Int64),
        }
    ).write_parquet(gold_dir / "gold_session_completeness.parquet")

    # 5. gold_biometric_attempts
    pl.DataFrame(
        {
            "turn": pl.Series([1, 1, 2], dtype=pl.Int8),
            "uf": pl.Series(["AC", "AC", "SP"], dtype=pl.String),
            "biometric_attempt_num": pl.Series([1, 2, 1], dtype=pl.Int8),
            "attempt_count": pl.Series([180, 40, 260], dtype=pl.Int64),
            "total_attempts_uf": pl.Series([220, 220, 310], dtype=pl.Int64),
            "percentage": pl.Series([81.82, 18.18, 83.87], dtype=pl.Float64),
            "cumulative_count": pl.Series([180, 220, 260], dtype=pl.Int64),
            "cumulative_share": pl.Series([81.82, 100.0, 83.87], dtype=pl.Float64),
        }
    ).write_parquet(gold_dir / "gold_biometric_attempts.parquet")

    # 6. Silver dim_election
    el_dir = silver_dir / "dim_election" / "election_year=2026"
    el_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "election_year": pl.Series([2026, 2026], dtype=pl.Int16),
            "turn": pl.Series([1, 2], dtype=pl.Int8),
            "election_label": pl.Series(
                ["Eleições Gerais 2026 — 1º Turno", "Eleições Gerais 2026 — 2º Turno"],
                dtype=pl.String,
            ),
            "election_date_turn1": pl.Series(["2026-10-04", "2026-10-04"], dtype=pl.String),
            "election_date_turn2": pl.Series(["2026-10-25", "2026-10-25"], dtype=pl.String),
            "cd_pleito_turn1": pl.Series([3220, 3220], dtype=pl.Int32),
        }
    ).write_parquet(el_dir / "part-0.parquet")

    # 7. Silver dim_cargo
    cg_dir = silver_dir / "dim_cargo"
    cg_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "cd_cargo": pl.Series([1, 3], dtype=pl.Int32),
            "ds_cargo": pl.Series(["PRESIDENTE", "GOVERNADOR"], dtype=pl.String),
        }
    ).write_parquet(cg_dir / "part-0.parquet")

    # 8. Silver dim_partido
    pt_dir = silver_dir / "dim_partido"
    pt_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "cd_partido": pl.Series([10, 13], dtype=pl.Int32),
            "sg_partido": pl.Series(["REP", "PT"], dtype=pl.String),
            "nm_partido": pl.Series(["REPUBLICANOS", "PARTIDO DOS TRABALHADORES"], dtype=pl.String),
        }
    ).write_parquet(pt_dir / "part-0.parquet")

    # 9. Silver fact_voting_session
    ses_dir = silver_dir / "fact_voting_session" / "election_year=2026" / "turn=1" / "uf=AC"
    ses_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "election_year": pl.Series([2026], dtype=pl.Int16),
            "turn": pl.Series([1], dtype=pl.Int8),
            "uf": pl.Series(["AC"], dtype=pl.String),
            "municipio_code": pl.Series([1015], dtype=pl.Int32),
            "zone_num": pl.Series([1], dtype=pl.Int16),
            "section_num": pl.Series([10], dtype=pl.Int32),
            "urna_serial": pl.Series(["02263093"], dtype=pl.String),
            "first_event_ts": pl.Series([ts_open]),
            "last_event_ts": pl.Series([ts_close]),
            "final_state": pl.Series(["CLOSED"], dtype=pl.String),
            "is_complete": pl.Series([True], dtype=pl.Boolean),
            "has_contingency": pl.Series([False], dtype=pl.Boolean),
            "voter_cycles": pl.Series([198], dtype=pl.Int32),
            "event_count": pl.Series([1000], dtype=pl.Int32),
            "state_machine_version": pl.Series(["1.0.0"], dtype=pl.String),
        }
    ).write_parquet(ses_dir / "part-0.parquet")

    return tmp_path
