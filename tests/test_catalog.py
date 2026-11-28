"""Testes do catálogo semântico e governança das fontes (Phases 0 & 1)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from tsze.catalog import (
    DEFAULT_CATALOG_PATH,
    CatalogValidationError,
    load_default_catalog,
    parse_catalog_dict,
)


def test_default_catalog_loads_and_covers_all_9_mvp_views() -> None:
    catalog = load_default_catalog()
    assert catalog.dataset_handle == "daniellmattos/tse-eleicoes-dados-v2"
    assert catalog.dataset_version == "2.0.0"
    assert catalog.schema_version == "2026.2.0"
    assert catalog.license_name == "CC-BY-SA-4.0"

    expected = {
        "gold_section_turn_summary",
        "gold_municipality_turn_summary",
        "gold_event_distribution",
        "gold_session_completeness",
        "gold_biometric_attempts",
        "fact_voting_session",
        "dim_election",
        "dim_cargo",
        "dim_partido",
    }
    assert expected.issubset(catalog.allowed_tables)
    assert all(t.governance.redistribution_allowed for t in catalog.tables.values())


def test_catalog_rejects_inconsistent_or_non_redistributable_definitions() -> None:
    base = yaml.safe_load(Path(DEFAULT_CATALOG_PATH).read_text(encoding="utf-8"))

    # 1. Path traversal em parquet_glob
    bad_path = copy.deepcopy(base)
    bad_path["tables"][0]["parquet_glob"] = "../secret/*.parquet"
    with pytest.raises(CatalogValidationError, match="caminho inválido"):
        parse_catalog_dict(bad_path)

    # 2. redistribution_allowed = False
    bad_gov = copy.deepcopy(base)
    bad_gov["tables"][0]["governance"]["redistribution_allowed"] = False
    with pytest.raises(CatalogValidationError, match="redistribution_allowed=true"):
        parse_catalog_dict(bad_gov)

    # 3. Tabela duplicada
    dup_tbl = copy.deepcopy(base)
    dup_tbl["tables"].append(copy.deepcopy(dup_tbl["tables"][0]))
    with pytest.raises(CatalogValidationError, match="Tabela duplicada"):
        parse_catalog_dict(dup_tbl)

    # 4. Chave primária inexistente nas colunas
    bad_pk = copy.deepcopy(base)
    bad_pk["tables"][0]["primary_key"] = ["coluna_que_nao_existe"]
    with pytest.raises(CatalogValidationError, match="chaves primárias"):
        parse_catalog_dict(bad_pk)
