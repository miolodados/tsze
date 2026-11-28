"""Carregamento e validação estrita do catálogo semântico do TS-Zé."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from tsze.catalog.models import (
    Catalog,
    ColumnSpec,
    MetricSpec,
    RelationSpec,
    SourceGovernance,
    TableSpec,
)

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "tse_2026.yml"
VALID_LAYERS = frozenset({"gold", "silver", "bronze"})


class CatalogValidationError(ValueError):
    """Erro lançado quando o YAML do catálogo viola alguma regra estrutural ou de contrato."""


def _require_non_empty_str(mapping: dict[str, Any], key: str, ctx: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val.strip():
        raise CatalogValidationError(f"Campo obrigatório '{key}' ausente ou vazio em {ctx}.")
    return val.strip()


def _validate_relative_parquet_glob(glob_pattern: str, table_name: str) -> str:
    """Impede path traversal ou caminhos absolutos nos globs declarados pelo catálogo."""
    raw = glob_pattern.strip()
    if not raw or raw.startswith("/") or "\\" in raw:
        raise CatalogValidationError(
            f"Tabela '{table_name}': parquet_glob deve ser relativo e POSIX ({raw!r})."
        )
    parts = PurePosixPath(raw).parts
    if any(p in ("", ".", "..") for p in parts):
        raise CatalogValidationError(
            f"Tabela '{table_name}': caminho inválido em parquet_glob ({raw!r})."
        )
    if not raw.endswith(".parquet"):
        raise CatalogValidationError(
            f"Tabela '{table_name}': parquet_glob deve apontar para arquivos .parquet ({raw!r})."
        )
    return raw


def parse_catalog_dict(data: dict[str, Any]) -> Catalog:
    """Valida e materializa um dicionário carregado do YAML em um objeto `Catalog` imutável."""
    if not isinstance(data, dict):
        raise CatalogValidationError("O conteúdo raiz do catálogo deve ser um mapeamento YAML.")

    dataset_handle = _require_non_empty_str(data, "dataset_handle", "raiz")
    dataset_version = _require_non_empty_str(data, "dataset_version", "raiz")
    schema_version = _require_non_empty_str(data, "schema_version", "raiz")
    license_name = _require_non_empty_str(data, "license_name", "raiz")
    source_repository = _require_non_empty_str(data, "source_repository", "raiz")

    election_year = data.get("election_year")
    if not isinstance(election_year, int) or election_year < 2000:
        raise CatalogValidationError("Campo 'election_year' deve ser um inteiro válido.")

    raw_tables = data.get("tables")
    if not isinstance(raw_tables, list) or not raw_tables:
        raise CatalogValidationError("O catálogo deve declarar ao menos uma tabela em 'tables'.")

    tables: dict[str, TableSpec] = {}
    for idx, t_raw in enumerate(raw_tables):
        ctx = f"tables[{idx}]"
        if not isinstance(t_raw, dict):
            raise CatalogValidationError(f"{ctx} deve ser um dicionário.")
        name = _require_non_empty_str(t_raw, "name", ctx)
        if name in tables:
            raise CatalogValidationError(f"Tabela duplicada no catálogo: '{name}'.")

        layer = _require_non_empty_str(t_raw, "layer", name).lower()
        if layer not in VALID_LAYERS:
            raise CatalogValidationError(
                f"Tabela '{name}': camada inválida {layer!r}; esperado {sorted(VALID_LAYERS)}."
            )

        parquet_glob = _validate_relative_parquet_glob(
            _require_non_empty_str(t_raw, "parquet_glob", name), name
        )
        grain = _require_non_empty_str(t_raw, "grain", name)
        description = _require_non_empty_str(t_raw, "description", name)

        raw_cols = t_raw.get("columns")
        if not isinstance(raw_cols, list) or not raw_cols:
            raise CatalogValidationError(f"Tabela '{name}' deve definir ao menos uma coluna.")

        seen_cols: set[str] = set()
        col_specs: list[ColumnSpec] = []
        for c_idx, c_raw in enumerate(raw_cols):
            c_ctx = f"{name}.columns[{c_idx}]"
            if not isinstance(c_raw, dict):
                raise CatalogValidationError(f"{c_ctx} deve ser um dicionário.")
            cname = _require_non_empty_str(c_raw, "name", c_ctx)
            if cname in seen_cols:
                raise CatalogValidationError(f"Coluna duplicada '{cname}' na tabela '{name}'.")
            seen_cols.add(cname)
            cdtype = _require_non_empty_str(c_raw, "dtype", c_ctx)
            cdesc = _require_non_empty_str(c_raw, "description", c_ctx)
            col_specs.append(
                ColumnSpec(
                    name=cname,
                    dtype=cdtype,
                    description=cdesc,
                    nullable=bool(c_raw.get("nullable", True)),
                    is_key=bool(c_raw.get("is_key", False)),
                )
            )

        pk_raw = t_raw.get("primary_key")
        if not isinstance(pk_raw, list) or not pk_raw:
            raise CatalogValidationError(f"Tabela '{name}' deve declarar 'primary_key'.")
        pk = tuple(str(k).strip() for k in pk_raw)
        missing_pk = [k for k in pk if k not in seen_cols]
        if missing_pk:
            raise CatalogValidationError(
                f"Tabela '{name}': chaves primárias não encontradas nas colunas: {missing_pk}."
            )

        gov_raw = t_raw.get("governance")
        if not isinstance(gov_raw, dict):
            raise CatalogValidationError(f"Tabela '{name}' deve declarar 'governance'.")
        redist_allowed = gov_raw.get("redistribution_allowed")
        if redist_allowed is not True:
            raise CatalogValidationError(
                f"Tabela '{name}': somente fontes com redistribution_allowed=true "
                "podem integrar o catálogo público."
            )
        gov = SourceGovernance(
            source_family=_require_non_empty_str(gov_raw, "source_family", f"{name}.governance"),
            origin_url=_require_non_empty_str(gov_raw, "origin_url", f"{name}.governance"),
            redistribution_allowed=True,
            attribution=_require_non_empty_str(gov_raw, "attribution", f"{name}.governance"),
            license_note=str(gov_raw.get("license_note", "")).strip(),
        )

        limitations_raw = t_raw.get("limitations") or []
        if not isinstance(limitations_raw, list):
            raise CatalogValidationError(f"Tabela '{name}': 'limitations' deve ser uma lista.")

        tables[name] = TableSpec(
            name=name,
            layer=layer,
            parquet_glob=parquet_glob,
            grain=grain,
            primary_key=pk,
            description=description,
            columns=tuple(col_specs),
            governance=gov,
            limitations=tuple(str(x).strip() for x in limitations_raw if str(x).strip()),
        )

    # Valida métricas declaradas
    metrics: list[MetricSpec] = []
    seen_metrics: set[str] = set()
    for m_idx, m_raw in enumerate(data.get("metrics") or []):
        m_ctx = f"metrics[{m_idx}]"
        mname = _require_non_empty_str(m_raw, "name", m_ctx)
        if mname in seen_metrics:
            raise CatalogValidationError(f"Métrica duplicada: '{mname}'.")
        seen_metrics.add(mname)
        mtable = _require_non_empty_str(m_raw, "table", m_ctx)
        if mtable not in tables:
            raise CatalogValidationError(
                f"Métrica '{mname}' referencia tabela inexistente '{mtable}'."
            )
        metrics.append(
            MetricSpec(
                name=mname,
                table=mtable,
                expression=_require_non_empty_str(m_raw, "expression", m_ctx),
                description=_require_non_empty_str(m_raw, "description", m_ctx),
                caveat=str(m_raw.get("caveat", "")).strip(),
            )
        )

    # Valida relacionamentos declarados
    relations: list[RelationSpec] = []
    for r_idx, r_raw in enumerate(data.get("relations") or []):
        r_ctx = f"relations[{r_idx}]"
        from_t = _require_non_empty_str(r_raw, "from_table", r_ctx)
        to_t = _require_non_empty_str(r_raw, "to_table", r_ctx)
        if from_t not in tables or to_t not in tables:
            raise CatalogValidationError(
                f"Relacionamento {r_ctx} referencia tabela ausente ({from_t} -> {to_t})."
            )
        join_keys = tuple(str(k).strip() for k in (r_raw.get("join_keys") or []))
        if not join_keys:
            raise CatalogValidationError(f"Relacionamento {r_ctx} deve informar 'join_keys'.")
        relations.append(
            RelationSpec(
                from_table=from_t,
                to_table=to_t,
                join_keys=join_keys,
                cardinality=_require_non_empty_str(r_raw, "cardinality", r_ctx),
                description=_require_non_empty_str(r_raw, "description", r_ctx),
            )
        )

    notes = tuple(
        str(n).strip() for n in (data.get("methodological_notes") or []) if str(n).strip()
    )

    return Catalog(
        dataset_handle=dataset_handle,
        dataset_version=dataset_version,
        schema_version=schema_version,
        election_year=election_year,
        license_name=license_name,
        source_repository=source_repository,
        tables=tables,
        metrics=tuple(metrics),
        relations=tuple(relations),
        methodological_notes=notes,
    )


def load_catalog(path: Path) -> Catalog:
    """Carrega e valida um arquivo YAML de catálogo semântico."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parse_catalog_dict(raw)


def load_default_catalog() -> Catalog:
    """Carrega o catálogo oficial canônico das Eleições 2026 embutido no pacote `tsze`."""
    return load_catalog(DEFAULT_CATALOG_PATH)
