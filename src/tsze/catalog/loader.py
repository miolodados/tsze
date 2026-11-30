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


_KNOWN_DISCOVERED_DESCRIPTIONS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "fact_urna_event": (
        "Um evento individual de log da urna eletrônica por turno e UF (~4,95 bilhões de linhas)",
        "Eventos semânticos individuais extraídos dos logs das urnas (ex.: VOTER_VOTE_COMPUTED, VOTER_ENABLED, BIOMETRIC_READ_ATTEMPT) com timestamp exato para análises intradia.",
        (
            "Tabela massiva (~13,4 GB): filtre sempre `turn`, `uf` e/ou `event_code`, exclua `clock_drift` quando disponível e nunca faça SELECT *.",
        ),
    ),
    "fact_urna_logs": (
        "Uma linha bruta de log da urna eletrônica (~7,98 bilhões de linhas)",
        "Logs brutos (Bronze) das urnas eletrônicas com PII redigida (<ID_REDACTED>). Prefira `fact_urna_event` (Silver) ou tabelas Gold sempre que possível.",
        ("Tabela massiva Bronze: aplique filtros seletivos de partição (`turn`, `uf`) e agregue antes de retornar.",),
    ),
    "fact_boletim_urna": (
        "Um registro de Boletim de Urna oficial por seção, cargo e partido/candidato (56/56 partições turn×uf completas)",
        "FONTE CANÔNICA E COMPLETA (Bronze) para resultados nominais, totais de votos por candidato/partido, vencedor e margem em todo o Brasil (1º e 2º turnos, 27 UFs + ZZ). Use `CD_CARGO_PERGUNTA = 1` (Presidente) e `DS_TIPO_VOTAVEL = 'Nominal'` (Title Case; outros valores: `'Branco'`, `'Nulo'`).",
        (
            "Prefira SEMPRE `fact_boletim_urna` (56/56 partições) em vez de `fact_votacao_secao` para resultados nacionais ou de 2º turno.",
            "Os valores exatos de `DS_TIPO_VOTAVEL` são `'Nominal'`, `'Branco'` e `'Nulo'` (não use `'NOMINAL'` em maiúsculas). Percentuais eleitorais oficiais do TSE dividem pelo total de votos válidos (`DS_TIPO_VOTAVEL = 'Nominal'`), não pelo comparecimento total.",
            "Tabela Bronze volumosa: filtre sempre por `turn`, `CD_CARGO_PERGUNTA` e/ou `uf` antes de agregar.",
        ),
    ),
    "fact_votacao_secao": (
        "Votação nominal por seção (PARCIAL no 2º turno — apenas 35 partições turn×uf)",
        "ATENÇÃO: contém apenas as UFs publicadas nos arquivos estaduais do 2º turno (incompleta para totais nacionais de Presidente no 2º turno). Para resultados nominais nacionais ou 2º turno, use SEMPRE `fact_boletim_urna`.",
        (
            "NÃO use para total nacional de Presidente ou 2º turno (faltam partições de UFs sem 2º turno estadual); use `fact_boletim_urna`.",
            "Tabela Bronze volumosa: filtre por `turn`, `uf` e cargo antes de agregar.",
        ),
    ),
}


def _first_parquet_file(directory: Path) -> Path | None:
    """Retorna o primeiro arquivo `.parquet` encontrado em profundidade (evita listar toda a árvore no Drive FUSE)."""
    stack = [directory]
    while stack:
        cur = stack.pop()
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        dirs: list[Path] = []
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix == ".parquet":
                return entry
            if entry.is_dir():
                dirs.append(entry)
        stack.extend(reversed(dirs))
    return None


def discover_catalog_tables(
    dataset_root: Path,
    catalog: Catalog,
    *,
    layers: tuple[str, ...] = ("gold", "silver", "bronze"),
) -> Catalog:
    """Descobre dinamicamente todas as tabelas Parquet em `gold/`, `silver/` e `bronze/`.

    Mantém integralmente as tabelas curadas já presentes em `catalog` e adiciona
    automaticamente quaisquer outros arquivos `.parquet` ou diretórios particionados
    (Hive) encontrados no disco, inspecionando apenas os metadados Parquet via DuckDB
    (`DESCRIBE`, sub-100ms sem ler os dados).
    """
    import duckdb

    root = Path(dataset_root).resolve()
    if not root.exists() or not root.is_dir():
        return catalog

    merged_tables: dict[str, TableSpec] = dict(catalog.tables)
    existing_globs = {t.parquet_glob for t in merged_tables.values()}
    candidates: list[tuple[str, str, str, Path]] = []  # (layer, name, relative_glob, sample_file)

    for layer in layers:
        layer_dir = root / layer
        if not layer_dir.exists() or not layer_dir.is_dir():
            continue
        for entry in sorted(layer_dir.iterdir(), key=lambda p: p.name):
            if entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix == ".parquet":
                name = entry.stem
                rel_glob = f"{layer}/{entry.name}"
                sample_file = entry
            elif entry.is_dir():
                sample_file = _first_parquet_file(entry)
                if sample_file is None:
                    continue
                name = entry.name
                rel_glob = f"{layer}/{entry.name}/**/*.parquet"
            else:
                continue

            if name in merged_tables or rel_glob in existing_globs:
                continue
            # Evita colisões entre camadas diferentes preservando o nome da camada
            if name in {c[1] for c in candidates}:
                name = f"{layer}_{name}"
            candidates.append((layer, name, rel_glob, sample_file))

    # Também descobre tabelas Bronze publicadas diretamente na raiz do dataset (ex.: data/fact_boletim_urna/)
    if "bronze" in layers:
        reserved = {"gold", "silver", "bronze"}
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            if entry.name.startswith(".") or entry.name in reserved:
                continue
            if entry.is_file() and entry.suffix == ".parquet":
                name = entry.stem
                rel_glob = entry.name
                sample_file = entry
            elif entry.is_dir():
                sample_file = _first_parquet_file(entry)
                if sample_file is None:
                    continue
                name = entry.name
                rel_glob = f"{entry.name}/**/*.parquet"
            else:
                continue
            if name in merged_tables or rel_glob in existing_globs or name in {c[1] for c in candidates}:
                continue
            candidates.append(("bronze", name, rel_glob, sample_file))

    if not candidates:
        return catalog

    con = duckdb.connect(":memory:")
    try:
        for layer, name, rel_glob, sample_file in candidates:
            # Inspeciona apenas 1 arquivo Parquet de amostra (+ colunas Hive no caminho) para ser <50ms mesmo no Drive FUSE
            abs_sample = sample_file.as_posix().replace("'", "''")
            try:
                rows = con.execute(
                    f"DESCRIBE SELECT * FROM read_parquet('{abs_sample}', hive_partitioning=true)"
                ).fetchall()
            except Exception:
                continue
            if not rows:
                continue

            cols = tuple(
                ColumnSpec(
                    name=str(r[0]),
                    dtype=str(r[1]),
                    description=f"Coluna `{r[0]}` ({r[1]}) descoberta na camada {layer}.",
                    nullable=(str(r[2]).upper() != "NO") if len(r) > 2 else True,
                    is_key=str(r[0]) in ("election_year", "turn", "uf"),
                )
                for r in rows
            )
            pk_guess = tuple(c.name for c in cols if c.is_key) or (cols[0].name,)
            meta = _KNOWN_DISCOVERED_DESCRIPTIONS.get(name)
            if meta is not None:
                grain, desc, lims = meta
            else:
                grain = f"Tabela da camada {layer} descoberta automaticamente ({rel_glob})"
                desc = (
                    f"Tabela `{name}` da camada `{layer}` do lakehouse TSE 2026. "
                    "Use `get_catalog(table_name=...)` para inspecionar colunas exatas antes de consultar."
                )
                lims = (
                    f"Tabela descoberta dinamicamente em `{rel_glob}`; aplique filtros de partição (`turn`, `uf`) para consultas rápidas.",
                )

            merged_tables[name] = TableSpec(
                name=name,
                layer=layer,
                parquet_glob=rel_glob,
                grain=grain,
                primary_key=pk_guess,
                description=desc,
                columns=cols,
                governance=SourceGovernance(
                    source_family=f"TSE / Miolo Dados ({layer}/{name})",
                    origin_url="https://dadosabertos.tse.jus.br",
                    redistribution_allowed=True,
                    attribution="Tribunal Superior Eleitoral (TSE) / Miolo Dados (tse-eleicoes-dados)",
                ),
                limitations=lims,
            )
    finally:
        con.close()

    return Catalog(
        dataset_handle=catalog.dataset_handle,
        dataset_version=catalog.dataset_version,
        schema_version=catalog.schema_version,
        election_year=catalog.election_year,
        license_name=catalog.license_name,
        source_repository=catalog.source_repository,
        tables=merged_tables,
        metrics=catalog.metrics,
        relations=catalog.relations,
        methodological_notes=catalog.methodological_notes,
    )
