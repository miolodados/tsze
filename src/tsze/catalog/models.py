"""Modelos de dados do catálogo semântico do TS-Zé (Phase 1 — #2)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class SourceGovernance:
    """Metadados de proveniência e redistribuição de uma fonte pública do TSE."""

    source_family: str
    origin_url: str
    redistribution_allowed: bool
    attribution: str
    license_note: str = ""


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    """Definição semântica de uma coluna publicada."""

    name: str
    dtype: str
    description: str
    nullable: bool = True
    is_key: bool = False


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Definição de métrica analítica oficial e sua fórmula recomendada em SQL."""

    name: str
    table: str
    expression: str
    description: str
    caveat: str = ""


@dataclass(frozen=True, slots=True)
class RelationSpec:
    """Relacionamento documentado entre uma tabela do catálogo e outra visão autorizada."""

    from_table: str
    to_table: str
    join_keys: tuple[str, ...]
    cardinality: str
    description: str


@dataclass(frozen=True, slots=True)
class TableSpec:
    """Contrato completo de uma visão/tabela autorizada para consulta no DuckDB."""

    name: str
    layer: str
    parquet_glob: str
    grain: str
    primary_key: tuple[str, ...]
    description: str
    columns: tuple[ColumnSpec, ...]
    governance: SourceGovernance
    limitations: tuple[str, ...] = ()

    @property
    def column_names(self) -> tuple[str, ...]:
        """Retorna os nomes das colunas declaradas na tabela."""
        return tuple(c.name for c in self.columns)


@dataclass(frozen=True, slots=True)
class Catalog:
    """Catálogo semântico validado do dataset eleitoral versionado.

    Diagrama de responsabilidade:

        tse_2026.yml  --->  load_catalog()  --->  Catalog
                                                     |
                      +------------------------------+------------------------------+
                      |                              |                              |
                      v                              v                              v
              SQLPolicy.from_catalog        DuckDBExecutor(TEMP VIEWs)    Agent Prompt / Tools
    """

    dataset_handle: str
    dataset_version: str
    schema_version: str
    election_year: int
    license_name: str
    source_repository: str
    tables: dict[str, TableSpec] = field(default_factory=dict)
    metrics: tuple[MetricSpec, ...] = ()
    relations: tuple[RelationSpec, ...] = ()
    methodological_notes: tuple[str, ...] = ()

    @property
    def allowed_tables(self) -> frozenset[str]:
        """Conjunto imutável de nomes de views autorizadas para consultas SQL."""
        return frozenset(self.tables.keys())

    def get_table(self, name: str) -> TableSpec:
        """Retorna a definição de uma tabela ou lança KeyError se não estiver no catálogo."""
        return self.tables[name]

    def to_compact_summary(self) -> str:
        """Gera um resumo compacto e didático do catálogo para o agente ou usuário."""
        lines = [
            (
                f"Dataset pinado: {self.dataset_handle} "
                f"(versão {self.dataset_version}, esquema {self.schema_version})"
            ),
            f"Licença: {self.license_name} | Ano: {self.election_year}",
            "",
            "Tabelas autorizadas (use preferencialmente a camada Gold para consultas rápidas):",
        ]
        for tbl in self.tables.values():
            max_cols = 12 if tbl.layer == "gold" else 8
            shown_cols = tbl.columns[:max_cols]
            cols_preview = ", ".join(f"{c.name} ({c.dtype})" for c in shown_cols)
            if len(tbl.columns) > max_cols:
                cols_preview += f", ... (+{len(tbl.columns) - max_cols} colunas; use get_catalog(table_name='{tbl.name}'))"
            pk_str = ", ".join(tbl.primary_key)
            lines.append(f"- {tbl.name} [{tbl.layer.upper()}] | grão: {tbl.grain} | PK: ({pk_str})")
            lines.append(f"  Descrição: {tbl.description}")
            lines.append(f"  Colunas: {cols_preview}")
            if tbl.limitations:
                lines.append(f"  Limitações: {'; '.join(tbl.limitations)}")
        if self.metrics:
            lines.append("")
            lines.append("Métricas recomendadas:")
            for m in self.metrics:
                lines.append(f"- {m.name} ({m.table}): {m.expression} — {m.description}")
        if self.relations:
            lines.append("")
            lines.append("Relacionamentos principais:")
            for r in self.relations:
                jk = ", ".join(r.join_keys)
                lines.append(f"- {r.from_table} -> {r.to_table} em ({jk}) [{r.cardinality}]")
        return "\n".join(lines)
