"""Subpacote de catálogo semântico do TS-Zé."""

from tsze.catalog.loader import (
    DEFAULT_CATALOG_PATH,
    CatalogValidationError,
    load_catalog,
    discover_catalog_tables,
    load_default_catalog,
    parse_catalog_dict,
)
from tsze.catalog.models import (
    Catalog,
    ColumnSpec,
    MetricSpec,
    RelationSpec,
    SourceGovernance,
    TableSpec,
)

__all__ = [
    "Catalog",
    "CatalogValidationError",
    "ColumnSpec",
    "DEFAULT_CATALOG_PATH",
    "MetricSpec",
    "RelationSpec",
    "SourceGovernance",
    "TableSpec",
    "load_catalog",
    "discover_catalog_tables",
    "load_default_catalog",
    "parse_catalog_dict",
]
