"""Cópia mínima do dataset para disco local (apenas as tabelas que o catálogo usa).

O demo do TS-Zé usa 9 tabelas (5 Gold + 4 Silver), uma fração dos 49 GB do lakehouse.
Esta rotina copia só os Parquets cobertos por `table.parquet_glob`, preservando caminhos
relativos, para um destino LOCAL (NVMe do Colab). Nunca escreve no Google Drive.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tsze.catalog.models import Catalog


def _catalog_root_prefixes(catalog: Catalog, *, include_silver_facts: bool = True) -> list[str]:
    """Extrai os diretórios raiz de cada `parquet_glob` (ex.: `gold`, `silver/dim_cargo`)."""
    prefixes: list[str] = []
    for table in catalog.tables.values():
        if not include_silver_facts and table.layer == "silver" and table.name.startswith("fact_"):
            continue
        parts = table.parquet_glob.split("/")
        root = parts[0] if parts[0] == "gold" else "/".join(parts[:2])
        if root and root not in prefixes:
            prefixes.append(root)
    return prefixes


def stage_kaggle_subset(
    dataset_handle: str,
    dst_root: str | Path,
    catalog: Catalog,
    *,
    max_workers: int = 16,
    include_silver_facts: bool = False,
) -> dict[str, int]:
    """Baixa do Kaggle público APENAS as tabelas do catálogo (~50 MB Gold+dims por padrão)."""
    import kagglehub
    from kagglesdk import KaggleClient
    from kagglesdk.datasets.types.dataset_api_service import ApiListTreeDatasetFilesRequest

    dst = Path(dst_root).resolve()
    if "/content/drive" in dst.as_posix():
        raise ValueError("O destino não pode ficar no Google Drive; use o disco local.")
    dst.mkdir(parents=True, exist_ok=True)
    owner_slug, dataset_slug = dataset_handle.split("/", 1)

    rel_paths: list[str] = []
    with KaggleClient() as client:
        queue = _catalog_root_prefixes(catalog, include_silver_facts=include_silver_facts)
        while queue:
            cur = queue.pop(0)
            req = ApiListTreeDatasetFilesRequest()
            req.owner_slug = owner_slug
            req.dataset_slug = dataset_slug
            req.path = cur
            req.page_size = 500
            tree = client.datasets.dataset_api_client.list_tree_dataset_files(req)
            for d in tree.directories or []:
                queue.append(f"{cur}/{d.name}")
            for f in tree.files or []:
                if f.name.endswith(".parquet"):
                    rel_paths.append(f"{cur}/{f.name}")

    stats = {"files": 0, "bytes": 0, "skipped": 0}

    def _fetch(rel: str) -> tuple[int, int]:
        target = dst / rel
        if target.exists() and target.stat().st_size > 0:
            return (0, 1)
        target.parent.mkdir(parents=True, exist_ok=True)
        local_p = kagglehub.dataset_download(dataset_handle, path=rel)
        tmp = target.with_suffix(target.suffix + ".part")
        shutil.copyfile(local_p, tmp)
        tmp.replace(target)
        return (target.stat().st_size, 0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for size, skipped in pool.map(_fetch, rel_paths):
            if skipped:
                stats["skipped"] += 1
            else:
                stats["files"] += 1
                stats["bytes"] += size
    return stats


def stage_dataset_subset(
    src_root: str | Path,
    dst_root: str | Path,
    catalog: Catalog,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """Copia os Parquets das tabelas do catálogo de `src_root` para `dst_root`.

    Retorna `{"tables": n, "files": n, "bytes": n, "skipped": n}`. Arquivos já presentes
    com o mesmo tamanho são pulados (idempotente). Levanta `FileNotFoundError` se alguma
    tabela do catálogo não tiver nenhum Parquet na origem.
    """
    src = Path(src_root).resolve()
    dst = Path(dst_root).resolve()
    if "/content/drive" in dst.as_posix():
        raise ValueError("O destino não pode ficar no Google Drive; use o disco local.")
    if not src.exists():
        raise FileNotFoundError(f"Origem não encontrada: {src}")
    dst.mkdir(parents=True, exist_ok=True)

    stats = {"tables": 0, "files": 0, "bytes": 0, "skipped": 0}
    for table in catalog.tables.values():
        matches = [p for p in src.glob(table.parquet_glob) if p.is_file()]
        if not matches:
            raise FileNotFoundError(f"Sem Parquet para '{table.name}' ({table.parquet_glob}).")
        for file in matches:
            rel = file.relative_to(src)
            target = dst / rel
            size = file.stat().st_size
            if target.exists() and target.stat().st_size == size:
                stats["skipped"] += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".part")
            shutil.copyfile(file, tmp)
            tmp.replace(target)
            stats["files"] += 1
            stats["bytes"] += size
        stats["tables"] += 1
        if progress:
            progress(f"{table.name}: {len(matches)} arquivo(s)")
    return stats
