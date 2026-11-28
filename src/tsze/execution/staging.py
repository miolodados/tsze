"""Cópia mínima do dataset para disco local (apenas as tabelas que o catálogo usa).

O demo do TS-Zé usa 9 tabelas (5 Gold + 4 Silver), uma fração dos 49 GB do lakehouse.
Esta rotina copia só os Parquets cobertos por `table.parquet_glob`, preservando caminhos
relativos, para um destino LOCAL (NVMe do Colab). Nunca escreve no Google Drive.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from tsze.catalog.models import Catalog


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
