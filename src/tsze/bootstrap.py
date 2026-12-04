"""Inicialização simplificada (1 chamada) do TS-Zé com LLM local ou Gemini em notebooks."""

from __future__ import annotations

import importlib.util
import logging
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from tsze.agent.loop import AgentConfig, TSZeAgent
from tsze.catalog.loader import load_default_catalog
from tsze.execution.duckdb_executor import DuckDBExecutor
from tsze.execution.models import ExecutionLimits
from tsze.execution.staging import stage_kaggle_subset
from tsze.llm.chat_model import create_chat_model
from tsze.llm.local_models import (
    DEFAULT_PORT,
    build_vllm_command,
    get_local_model,
    start_local_server,
    wait_until_healthy,
)
from tsze.logging_utils import enable_logging

logger = logging.getLogger("tsze.bootstrap")

DEFAULT_DATASET_CANDIDATES: tuple[str, ...] = (
    "/content/tse-eleicoes-dados/data",
    "/content/drive/MyDrive/tse-eleicoes-dados/data",
    "/kaggle/input/tse-eleicoes-dados-v2",
    "/kaggle/input/datasets/daniellmattos/tse-eleicoes-dados-v2",
    "/content/tse-data",
)


def _detect_gpu_vram_gb() -> tuple[str, float]:
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if smi:
            name, mib = [x.strip() for x in smi.splitlines()[0].split(",")]
            return name, float(mib) / 1024.0
    except Exception:
        pass
    return "", 0.0


def _resolve_dataset_root(
    dataset_root: str | Path | None,
    *,
    include_silver_facts: bool = False,
    download_full_kaggle: bool = False,
    kaggle_handle: str = "daniellmattos/tse-eleicoes-dados-v2",
) -> Path:
    if download_full_kaggle:
        import kagglehub

        logger.info("Baixando dataset completo do Kaggle (%s) para o SSD local...", kaggle_handle)
        downloaded = Path(kagglehub.dataset_download(kaggle_handle))
        logger.info("Dataset completo pronto em %s", downloaded)
        return downloaded

    candidates = [
        str(dataset_root) if dataset_root else None,
        os.getenv("TSZE_DATASET_ROOT"),
        *DEFAULT_DATASET_CANDIDATES,
    ]
    found = next(
        (Path(p) for p in candidates if p and Path(p).exists() and (Path(p) / "gold").exists()),
        None,
    )
    if found is not None:
        if include_silver_facts and found == Path("/content/tse-data"):
            stage_kaggle_subset(
                kaggle_handle,
                found,
                load_default_catalog(),
                include_silver_facts=True,
            )
        return found
    fallback = Path("/content/tse-data")
    scope = "Gold+dims+Silver" if include_silver_facts else "Gold+dims"
    logger.info("Dataset não encontrado localmente; baixando %s para %s...", scope, fallback)
    stage_kaggle_subset(
        kaggle_handle,
        fallback,
        load_default_catalog(),
        include_silver_facts=include_silver_facts,
    )
    return fallback


def start_local_agent(
    *,
    model: str = "gemma-4-31b-it",
    backend: str = "auto",
    quantization: str = "auto",
    dataset_root: str | Path | None = None,
    port: int = DEFAULT_PORT,
    include_thoughts: bool = True,
    thinking_level: str | None = None,
    discover_all_tables: bool = True,
    prefer_interactive_charts: bool = False,
    enable_skills: bool = True,
    include_silver_facts: bool = False,
    download_full_kaggle: bool = False,
    verbose: bool = True,
    log_path: str | Path = "/content/vllm_tsze.log",
    memory_limit: str = "24GB",
    timeout_seconds: float = 600.0,
    max_rows: int = 5000,
    max_result_bytes: int = 2_000_000,
    max_iterations: int = 40,
    max_tool_calls: int = 50,
    max_sql_repairs: int = 8,
    max_duration_seconds: float = 1800.0,
    max_output_tokens: int = 8192,
) -> TSZeAgent:
    """Configura logs, DuckDB multi-camada, servidor vLLM local (ou Gemini) e retorna `TSZeAgent`.

    Ideal para notebooks Colab/Kaggle: substitui ~100 linhas de boilerplate por uma única chamada.
    Defina `prefer_interactive_charts=True` para ativar a diretriz de prosa enxuta acompanhada
    de gráficos interativos (`ztd-charts` + mapa do Brasil `brazil_map`) via skills sob demanda.
    Use `tsze.close()` ao finalizar para encerrar DuckDB e o processo do servidor local.
    """
    if verbose:
        enable_logging(level="INFO", tsze_level="DEBUG", vllm_level="INFO", httpx_level="INFO")

    gpu_name, vram_gb = _detect_gpu_vram_gb()
    if gpu_name:
        logger.info("GPU detectada: %s (%.1f GB VRAM)", gpu_name, vram_gb)

    resolved_backend = backend
    if resolved_backend == "auto":
        if vram_gb > 0:
            resolved_backend = "gpu-vllm"
        elif os.getenv("PJRT_DEVICE") == "TPU" or importlib.util.find_spec("torch_xla") is not None:
            resolved_backend = "tpu-vllm"
        else:
            resolved_backend = "cpu-llamacpp"
    logger.info(
        "Backend resolvido: %s | Modelo: %s | prefer_interactive_charts=%s",
        resolved_backend,
        model,
        prefer_interactive_charts,
    )

    root = _resolve_dataset_root(
        dataset_root,
        include_silver_facts=include_silver_facts,
        download_full_kaggle=download_full_kaggle,
    )
    catalog = load_default_catalog()
    executor = DuckDBExecutor(
        dataset_root=root,
        catalog=catalog,
        limits=ExecutionLimits(
            memory_limit=memory_limit,
            threads=min(24, os.cpu_count() or 4),
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
            max_result_bytes=max_result_bytes,
        ),
        require_all_tables=False,
        discover_all_tables=discover_all_tables,
    )
    logger.info(
        "DuckDB pronto em %s (%d views registradas: %s)",
        root,
        len(executor.registered_views),
        ", ".join(sorted(executor.registered_views)),
    )

    server_proc = None
    base_url = f"http://127.0.0.1:{port}/v1"
    if resolved_backend == "gemini-api":
        chat_model = create_chat_model(
            model=model,
            provider="gemini",
            include_thoughts=include_thoughts,
            thinking_level=thinking_level,
            max_output_tokens=max_output_tokens,
            timeout=timeout_seconds,
            max_retries=3,
        )
    elif resolved_backend in ("gpu-vllm", "tpu-vllm"):
        if importlib.util.find_spec("vllm") is None:
            logger.info("Instalando vllm...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm"])
        alive = False
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=2) as resp:  # noqa: S310
                alive = resp.status == 200
        except Exception:
            alive = False
        if not alive:
            spec = get_local_model(model)
            extra = ["--gpu-memory-utilization", "0.90"]
            if quantization == "fp8" or (quantization == "auto" and 0 < vram_gb < 60):
                extra.extend(["--quantization", "fp8"])
            elif quantization not in ("auto", "none"):
                extra.extend(["--quantization", quantization])
            cmd = build_vllm_command(spec, port=port, extra_args=tuple(extra))
            logger.info("Iniciando vLLM: %s (log em %s)", " ".join(cmd), log_path)
            server_proc = start_local_server(cmd, log_path=log_path)
            wait_until_healthy(base_url, timeout_seconds=900.0, process=server_proc, log_path=log_path)
        else:
            logger.info("Reutilizando servidor vLLM já ativo em %s", base_url)
        chat_model = create_chat_model(
            model=model,
            provider="local",
            base_url=base_url,
            include_thoughts=include_thoughts,
            max_output_tokens=max_output_tokens,
            timeout=timeout_seconds,
            max_retries=5,
        )
    else:
        raise RuntimeError(
            "Sem GPU/TPU detectado para vLLM; defina backend='gemini-api' ou inicie llama-server em :8000."
        )

    agent = TSZeAgent(
        catalog=executor.catalog,
        executor=executor,
        chat_model=chat_model,
        config=AgentConfig(
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
            max_sql_repairs=max_sql_repairs,
            max_duration_seconds=max_duration_seconds,
            retry_budget_seconds=1200.0,
            prefer_interactive_charts=prefer_interactive_charts,
            enable_skills=enable_skills,
        ),
    )
    agent._server_proc = server_proc
    return agent


iniciar_local = start_local_agent
