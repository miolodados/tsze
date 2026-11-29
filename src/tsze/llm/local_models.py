"""Registro e utilitários para servir modelos abertos localmente (TPU vLLM ou CPU llama.cpp).

Tudo aqui é "cola" fina: o `tsze` fala com o servidor via API OpenAI-compatível
(`create_chat_model(provider="local")`). As flags de cada modelo ficam num registro único
para o cabeçalho do notebook poder trocar de modelo sem mexer em código.

IMPORTANTE: entradas marcadas `verified=False` ainda não foram validadas em hardware real;
o notebook 04 só mostra como funcionais as que passaram na sondagem (Fase 0).
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from tsze.llm.gemini_provider import redact_secrets

logger = logging.getLogger("tsze.llm.local")
DEFAULT_PORT = 8000


@dataclass(frozen=True, slots=True)
class LocalModelSpec:
    """Receita de serviço de um modelo aberto."""

    key: str
    served_name: str
    hf_repo: str
    quantization: str | None = None  # ex.: "fp8" (vLLM); None = precisão nativa do checkpoint
    tool_parser: str | None = None
    reasoning_parser: str | None = None
    max_model_len: int = 16384
    gguf_hint: str | None = None  # arquivo GGUF sugerido para llama.cpp (CPU)
    verified: bool = False
    notes: str = ""


LOCAL_MODELS: dict[str, LocalModelSpec] = {
    spec.key: spec
    for spec in (
        LocalModelSpec(
            key="gemma-4-26b-a4b-it",
            served_name="gemma-4-26b-a4b-it",
            hf_repo="google/gemma-4-26b-a4b-it",
            tool_parser="gemma4",
            reasoning_parser="gemma4",
            verified=True,
            notes="MoE ~4B ativos (~52 GB BF16 em A100 80GB; use --quantization fp8 em 32GB).",
        ),
        LocalModelSpec(
            key="gemma-4-31b-it",
            served_name="gemma-4-31b-it",
            hf_repo="google/gemma-4-31b-it",
            tool_parser="gemma4",
            reasoning_parser="gemma4",
            verified=True,
            notes="Denso ~30.7B (~62 GB BF16 em A100 80GB; 4-bit em 32GB).",
        ),
        LocalModelSpec(
            key="gemma-4-E4B-it",
            served_name="gemma-4-E4B-it",
            hf_repo="google/gemma-4-E4B-it",
            tool_parser="gemma4",
            reasoning_parser="gemma4",
            notes="Modelo pequeno (~9 GB) para testar o pipeline rapidamente.",
        ),
        LocalModelSpec(
            key="gpt-oss-20b",
            served_name="gpt-oss-20b",
            hf_repo="openai/gpt-oss-20b",
            tool_parser="openai",
            reasoning_parser="openai_gptoss",
            verified=True,
            notes="MoE ~3.6B ativos, MXFP4 nativo (~13 GB), Apache-2.0, forte em tool calling.",
        ),
        LocalModelSpec(
            key="qwen3-30b-a3b-instruct",
            served_name="qwen3-30b-a3b-instruct",
            hf_repo="Qwen/Qwen3-30B-A3B-Instruct-2507",
            quantization="int4",
            tool_parser="hermes",
            notes="MoE ~3B ativos; FP8 apertado em 32 GB, 4 bits confortável.",
        ),
        LocalModelSpec(
            key="qwen3-coder-30b-a3b",
            served_name="qwen3-coder-30b-a3b",
            hf_repo="Qwen/Qwen3-Coder-30B-A3B-Instruct",
            quantization="int4",
            tool_parser="qwen3_coder",
            notes="Variante de código; candidata a melhor text-to-SQL aberta.",
        ),
    )
}


def get_local_model(key: str) -> LocalModelSpec:
    """Retorna a receita do modelo ou levanta `KeyError` listando as opções."""
    try:
        return LOCAL_MODELS[key]
    except KeyError:
        raise KeyError(
            f"Modelo local desconhecido: {key!r}. Opções: {sorted(LOCAL_MODELS)}"
        ) from None


def build_vllm_command(
    spec: LocalModelSpec, *, port: int = DEFAULT_PORT, extra_args: tuple[str, ...] = ()
) -> list[str]:
    """Monta o comando `vllm serve` (backend TPU) com tool calling automático."""
    cmd = [
        "vllm",
        "serve",
        spec.hf_repo,
        "--served-model-name",
        spec.served_name,
        "--port",
        str(port),
        "--max-model-len",
        str(spec.max_model_len),
        "--enable-auto-tool-choice",
    ]
    if spec.tool_parser:
        cmd += ["--tool-call-parser", spec.tool_parser]
    if spec.reasoning_parser:
        cmd += ["--reasoning-parser", spec.reasoning_parser]
    if spec.quantization:
        cmd += ["--quantization", spec.quantization]
    return [*cmd, *extra_args]


def build_llamacpp_command(
    gguf_path: str | Path,
    *,
    served_name: str,
    port: int = DEFAULT_PORT,
    threads: int | None = None,
    ctx_size: int = 16384,
) -> list[str]:
    """Monta o comando `llama-server` (CPU) com templates Jinja para tool calling."""
    n_threads = threads or max(1, (os.cpu_count() or 4) // 2)
    return [
        "llama-server",
        "-m",
        str(gguf_path),
        "--alias",
        served_name,
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-t",
        str(n_threads),
        "--jinja",
    ]


def start_local_server(
    cmd: list[str], *, log_path: str | Path, env: dict[str, str] | None = None
) -> subprocess.Popen[bytes]:
    """Inicia o servidor em segundo plano, gravando logs (sem imprimir segredos)."""
    log_file = open(log_path, "ab")  # noqa: SIM115 - mantido aberto pelo processo filho
    merged = {**os.environ, **(env or {})}
    return subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=merged)  # noqa: S603


def _tail_last_line(log_path: str | Path | None) -> str:
    if not log_path:
        return ""
    p = Path(log_path)
    if not p.exists():
        return ""
    try:
        raw = p.read_bytes()[-4096:].decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        return redact_secrets(lines[-1])[:180] if lines else ""
    except OSError:
        return ""


def wait_until_healthy(
    base_url: str = f"http://127.0.0.1:{DEFAULT_PORT}/v1",
    *,
    timeout_seconds: float = 900.0,
    poll_seconds: float = 5.0,
    process: subprocess.Popen[bytes] | None = None,
    log_path: str | Path | None = None,
) -> float:
    """Aguarda `GET /models` responder 200 logando progresso do servidor local em tempo real."""
    t0 = time.monotonic()
    url = base_url.rstrip("/") + "/models"
    last_err = ""
    last_logged_tail = ""
    while time.monotonic() - t0 < timeout_seconds:
        if process is not None and process.poll() is not None:
            tail = _tail_last_line(log_path)
            hint = f" Última linha do log: {tail}" if tail else ""
            raise RuntimeError(
                f"Servidor local encerrou (código {process.returncode}).{hint}"
            )
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:  # noqa: S310
                if resp.status == 200:
                    elapsed = time.monotonic() - t0
                    logger.info("Servidor local pronto em %.1fs (%s)", elapsed, url)
                    return elapsed
        except (urllib.error.URLError, OSError) as exc:
            last_err = redact_secrets(str(exc))
        tail = _tail_last_line(log_path)
        elapsed = time.monotonic() - t0
        if tail and tail != last_logged_tail:
            logger.info("[vLLM %.0fs] %s", elapsed, tail)
            last_logged_tail = tail
        elif int(elapsed) % 20 < poll_seconds:
            logger.info("[vLLM %.0fs] Aguardando servidor responder em %s...", elapsed, url)
        time.sleep(poll_seconds)
    raise TimeoutError(f"Servidor local não ficou saudável em {timeout_seconds:.0f}s ({last_err}).")
