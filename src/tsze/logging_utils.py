"""Configuração centralizada de logs em tempo real (TS-Zé, vLLM, HTTPX, LangChain, LangSmith)."""

from __future__ import annotations

import logging
import os
import sys


def enable_logging(
    *,
    level: str | int = "INFO",
    tsze_level: str | int = "DEBUG",
    vllm_level: str | int = "INFO",
    httpx_level: str | int = "INFO",
) -> None:
    """Ativa logs verbosos em tempo real para acompanhar vLLM, TS-Zé, HTTPX, LangChain e LangSmith."""
    os.environ["VLLM_CONFIGURE_LOGGING"] = "1"
    os.environ["VLLM_LOGGING_LEVEL"] = (
        vllm_level if isinstance(vllm_level, str) else logging.getLevelName(vllm_level)
    )

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    logging.getLogger("tsze").setLevel(tsze_level)
    logging.getLogger("vllm").setLevel(vllm_level)
    logging.getLogger("httpx").setLevel(httpx_level)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(level)
    logging.getLogger("langchain_core").setLevel(level)
    logging.getLogger("langchain_openai").setLevel(level)
    logging.getLogger("langgraph").setLevel(level)
    logging.getLogger("langsmith").setLevel(level)
