"""Observabilidade opcional com LangSmith (`@traceable`) para o agente TS-Zé.

Diagrama da árvore de spans quando `LANGSMITH_TRACING=true`:

    [chain] tsze.agent.ask(question)
       ├── [llm]   ChatGoogleGenerativeAI (prompt, tokens, latência — sem PII)
       ├── [tool]  tsze.tool.get_catalog
       ├── [tool]  tsze.duckdb.run_query (AST validado + SQL exato)
       └── [llm]   ChatGoogleGenerativeAI (síntese final verificável)

Por privacidade, o tracing fica **desligado por padrão** e jamais registra chaves de API.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

try:
    from langsmith import traceable as _ls_traceable

    traceable: Any = _ls_traceable
except ImportError:  # pragma: no cover - fallback caso langsmith não esteja instalado

    def _noop_traceable(*_args: Any, **_kwargs: Any) -> Callable[[F], F]:
        """Decorator no-op seguro quando o extra `langsmith` não está instalado."""

        def _decorator(func: F) -> F:
            return func

        return _decorator

    traceable = _noop_traceable


def langsmith_status() -> dict[str, object]:
    """Informa o estado atual do tracing LangSmith sem expor qualquer segredo."""
    enabled = os.getenv("LANGSMITH_TRACING", "").strip().lower() in {"1", "true", "yes"}
    has_key = bool(os.getenv("LANGSMITH_API_KEY", "").strip())
    project = os.getenv("LANGSMITH_PROJECT", "tsze-eleicoes-2026").strip() or "tsze-eleicoes-2026"
    return {
        "tracing_enabled": enabled and has_key,
        "flag_enabled": enabled,
        "api_key_configured": has_key,
        "project": project,
    }
