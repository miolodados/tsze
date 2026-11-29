"""TS-Zé (`tsze`) — Copiloto analítico seguro e reproduzível para dados públicos do TSE (2026).

Arquitetura em camadas (visão geral):

    Pergunta (pt-BR)
          |
          v
    [ tsze.agent ]  --->  [ tsze.llm (Gemini / Mock) ]
          |
          v  (exclusivamente via ferramentas controladas)
    [ tsze.catalog ]  -->  [ tsze.sql (AST Validator) ]  -->  [ tsze.execution (DuckDB) ]
                                                                          |
                                                                          v (read-only)
                                                      [ daniellmattos/tse-eleicoes-dados-v2 ]
"""

from tsze.agent.charts import ChartError, ChartImage, ChartSpec
from tsze.bootstrap import iniciar_local, start_local_agent
from tsze.logging_utils import enable_logging
from tsze.agent.loop import AgentAnswer, AgentConfig, AnswerStatus, TSZeAgent
from tsze.agent.render import render_answer_html
from tsze.agent.tracing import langsmith_status
from tsze.benchmark.models import BenchmarkCase, BenchmarkReport, CaseCategory, CaseResult
from tsze.benchmark.runner import BenchmarkRunner, load_default_benchmark_cases
from tsze.catalog.loader import CatalogValidationError, load_catalog, load_default_catalog
from tsze.catalog.models import (
    Catalog,
    ColumnSpec,
    MetricSpec,
    RelationSpec,
    SourceGovernance,
    TableSpec,
)
from tsze.execution.duckdb_executor import DuckDBExecutor
from tsze.execution.models import ExecutionError, ExecutionLimits, QueryResult
from tsze.guidelines.methodology import get_methodological_guidelines
from tsze.llm.chat_model import create_chat_model, extract_thoughts, extract_visible_text
from tsze.llm.gemini_provider import GeminiConfig, GeminiProvider, resolve_gemini_api_key
from tsze.llm.mock_provider import MockLLMProvider
from tsze.llm.protocol import (
    FinishReason,
    LLMAuthError,
    LLMError,
    LLMMalformedResponseError,
    LLMProvider,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)
from tsze.sql.policy import SQLPolicy
from tsze.sql.validator import SQLValidationError, SQLValidator, ValidatedQuery

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AgentAnswer",
    "AgentConfig",
    "AnswerStatus",
    "BenchmarkCase",
    "BenchmarkReport",
    "BenchmarkRunner",
    "CaseCategory",
    "CaseResult",
    "Catalog",
    "CatalogValidationError",
    "ChartError",
    "ChartImage",
    "ChartSpec",
    "enable_logging",
    "iniciar_local",
    "start_local_agent",
    "ColumnSpec",
    "DuckDBExecutor",
    "ExecutionError",
    "ExecutionLimits",
    "FinishReason",
    "GeminiConfig",
    "GeminiProvider",
    "LLMAuthError",
    "LLMError",
    "LLMMalformedResponseError",
    "LLMProvider",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "Message",
    "MetricSpec",
    "MockLLMProvider",
    "QueryResult",
    "RelationSpec",
    "SQLPolicy",
    "SQLValidationError",
    "SQLValidator",
    "SourceGovernance",
    "TSZeAgent",
    "TableSpec",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "ValidatedQuery",
    "create_chat_model",
    "extract_thoughts",
    "extract_visible_text",
    "get_methodological_guidelines",
    "langsmith_status",
    "load_catalog",
    "discover_catalog_tables",
    "load_default_catalog",
    "load_default_benchmark_cases",
    "render_answer_html",
    "resolve_gemini_api_key",
]
