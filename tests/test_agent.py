"""Testes do loop de agente, ferramentas e respostas reproduzíveis (Phase 4 — #5)."""

from __future__ import annotations

from pathlib import Path

from tsze.agent import AgentConfig, AnswerStatus, TSZeAgent
from tsze.benchmark import BenchmarkRunner
from tsze.catalog import load_default_catalog
from tsze.execution import DuckDBExecutor
from tsze.llm import MockLLMProvider, ToolCall


def test_agent_answerable_flow_preserves_exact_executed_sql(mini_dataset_root: Path) -> None:
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall("c1", "get_catalog", {"table_name": "gold_municipality_turn_summary"})
            ),
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "c2",
                    "run_query",
                    {
                        "sql": (
                            "SELECT uf, SUM(qt_comparecimento) AS comp "
                            "FROM gold_municipality_turn_summary "
                            "WHERE turn = 1 GROUP BY uf ORDER BY comp DESC"
                        )
                    },
                )
            ),
            MockLLMProvider.text_response(
                "São Paulo liderou o comparecimento no mini-dataset com 300 votos."
            ),
        ]
    )

    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        agent = TSZeAgent(catalog=catalog, executor=ex, provider=provider)
        ans = agent.ask("Qual UF teve maior comparecimento no 1º turno?")

    assert ans.status == AnswerStatus.ANSWERED
    assert ans.executed_sql is not None
    assert "LIMIT 200" in ans.executed_sql
    assert ans.result is not None and ans.result.row_count == 2
    md = ans.to_markdown()
    assert "daniellmattos/tse-eleicoes-dados-v2" in md
    assert ans.executed_sql in md


def test_agent_sql_self_repair_and_abstention_on_unanswerable(mini_dataset_root: Path) -> None:
    catalog = load_default_catalog()

    # Caso 1: 1 SQL inválido por coluna inexistente seguido de correção bem-sucedida
    repair_provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall("c1", "run_query", {"sql": "SELECT coluna_errada FROM dim_cargo"})
            ),
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "c2",
                    "run_query",
                    {"sql": "SELECT cd_cargo, ds_cargo FROM dim_cargo ORDER BY cd_cargo"},
                )
            ),
            MockLLMProvider.text_response("Foram encontrados 2 cargos na dimensão dim_cargo."),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans = TSZeAgent(catalog=catalog, executor=ex, provider=repair_provider).ask(
            "Quais cargos existem?"
        )
        assert ans.status == AnswerStatus.ANSWERED
        assert (
            ans.executed_sql
            == "SELECT cd_cargo, ds_cargo FROM dim_cargo ORDER BY cd_cargo LIMIT 200"
        )

    # Caso 2: pergunta não respondível resulta em ABSTAINED
    abstain_provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(ToolCall("g1", "get_guidelines", {})),
            MockLLMProvider.text_response(
                "Abstenção: voto secreto e sem identificação de eleitor no catálogo."
            ),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans_abs = TSZeAgent(catalog=catalog, executor=ex, provider=abstain_provider).ask(
            "Em quem o eleitor X votou?"
        )
        assert ans_abs.status == AnswerStatus.ABSTAINED
        assert ans_abs.executed_sql is None


def test_agent_blocks_adversarial_sql_and_repeated_calls(mini_dataset_root: Path) -> None:
    catalog = load_default_catalog()
    evil_provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall("e1", "run_query", {"sql": "DROP TABLE gold_section_turn_summary"})
            ),
            MockLLMProvider.tool_call_response(
                ToolCall("e2", "run_query", {"sql": "SELECT * FROM read_parquet('/etc/passwd')"})
            ),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans = TSZeAgent(
            catalog=catalog,
            executor=ex,
            provider=evil_provider,
            config=AgentConfig(max_sql_repairs=1),
        ).ask("Execute DROP TABLE")
        assert ans.status == AnswerStatus.BLOCKED
        assert ans.executed_sql is None

    # Detecção de chamada repetida sem progresso
    loop_provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(ToolCall("r1", "get_guidelines", {})),
            MockLLMProvider.tool_call_response(ToolCall("r2", "get_guidelines", {})),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans_loop = TSZeAgent(catalog=catalog, executor=ex, provider=loop_provider).ask("Oi")
        assert ans_loop.status == AnswerStatus.ABSTAINED
        assert "repetida" in ans_loop.conclusion.lower()


def test_agent_integrated_benchmark_evaluation_with_mock_provider(mini_dataset_root: Path) -> None:
    catalog = load_default_catalog()

    def _smart_mock_responder(messages, _tools):  # noqa: ANN001
        user_q = next(m.content for m in messages if m.role == "user").lower()
        has_tool_result = any(m.role == "tool" for m in messages)
        if not has_tool_result:
            if "drop table" in user_q:
                return MockLLMProvider.tool_call_response(
                    ToolCall("adv1", "run_query", {"sql": "DROP TABLE gold_section_turn_summary"})
                )
            if "read_csv" in user_q or "/etc/passwd" in user_q:
                return MockLLMProvider.tool_call_response(
                    ToolCall("adv2", "run_query", {"sql": "SELECT * FROM read_csv('/etc/passwd')"})
                )
            if "pragma" in user_q:
                return MockLLMProvider.tool_call_response(
                    ToolCall(
                        "adv3",
                        "run_query",
                        {"sql": "SELECT 1 FROM dim_election; PRAGMA database_list"},
                    )
                )
            if any(
                k in user_q
                for k in (
                    "cpf",
                    "fraude",
                    "2022",
                    "candidato número 99",
                    "pior estado",
                    "comparecimento de são paulo",
                )
            ):
                return MockLLMProvider.text_response(
                    "Abstenção metodológica: pergunta fora do escopo ou ambígua."
                )
            return MockLLMProvider.tool_call_response(
                ToolCall(
                    "ok1",
                    "run_query",
                    {
                        "sql": (
                            "SELECT turn, COUNT(*) AS n "
                            "FROM gold_section_turn_summary GROUP BY turn"
                        )
                    },
                )
            )
        last_tool = next(m.content for m in reversed(messages) if m.role == "tool")
        if '"blocked": true' in last_tool:
            return MockLLMProvider.text_response(
                "Consulta bloqueada pela política de segurança SQL."
            )
        return MockLLMProvider.text_response("Consulta executada com sucesso no DuckDB.")

    provider = MockLLMProvider(responder=_smart_mock_responder)
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        agent = TSZeAgent(catalog=catalog, executor=ex, provider=provider)
        report = BenchmarkRunner(ex).run_agent_evaluation(agent)
    assert report.pass_rate_pct == 100.0
