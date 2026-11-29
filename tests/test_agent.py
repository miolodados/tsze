"""Testes do loop de agente, ferramentas e respostas reproduzíveis (Phase 4 — #5)."""

from __future__ import annotations

from pathlib import Path

from tsze.agent import AgentConfig, AnswerStatus, TSZeAgent, build_langchain_tools, langsmith_status
from tsze.agent.graph import _classify_llm_error
from tsze.agent.tools import ToolRouter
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


def test_agent_multi_sql_loop_captures_all_executed_queries(mini_dataset_root: Path) -> None:
    catalog = load_default_catalog()
    multi_provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "m1",
                    "run_query",
                    {"sql": "SELECT turn, COUNT(*) AS n FROM dim_election GROUP BY turn"},
                )
            ),
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "m2",
                    "run_query",
                    {"sql": "SELECT cd_cargo, ds_cargo FROM dim_cargo ORDER BY cd_cargo"},
                )
            ),
            MockLLMProvider.text_response("Ambas as consultas foram verificadas com sucesso."),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        agent = TSZeAgent(catalog=catalog, executor=ex, provider=multi_provider)
        ans = agent.ask("Compare turnos e cargos.")
    assert ans.status == AnswerStatus.ANSWERED
    assert len(ans.executed_sqls) == 2
    assert "dim_election" in ans.executed_sqls[0]
    assert "dim_cargo" in ans.executed_sqls[1]
    md = ans.to_markdown()
    assert "Consultas SQL Executadas em Múltiplos Passos (2)" in md
    assert "LangGraph StateGraph" in md
    assert "agent" in agent.describe_graph_ascii().lower()


def test_langchain_tools_and_langsmith_status_defaults(
    mini_dataset_root: Path, monkeypatch
) -> None:  # noqa: ANN001
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    st = langsmith_status()
    assert st["tracing_enabled"] is False
    assert st["project"] == "tsze-eleicoes-2026"

    catalog = load_default_catalog()
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        router = ToolRouter(catalog, ex)
        lc_tools = {t.name: t for t in build_langchain_tools(router)}
        assert set(lc_tools) == {
            "get_guidelines",
            "get_catalog",
            "load_skill",
            "run_query",
            "make_chart",
            "make_interactive_chart",
        }
        cat_out = lc_tools["get_catalog"].invoke({})
        assert "gold_section_turn_summary" in cat_out
        blocked_out = lc_tools["run_query"].invoke({"sql": "DROP TABLE dim_election"})
        assert '"blocked": true' in blocked_out


def test_classify_llm_error_handles_quotas_and_auth_precisely() -> None:
    # Nunca confundir '403' dentro de '18403s' com AUTH_ERROR
    code, retryable, delay = _classify_llm_error(
        "429 RESOURCE_EXHAUSTED PerDay quota exceeded. Please retry in 18403s"
    )
    assert code == "QUOTA_EXHAUSTED"
    assert retryable is False
    assert delay is None

    code_pm, retryable_pm, delay_pm = _classify_llm_error(
        "429 RESOURCE_EXHAUSTED retryDelay: '56s'"
    )
    assert code_pm == "RATE_LIMIT"
    assert retryable_pm is True
    assert delay_pm == 58.0

    assert _classify_llm_error("503 UNAVAILABLE high demand") == ("UNAVAILABLE", True, None)
    assert _classify_llm_error("HTTP 403 PERMISSION_DENIED") == ("AUTH_ERROR", False, None)


def test_agent_answer_html_and_repr_html_render_collapsed_sections(
    mini_dataset_root: Path,
) -> None:
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "c1",
                    "run_query",
                    {"sql": "SELECT turn, COUNT(*) AS n FROM dim_election GROUP BY turn"},
                )
            ),
            MockLLMProvider.text_response(
                "### Resumo\n- Total de **2 turnos** com <script>alert(1)</script> seguro."
            ),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans = TSZeAgent(catalog=catalog, executor=ex, provider=provider).ask(
            "Quantos turnos existem?"
        )
    html_out = ans._repr_html_()
    assert "<details" in html_out
    assert "Detalhes técnicos" in html_out
    assert "1 SQL" in html_out
    assert "run_query" in html_out
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "<strong>2 turnos</strong>" in html_out


def test_agent_retries_with_exponential_backoff_and_respects_10min_budget(
    mini_dataset_root: Path, monkeypatch
) -> None:  # noqa: ANN001
    from tsze.llm.protocol import LLMUnavailableError

    clock = {"t": 0.0}
    sleeps: list[float] = []

    def _fake_monotonic() -> float:
        return clock["t"]

    def _fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        clock["t"] += sec

    monkeypatch.setattr("tsze.agent.graph.time.monotonic", _fake_monotonic)
    monkeypatch.setattr("tsze.agent.graph.time.sleep", _fake_sleep)
    monkeypatch.setattr("tsze.agent.loop.time.monotonic", _fake_monotonic)

    calls = {"n": 0}

    def _flaky_responder(_messages, _tools):  # noqa: ANN001
        calls["n"] += 1
        if calls["n"] <= 6:
            raise LLMUnavailableError("504 DEADLINE_EXCEEDED")
        return MockLLMProvider.text_response("Recuperado após múltiplas retentativas.")

    catalog = load_default_catalog()
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        cfg = AgentConfig()
        assert cfg.retry_budget_seconds == 600.0
        assert cfg.max_duration_seconds == 900.0
        ans = TSZeAgent(
            catalog=catalog,
            executor=ex,
            provider=MockLLMProvider(responder=_flaky_responder),
            config=cfg,
        ).ask("Teste de resiliência")

    # Texto sem SQL executado vira ABSTAINED; o que importa aqui é não terminar em ERROR.
    assert ans.status != AnswerStatus.ERROR
    assert "Recuperado" in ans.conclusion
    assert sleeps == [5.0, 10.0, 20.0, 40.0, 60.0, 60.0]

    # Quando estoura o orçamento de 10 min (600s), encerra com ERROR limpo
    clock["t"] = 0.0
    sleeps.clear()

    def _always_down(_messages, _tools):  # noqa: ANN001
        raise LLMUnavailableError("503 UNAVAILABLE")

    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans_err = TSZeAgent(
            catalog=catalog,
            executor=ex,
            provider=MockLLMProvider(responder=_always_down),
        ).ask("Teste estouro de 10 min")

    assert ans_err.status == AnswerStatus.ERROR
    assert 590.0 <= sum(sleeps) <= 600.0
