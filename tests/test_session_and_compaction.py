"""Testes de `tsze.continua(...)`, `tsze.reset()` e compactação segura de contexto."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from tsze.agent import AnswerStatus, TSZeAgent
from tsze.agent.compaction import compact_messages_for_llm
from tsze.catalog import load_default_catalog
from tsze.execution import DuckDBExecutor
from tsze.llm import MockLLMProvider, ToolCall


def test_continua_reuses_query_id_without_rerunning_sql_and_pergunta_resets(
    mini_dataset_root: Path,
) -> None:
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            # Turno 1 (`pergunta`): executa query_id=1 e responde
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "q1",
                    "run_query",
                    {
                        "sql": (
                            "SELECT uf, COUNT(*) * 100 AS total "
                            "FROM gold_municipality_turn_summary GROUP BY uf"
                        )
                    },
                )
            ),
            MockLLMProvider.text_response("Turno 1 concluído com totais por UF."),
            # Turno 2 (`continua`): reutiliza query_id=1 direto em make_interactive_chart sem novo SQL!
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "c1",
                    "make_interactive_chart",
                    {
                        "kind": "lollipop",
                        "x": "uf",
                        "y": ["total"],
                        "title": "Reaproveitado do turno 1",
                        "query_id": 1,
                    },
                )
            ),
            MockLLMProvider.text_response("Gráfico lollipop gerado a partir do query_id=1."),
            # Turno 3 (`pergunta`): deve resetar a sessão; tentar query_id=1 sem novo SQL falha
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "c2",
                    "make_interactive_chart",
                    {"kind": "lollipop", "x": "uf", "y": ["total"], "query_id": 1},
                )
            ),
            MockLLMProvider.text_response("Sem dados após reset de sessão."),
        ]
    )

    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        agent = TSZeAgent(catalog=catalog, executor=ex, provider=provider)

        ans1 = agent.pergunta("Mostre o total por UF")
        assert ans1.status == AnswerStatus.ANSWERED
        assert ans1.continued_from_turn == 0

        ans2 = agent.continua("Agora mostra isso em um lollipop")
        assert ans2.status == AnswerStatus.ANSWERED
        assert ans2.continued_from_turn == 1
        assert ans2.executed_sqls == ()
        assert len(ans2.interactive_charts) == 1
        assert ans2.interactive_charts[0].query_id == 1

        # Nova `pergunta()` reseta o cache de sessão
        ans3 = agent.pergunta("Nova conversa independente")
        assert ans3.continued_from_turn == 0
        assert len(ans3.interactive_charts) == 0
        assert any(
            t.get("tool") == "make_interactive_chart" and t.get("error_code") == "CHART_ERROR"
            for t in ans3.trace
        )


def test_continua_without_prior_pergunta_and_manual_reset(mini_dataset_root: Path) -> None:
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "q1",
                    "run_query",
                    {"sql": "SELECT turn, COUNT(*) AS n FROM dim_election GROUP BY turn"},
                )
            ),
            MockLLMProvider.text_response("Funcionou direto no continua()."),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        agent = TSZeAgent(catalog=catalog, executor=ex, provider=provider)
        ans = agent.continua("Quantos turnos existem?")
        assert ans.status == AnswerStatus.ANSWERED
        assert ans.continued_from_turn == 0
        assert len(agent._session.turns) == 1
        agent.reset()
        assert len(agent._session.turns) == 0
        assert agent._session.query_results == {}


def test_compaction_preserves_small_queries_and_compacts_large_and_resolved_errors() -> None:
    small_query = json.dumps(
        {
            "ok": True,
            "query_id": 1,
            "columns": ["has_clock_drift", "pct_lula"],
            "row_count": 2,
            "rows": [
                {"has_clock_drift": False, "pct_lula": 51.79},
                {"has_clock_drift": True, "pct_lula": 51.04},
            ],
        }
    )
    large_rows = [{"uf": f"U{i:02d}", "valor": i * 1000, "desc": "x" * 90} for i in range(28)]
    large_query = json.dumps(
        {
            "ok": True,
            "query_id": 2,
            "columns": ["uf", "valor", "desc"],
            "row_count": 28,
            "rows": large_rows,
        }
    )
    resolved_err = json.dumps(
        {"ok": False, "error_code": "CHART_ERROR", "error": "Coluna ausente: " + ("z" * 200)}
    )
    skill_payload = json.dumps(
        {"ok": True, "skill_name": "ztd-charts", "instructions": "guia " * 800}
    )
    chart_ok = json.dumps({"ok": True, "interactive_chart_id": 1, "kind": "lollipop"})
    recent_query = json.dumps({"ok": True, "query_id": 3, "row_count": 1, "rows": [{"v": 1}]})

    msgs = [
        SystemMessage(content="sys"),
        HumanMessage(content="pergunta"),
        ToolMessage(content=small_query, tool_call_id="t1", name="run_query"),
        ToolMessage(content=large_query, tool_call_id="t2", name="run_query"),
        ToolMessage(content=resolved_err, tool_call_id="t3", name="make_interactive_chart"),
        ToolMessage(content=skill_payload, tool_call_id="t4", name="load_skill"),
        ToolMessage(content=chart_ok, tool_call_id="t5", name="make_interactive_chart"),
        ToolMessage(content=recent_query, tool_call_id="t6", name="run_query"),
    ]

    compacted, saved = compact_messages_for_llm(msgs, char_threshold=3_000)
    assert saved > 0

    # 1. Pequeno `run_query` (2 linhas) fica 100% intacto!
    assert compacted[2].content == small_query
    # 2. Grande `run_query` (28 linhas) vira amostra head(3) + tail(2) preservando query_id
    c_large = json.loads(str(compacted[3].content))
    assert c_large["compacted"] is True
    assert c_large["query_id"] == 2
    assert len(c_large["rows_head"]) == 3 and len(c_large["rows_tail"]) == 2
    # 3. Erro antigo já resolvido é compactado
    c_err = json.loads(str(compacted[4].content))
    assert c_err["compacted"] is True
    # 4. `load_skill` antigo após gráfico OK e acima do limiar é compactado
    c_skill = json.loads(str(compacted[5].content))
    assert c_skill["compacted"] is True
    # 5. Últimas 2 ToolMessages permanecem intactas
    assert compacted[6].content == chart_ok
    assert compacted[7].content == recent_query


def test_catalog_compact_summary_stays_lean() -> None:
    catalog = load_default_catalog()
    summary = catalog.to_compact_summary()
    assert "get_catalog(table_name=" in summary
    assert len(summary) < 4000
