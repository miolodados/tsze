"""Testes de gráficos declarativos, provider local e registro de modelos (notebook 04)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tsze.agent import AgentAnswer, AnswerStatus, ChartError, ChartSpec, TSZeAgent
from tsze.agent.charts import (
    MAX_CATEGORIES,
    auto_chart_spec,
    parse_chart_spec,
    render_chart_png,
    validate_chart_spec,
)
from tsze.catalog import load_default_catalog
from tsze.execution import DuckDBExecutor
from tsze.execution.models import QueryResult
from tsze.llm import MockLLMProvider, ToolCall, extract_thoughts, extract_visible_text
from tsze.llm.chat_model import create_chat_model
from tsze.llm.local_models import (
    LOCAL_MODELS,
    build_llamacpp_command,
    build_vllm_command,
    get_local_model,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _result(columns: tuple[str, ...], rows: tuple[tuple, ...]) -> QueryResult:
    return QueryResult(
        columns=columns,
        rows=rows,
        row_count=len(rows),
        truncated=False,
        truncation_reason=None,
        executed_sql="SELECT 1 LIMIT 200",
        elapsed_ms=1.0,
        dataset_handle="daniellmattos/tse-eleicoes-dados-v2",
        dataset_version="2",
        schema_version="1",
    )


def test_chart_png_for_bar_line_hist_scatter_and_series() -> None:
    res = _result(
        ("uf", "turn", "pct"),
        (("SP", 1, 20.5), ("SP", 2, 22.1), ("RJ", 1, 25.0), ("RJ", 2, 27.3)),
    )
    for kind in ("bar", "barh", "line"):
        png = render_chart_png(res, ChartSpec(kind, "uf", ("pct",), "t", series="turn"))
        assert png.startswith(PNG_MAGIC)
    assert render_chart_png(res, ChartSpec("hist", "uf", ("pct",))).startswith(PNG_MAGIC)
    assert render_chart_png(res, ChartSpec("scatter", "turn", ("pct",))).startswith(PNG_MAGIC)
    auto = auto_chart_spec(res)
    assert auto.x == "uf" and "pct" in auto.y


def test_chart_spec_validation_rejects_bad_input() -> None:
    res = _result(("uf", "pct"), (("SP", 1.0),))
    with pytest.raises(ChartError):
        parse_chart_spec({"kind": "pie", "x": "uf", "y": ["pct"]})
    with pytest.raises(ChartError):
        parse_chart_spec({"kind": "bar", "x": "uf", "y": ["pct"], "code": "import os"})
    with pytest.raises(ChartError):
        validate_chart_spec(res, ChartSpec("bar", "uf", ("coluna_inexistente",)))
    with pytest.raises(ChartError):
        validate_chart_spec(None, ChartSpec("bar", "uf", ("pct",)))
    many = _result(("c", "v"), tuple((f"c{i}", float(i)) for i in range(MAX_CATEGORIES + 10)))
    with pytest.raises(ChartError):
        render_chart_png(many, ChartSpec("bar", "c", ("v",)))
    assert parse_chart_spec({"kind": "bar", "x": "uf", "y": "a, b"}).y == ("a", "b")


def test_agent_make_chart_embeds_png_in_html_and_requires_prior_query(
    mini_dataset_root: Path,
) -> None:
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall("m0", "make_chart", {"kind": "bar", "x": "turn", "y": ["n"]})
            ),
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "m1",
                    "run_query",
                    {"sql": "SELECT turn, COUNT(*) AS n FROM dim_election GROUP BY turn"},
                )
            ),
            MockLLMProvider.tool_call_response(
                ToolCall("m2", "make_chart", {"kind": "bar", "x": "turn", "y": ["n"], "title": "T"})
            ),
            MockLLMProvider.text_response("Gráfico de barras com a contagem por turno."),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans: AgentAnswer = TSZeAgent(catalog=catalog, executor=ex, provider=provider).ask(
            "Mostre um gráfico de eleições por turno"
        )
        assert ans.status == AnswerStatus.ANSWERED
        assert len(ans.charts) == 1 and ans.charts[0].png.startswith(PNG_MAGIC)
        first_error = [t for t in ans.trace if t.get("tool") == "make_chart"][0]
        assert first_error["ok"] is False and first_error["error_code"] == "CHART_ERROR"
        assert ans.plot().png.startswith(PNG_MAGIC)
    html_out = ans.to_html()
    assert "<img" in html_out and "data:image/png;base64," in html_out


def test_local_provider_factory_and_think_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TSZE_LOCAL_BASE_URL", "http://127.0.0.1:9999/v1")
    model = create_chat_model(model="gpt-oss-20b", provider="local")
    assert type(model).__name__ == "ChatOpenAI"
    assert "127.0.0.1:9999" in str(model.openai_api_base)  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        create_chat_model(provider="nuvem-desconhecida")

    text = "<think>passo interno AIzaSyFAKE_SECRET_DO_NOT_LEAK_1</think>Resposta final."
    assert extract_visible_text(text) == "Resposta final."
    thoughts = extract_thoughts(text)
    assert thoughts and "AIza" not in thoughts[0]


def test_local_model_registry_and_commands() -> None:
    assert {"gemma-4-26b-a4b-it", "gemma-4-31b-it", "gpt-oss-20b"} <= set(LOCAL_MODELS)
    with pytest.raises(KeyError):
        get_local_model("nao-existe")
    cmd = build_vllm_command(get_local_model("gpt-oss-20b"), port=8123)
    assert cmd[:3] == ["vllm", "serve", "openai/gpt-oss-20b"]
    assert "--enable-auto-tool-choice" in cmd and "8123" in cmd
    assert "--tool-call-parser" in cmd and "--reasoning-parser" in cmd
    assert "--quantization" in build_vllm_command(get_local_model("qwen3-30b-a3b-instruct"))
    llama = build_llamacpp_command("/tmp/m.gguf", served_name="x", threads=22)
    assert llama[0] == "llama-server" and "--jinja" in llama and "22" in llama


def test_stage_dataset_subset_copies_only_catalog_tables_and_never_drive(
    mini_dataset_root: Path, tmp_path: Path
) -> None:
    from tsze.execution.staging import stage_dataset_subset

    catalog = load_default_catalog()
    stats = stage_dataset_subset(mini_dataset_root, tmp_path / "stage", catalog)
    assert stats["tables"] == len(catalog.tables) and stats["files"] >= stats["tables"]
    again = stage_dataset_subset(mini_dataset_root, tmp_path / "stage", catalog)
    assert again["files"] == 0 and again["skipped"] == stats["files"]
    with DuckDBExecutor(dataset_root=tmp_path / "stage", catalog=catalog) as ex:
        assert ex is not None
    with pytest.raises(ValueError):
        stage_dataset_subset(mini_dataset_root, "/content/drive/MyDrive/x", catalog)
    with pytest.raises(FileNotFoundError):
        stage_dataset_subset(tmp_path / "vazio", tmp_path / "s2", catalog)


def test_tool_schema_validation_error_returns_tool_message_and_self_repairs(
    mini_dataset_root: Path,
) -> None:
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
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "bad_chart",
                    "make_chart",
                    {"kind": "bar", "x": "turn", "y": ["n"], "series": ["bad_list"]},
                )
            ),
            MockLLMProvider.tool_call_response(
                ToolCall("ok_chart", "make_chart", {"kind": "bar", "x": "turn", "y": ["n"]})
            ),
            MockLLMProvider.text_response("Gráfico corrigido após erro de argumento."),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans = TSZeAgent(catalog=catalog, executor=ex, provider=provider).ask("Gráfico por turno")
    assert ans.status == AnswerStatus.ANSWERED
    assert len(ans.charts) == 1
    assert any(t.get("error_code") == "INVALID_ARGUMENTS" for t in ans.trace)


def test_chart_png_stacked_kinds_and_preserves_global_matplotlib_backend() -> None:
    import matplotlib

    before_backend = matplotlib.get_backend()
    res = _result(
        ("slot", "sp", "mg", "rj"),
        (("08:00", 100.0, 50.0, 30.0), ("08:15", 140.0, 70.0, 45.0), ("08:30", 160.0, 80.0, 50.0)),
    )
    for kind in ("stacked_area", "stacked_bar"):
        png = render_chart_png(res, ChartSpec(kind, "slot", ("sp", "mg", "rj"), f"t-{kind}"))
        assert png.startswith(PNG_MAGIC)
    assert matplotlib.get_backend() == before_backend


def test_agent_make_chart_retry_after_new_query_is_not_blocked_as_loop(
    mini_dataset_root: Path,
) -> None:
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall("m0", "make_chart", {"kind": "line", "x": "turn", "y": ["n"]})
            ),
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "q1",
                    "run_query",
                    {"sql": "SELECT turn, COUNT(*) AS n FROM dim_election GROUP BY turn"},
                )
            ),
            # Mesma chamada `make_chart` com os mesmos argumentos, mas após `run_query` atualizar o resultado
            MockLLMProvider.tool_call_response(
                ToolCall("m1", "make_chart", {"kind": "line", "x": "turn", "y": ["n"]})
            ),
            MockLLMProvider.text_response("Gráfico gerado após corrigir a consulta."),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans = TSZeAgent(catalog=catalog, executor=ex, provider=provider).ask("Gráfico por turno")
    assert ans.status == AnswerStatus.ANSWERED
    assert len(ans.charts) == 1 and ans.charts[0].png.startswith(PNG_MAGIC)


def test_agent_make_chart_repeated_without_new_query_still_aborts(
    mini_dataset_root: Path,
) -> None:
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall("m0", "make_chart", {"kind": "line", "x": "turn", "y": ["n"]})
            ),
            MockLLMProvider.tool_call_response(
                ToolCall("m1", "make_chart", {"kind": "line", "x": "turn", "y": ["n"]})
            ),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans = TSZeAgent(catalog=catalog, executor=ex, provider=provider).ask("Gráfico por turno")
    assert ans.status == AnswerStatus.ABSTAINED
    assert any(t.get("repeated_tool_call") == "make_chart" for t in ans.trace)


def test_discover_all_tables_exposes_silver_and_bronze_to_agent(
    mini_dataset_root: Path,
) -> None:
    import polars as pl

    # Cria uma tabela Silver intradia (fact_urna_event) e uma tabela Bronze (fact_votacao_secao)
    ev_dir = mini_dataset_root / "silver" / "fact_urna_event" / "election_year=2026" / "turn=1" / "uf=SP"
    ev_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "event_code": ["VOTER_VOTE_COMPUTED", "VOTER_VOTE_COMPUTED"],
            "event_ts": ["2026-10-04 08:05:00", "2026-10-04 08:20:00"],
        }
    ).write_parquet(ev_dir / "part-0.parquet")

    br_dir = mini_dataset_root / "bronze" / "fact_votacao_secao"
    br_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"turn": [1], "uf": ["SP"], "qt_votos": [42]}).write_parquet(br_dir / "part-0.parquet")

    catalog = load_default_catalog()
    with DuckDBExecutor(
        dataset_root=mini_dataset_root,
        catalog=catalog,
        discover_all_tables=True,
    ) as ex:
        assert "fact_urna_event" in ex.registered_views
        assert "fact_votacao_secao" in ex.registered_views
        assert ex.catalog.tables["fact_urna_event"].layer == "silver"
        assert ex.catalog.tables["fact_votacao_secao"].layer == "bronze"

        res_ev = ex.execute("SELECT COUNT(*) AS n FROM fact_urna_event WHERE event_code = 'VOTER_VOTE_COMPUTED'")
        assert res_ev.rows == ((2,),)
        res_br = ex.execute("SELECT SUM(qt_votos) AS total FROM fact_votacao_secao WHERE uf = 'SP'")
        assert res_br.rows == ((42,),)


def test_local_model_include_thoughts_and_extract_message_thoughts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import AIMessage
    from tsze.llm.chat_model import extract_message_thoughts

    monkeypatch.setenv("TSZE_LOCAL_BASE_URL", "http://127.0.0.1:9999/v1")
    model = create_chat_model(model="gemma-4-31b-it", provider="local", include_thoughts=True)
    assert getattr(model, "extra_body", None) == {"chat_template_kwargs": {"enable_thinking": True}}

    msg1 = AIMessage(content="ok", additional_kwargs={"reasoning_content": "Planejando consulta SQL"})
    assert extract_message_thoughts(msg1) == ["Planejando consulta SQL"]

    msg2 = AIMessage(content="ok", additional_kwargs={"reasoning": "Raciocínio via campo reasoning"})
    assert extract_message_thoughts(msg2) == ["Raciocínio via campo reasoning"]

    msg3 = AIMessage(content="<|thought|>Verificando partições<|thought|>Resposta final.")
    assert extract_message_thoughts(msg3) == ["Verificando partições"]
    assert extract_visible_text(msg3.content) == "Resposta final."


def test_tsze_pergunta_alias_and_openwebui_html_thoughts(mini_dataset_root: Path) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.language_models.chat_models import BaseChatModel

    class _LocalThinkingFakeModel(BaseChatModel):
        step: int = 0

        @property
        def _llm_type(self) -> str:
            return "fake-local-thinking"

        def bind_tools(self, tools, **kwargs):  # type: ignore[override]
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
            self.step += 1
            if self.step == 1:
                msg = AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "run_query", "args": {"sql": "SELECT turn FROM dim_election ORDER BY turn"}}],
                    additional_kwargs={"reasoning_content": "Vou consultar dim_election para listar os turnos."},
                )
            else:
                msg = AIMessage(
                    content="Há **2 turnos** nas eleições de 2026.",
                    additional_kwargs={"reasoning_content": "Os dados confirmam 1º e 2º turnos."},
                )
            return ChatResult(generations=[ChatGeneration(message=msg)])

    catalog = load_default_catalog()
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        tsze = TSZeAgent(catalog=catalog, executor=ex, chat_model=_LocalThinkingFakeModel())
        ans = tsze.pergunta("Quantos turnos existem em 2026?")
    assert ans.status == AnswerStatus.ANSWERED
    assert len(ans.thoughts) == 2
    html_out = ans._repr_html_()
    assert "Pensamento (2 etapas)" in html_out
    assert "Vou consultar dim_election" in html_out
    assert "Detalhes técnicos" in html_out
    assert "<script>" not in html_out
