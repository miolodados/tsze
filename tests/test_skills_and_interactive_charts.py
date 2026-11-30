"""Testes do sistema de skills sob demanda, paleta BR (UFs/partidos) e gráficos interativos."""

from __future__ import annotations

from pathlib import Path

from tsze.agent import AgentAnswer, AgentConfig, AnswerStatus, TSZeAgent
from tsze.agent.prompts import build_system_prompt
from tsze.catalog import load_default_catalog
from tsze.execution import DuckDBExecutor
from tsze.llm import MockLLMProvider, ToolCall
from tsze.skills import load_default_skill_registry
from tsze.visuals import (
    BRAZIL_PARTIES,
    BRAZIL_STATES,
    infer_entity_colors,
    render_party_badge_html,
    render_state_flag_svg,
)


def test_default_skill_registry_loads_builtin_skills_and_prompt_index() -> None:
    reg = load_default_skill_registry()
    assert "ztd-charts" in reg.names
    assert "brazil-electoral-visuals" in reg.names

    ztd = reg.get("ztd-charts")
    assert ztd is not None
    assert "brazil_map" in ztd.body
    assert "Matriz de Decisão" in ztd.body

    idx = reg.to_prompt_index()
    assert "`ztd-charts`" in idx
    assert "`brazil-electoral-visuals`" in idx


def test_system_prompt_flag_prefer_interactive_charts() -> None:
    catalog = load_default_catalog()
    reg = load_default_skill_registry()

    prompt_off = build_system_prompt(catalog, skill_registry=reg, prefer_interactive_charts=False)
    assert "PREFERÊNCIA POR GRÁFICO INTERATIVO" not in prompt_off
    assert "SKILLS DISPONÍVEIS SOB DEMANDA" in prompt_off

    prompt_on = build_system_prompt(catalog, skill_registry=reg, prefer_interactive_charts=True)
    assert "PREFERÊNCIA POR GRÁFICO INTERATIVO" in prompt_on
    assert "make_interactive_chart" in prompt_on
    assert "brazil_map" in prompt_on


def test_brazil_states_and_parties_visual_registry() -> None:
    # 27 estados + ZZ Exterior
    assert len(BRAZIL_STATES) == 28
    assert {"SP", "RJ", "MG", "BA", "RS", "AM", "DF", "ZZ"} <= set(BRAZIL_STATES)
    svg = render_state_flag_svg("SP")
    assert svg.startswith("<svg") and "Bandeira SP" in svg

    assert {"PT", "PL", "MDB", "PSD", "UNIÃO", "PSDB"} <= set(BRAZIL_PARTIES)
    badge = render_party_badge_html("PT")
    assert "13" in badge and "PT" in badge and "#CC0000" in badge

    kind_st, colors_st = infer_entity_colors(["SP", "MG", "RJ", "BA"])
    assert kind_st == "state" and len(colors_st) == 4

    kind_pt, colors_pt = infer_entity_colors(["PT", "PL", "MDB"])
    assert kind_pt == "party" and colors_pt["PT"] == "#CC0000" and colors_pt["PL"] == "#1D3A8A"


def test_agent_loads_skill_and_renders_interactive_brazil_map(
    mini_dataset_root: Path,
) -> None:
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall("s1", "load_skill", {"skill_name": "ztd-charts"})
            ),
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "q1",
                    "run_query",
                    {
                        "sql": (
                            "SELECT uf, COUNT(*) * 1000 AS votos "
                            "FROM gold_municipality_turn_summary "
                            "GROUP BY uf ORDER BY votos DESC"
                        )
                    },
                )
            ),
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "c1",
                    "make_interactive_chart",
                    {
                        "kind": "brazil_map",
                        "x": "uf",
                        "y": ["votos"],
                        "title": "Comparecimento por UF",
                        "takeaway": "SP lidera o volume de votos computados.",
                        "query_id": 1,
                    },
                )
            ),
            MockLLMProvider.text_response("Mapa interativo gerado com comparecimento por UF."),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans: AgentAnswer = TSZeAgent(
            catalog=catalog,
            executor=ex,
            provider=provider,
            config=AgentConfig(prefer_interactive_charts=True),
        ).ask("Mostre no mapa do Brasil o comparecimento por UF")

    assert ans.status == AnswerStatus.ANSWERED
    assert ans.loaded_skills == ("ztd-charts",)
    assert len(ans.interactive_charts) == 1
    ichart = ans.interactive_charts[0]
    assert ichart.spec.kind == "brazil_map"
    assert ichart.entity_type == "state"
    assert "tsze-brmap-" in ichart.html
    assert "Cores das UFs" in ichart.html
    assert "<svg" in ichart.html

    html_out = ans.to_html()
    assert "tsze-brmap-" in html_out
    assert "Skills carregadas sob demanda" in html_out
    assert "ztd-charts" in html_out


def test_interactive_chart_with_party_badges_and_duplicate_guard(
    mini_dataset_root: Path,
) -> None:
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "q1",
                    "run_query",
                    {
                        "sql": (
                            "SELECT CASE WHEN turn = 1 THEN 'PT' ELSE 'PL' END AS partido, "
                            "COUNT(*) * 1000 AS votos FROM dim_election GROUP BY 1"
                        )
                    },
                )
            ),
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "c1",
                    "make_interactive_chart",
                    {
                        "kind": "lollipop",
                        "x": "partido",
                        "y": ["votos"],
                        "title": "Votos por Partido",
                        "takeaway": "Comparação entre PT e PL.",
                        "query_id": 1,
                    },
                )
            ),
            # Tentativa duplicada no mesmo query_id com título diferente deve ser bloqueada
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "c2",
                    "make_interactive_chart",
                    {
                        "kind": "lollipop",
                        "x": "partido",
                        "y": ["votos"],
                        "title": "Outro título duplicado",
                        "query_id": 1,
                    },
                )
            ),
            MockLLMProvider.text_response("Gráfico interativo por partido com badges TSE."),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans = TSZeAgent(
            catalog=catalog,
            executor=ex,
            provider=provider,
            config=AgentConfig(prefer_interactive_charts=True),
        ).ask("Compare votos por partido")

    assert ans.status == AnswerStatus.ANSWERED
    assert len(ans.interactive_charts) == 1
    ichart = ans.interactive_charts[0]
    assert ichart.entity_type == "party"
    assert "ztd-charts" in ichart.html
    assert "#CC0000" in ichart.html and "#1D3A8A" in ichart.html
    assert any(
        t.get("tool") == "make_interactive_chart" and t.get("error_code") == "CHART_ERROR"
        for t in ans.trace
    )


def test_ztd_skill_documents_all_30_interactive_chart_kinds() -> None:
    from tsze.agent.interactive_charts import INTERACTIVE_CHART_KINDS

    reg = load_default_skill_registry()
    doc = reg.get("ztd-charts")
    assert doc is not None
    missing = [k for k in INTERACTIVE_CHART_KINDS if f"`{k}`" not in doc.body]
    assert missing == [], f"Tipos ausentes em ztd-charts/SKILL.md: {missing}"


def test_donut_uses_label_value_encoding_and_case_insensitive_columns() -> None:
    from tsze.agent.interactive_charts import InteractiveChartSpec, render_interactive_chart
    from tsze.execution.models import QueryResult

    res = QueryResult(
        columns=("NM_VOTAVEL", "total_votos"),
        rows=(("LULA", 64256232), ("FLAVIO BOLSONARO", 59826041)),
        row_count=2,
        truncated=False,
        truncation_reason=None,
        executed_sql="SELECT nm_votavel, SUM(qt_votos) AS total_votos FROM fact_boletim_urna",
        elapsed_ms=10.0,
        dataset_handle="daniellmattos/tse-eleicoes-dados-v2",
        dataset_version="2.0.0",
        schema_version="2026.2.0",
    )
    chart = render_interactive_chart(
        res,
        InteractiveChartSpec(kind="donut", x="nm_votavel", y=("total_votos",), title="2º Turno"),
        query_id=1,
    )
    assert '"label": "NM_VOTAVEL"' in chart.html
    assert '"value": "total_votos"' in chart.html


def test_heatmap_and_radar_auto_melt_wide_results() -> None:
    import pytest
    from tsze.agent.charts import ChartError
    from tsze.agent.interactive_charts import InteractiveChartSpec, render_interactive_chart
    from tsze.execution.models import QueryResult

    res = QueryResult(
        columns=("regiao", "comparecimento", "abstencao", "biometria"),
        rows=(("Norte", 78.8, 21.2, 95.7), ("Nordeste", 83.5, 16.5, 92.1)),
        row_count=2,
        truncated=False,
        truncation_reason=None,
        executed_sql="SELECT regiao, comparecimento, abstencao, biometria FROM gold_municipality_turn_summary",
        elapsed_ms=5.0,
        dataset_handle="daniellmattos/tse-eleicoes-dados-v2",
        dataset_version="2.0.0",
        schema_version="2026.2.0",
    )
    hm = render_interactive_chart(
        res,
        InteractiveChartSpec(
            kind="heatmap",
            x="regiao",
            y=("comparecimento", "abstencao", "biometria"),
            title="Indicadores por Região",
        ),
        query_id=1,
    )
    assert '"x": "_col"' in hm.html and '"y": "_row"' in hm.html and '"value": "_val"' in hm.html
    assert '"_col": "abstencao"' in hm.html

    rad = render_interactive_chart(
        res,
        InteractiveChartSpec(
            kind="radar",
            x="regiao",
            y=("comparecimento", "abstencao", "biometria"),
            title="Radar Regional",
        ),
        query_id=1,
    )
    assert '"axis": "_axis"' in rad.html and '"series": "_series"' in rad.html

    with pytest.raises(ChartError):
        render_interactive_chart(
            res,
            InteractiveChartSpec(kind="heatmap", x="regiao", y=("comparecimento",)),
            query_id=1,
        )


def test_audit_fixes_comma_y_radar_same_series_bubble_label_and_stray_placeholder() -> None:
    from tsze.agent.interactive_charts import (
        InteractiveChartSpec,
        parse_interactive_chart_spec,
        render_interactive_chart,
    )
    from tsze.agent.render import markdown_to_html
    from tsze.execution.models import QueryResult

    # 1. Comma-separated string inside a 1-element list for `y`
    parsed = parse_interactive_chart_spec(
        {"kind": "heatmap", "x": "regiao", "y": ["comp, abst, bio"]}
    )
    assert parsed.y == ("comp", "abst", "bio")

    # 2. Radar auto-melt even when series == x
    res_rad = QueryResult(
        columns=("urna_model_desc", "avg_bio", "avg_manual", "swap_pct"),
        rows=(("UE 2022", 96.5, 6.3, 0.25), ("UE 2020", 96.3, 6.4, 0.46)),
        row_count=2,
        truncated=False,
        truncation_reason=None,
        executed_sql="SELECT 1",
        elapsed_ms=1.0,
        dataset_handle="daniellmattos/tse-eleicoes-dados-v2",
        dataset_version="2.0.0",
        schema_version="2026.2.0",
    )
    rad = render_interactive_chart(
        res_rad,
        InteractiveChartSpec(
            kind="radar",
            x="urna_model_desc",
            y=("avg_bio", "avg_manual", "swap_pct"),
            series="urna_model_desc",
        ),
        query_id=1,
    )
    assert '"axis": "_axis"' in rad.html and '"series": "_series"' in rad.html

    # 3. Bubble auto-detects unused string column `uf` as `label`
    res_bub = QueryResult(
        columns=("uf", "cobertura", "reconhecimento", "aptos"),
        rows=(("SP", 85.0, 96.0, 34000000), ("MG", 91.0, 95.5, 16000000)),
        row_count=2,
        truncated=False,
        truncation_reason=None,
        executed_sql="SELECT 1",
        elapsed_ms=1.0,
        dataset_handle="daniellmattos/tse-eleicoes-dados-v2",
        dataset_version="2.0.0",
        schema_version="2026.2.0",
    )
    bub = render_interactive_chart(
        res_bub,
        InteractiveChartSpec(
            kind="bubble",
            x="cobertura",
            y=("reconhecimento", "aptos"),
        ),
        query_id=1,
    )
    assert '"label": "uf"' in bub.html

    # 4. State colors do NOT flatten lollipop bars (only party colors injected)
    lol = render_interactive_chart(
        res_bub,
        InteractiveChartSpec(kind="lollipop", x="uf", y=("cobertura",)),
        query_id=1,
    )
    assert '"colors":' not in lol.html

    # 5. Stray {interactive_chart_id: 1} stripped from rendered Markdown
    rendered_md = markdown_to_html("Veja abaixo:\n\n{interactive_chart_id: 1}\n\nPronto.")
    assert "interactive_chart_id" not in rendered_md


def test_repeated_load_skill_does_not_abort_and_waterfall_radar_latex_fixes(
    mini_dataset_root: Path,
) -> None:
    from tsze.agent.interactive_charts import InteractiveChartSpec, render_interactive_chart
    from tsze.agent.render import markdown_to_html
    from tsze.execution.models import QueryResult

    # 1. Repeated load_skill returns cached_hint instead of ABSTAINED
    catalog = load_default_catalog()
    provider = MockLLMProvider(
        [
            MockLLMProvider.tool_call_response(
                ToolCall("s1", "load_skill", {"skill_name": "ztd-charts"})
            ),
            MockLLMProvider.tool_call_response(
                ToolCall("s2", "load_skill", {"skill_name": "ztd-charts"})
            ),
            MockLLMProvider.tool_call_response(
                ToolCall(
                    "q1",
                    "run_query",
                    {"sql": "SELECT turn, COUNT(*) AS n FROM dim_election GROUP BY turn"},
                )
            ),
            MockLLMProvider.text_response("Resposta concluída mesmo após load_skill repetido."),
        ]
    )
    with DuckDBExecutor(dataset_root=mini_dataset_root, catalog=catalog) as ex:
        ans = TSZeAgent(catalog=catalog, executor=ex, provider=provider).ask("Teste")
    assert ans.status == AnswerStatus.ANSWERED

    # 2. Waterfall auto-detects `tipo` column even if `series` omitted
    res_wf = QueryResult(
        columns=("etapa", "valor", "tipo"),
        rows=(("Aptos", 158743025, "start"), ("Abstenções", -30507782, "delta"), ("Comparecimento", 128235243, "total")),
        row_count=3,
        truncated=False,
        truncation_reason=None,
        executed_sql="SELECT 1",
        elapsed_ms=1.0,
        dataset_handle="daniellmattos/tse-eleicoes-dados-v2",
        dataset_version="2.0.0",
        schema_version="2026.2.0",
    )
    wf = render_interactive_chart(
        res_wf,
        InteractiveChartSpec(kind="waterfall", x="etapa", y=("valor",)),
        query_id=1,
    )
    assert '"type": "tipo"' in wf.html

    # 3. Radar auto-normalizes when axis scales differ by >10x (e.g. 345 vs 2.4)
    res_rad = QueryResult(
        columns=("regiao", "invalid_per_1k", "inactivity_per_1k"),
        rows=(("Norte", 345.0, 4.49), ("Sul", 180.0, 2.39)),
        row_count=2,
        truncated=False,
        truncation_reason=None,
        executed_sql="SELECT 1",
        elapsed_ms=1.0,
        dataset_handle="daniellmattos/tse-eleicoes-dados-v2",
        dataset_version="2.0.0",
        schema_version="2026.2.0",
    )
    rad = render_interactive_chart(
        res_rad,
        InteractiveChartSpec(kind="radar", x="regiao", y=("invalid_per_1k", "inactivity_per_1k")),
        query_id=1,
    )
    assert "(idx 0-100)" in rad.html and "100.0" in rad.html

    # 4. Inline LaTeX number wrappers stripped in render.py
    html_clean = markdown_to_html("Seções normais ($499.159$ seções | $124,07$ milhões | $51,79%$).")
    assert "$499.159$" not in html_clean
    assert "499.159" in html_clean and "124,07" in html_clean and "51,79%" in html_clean
