"""Gráficos interativos declarativos (`ztd-charts` em React + mapa interativo do Brasil `brazil_map`).

Características principais:
- **Zero execução de código arbitrário:** o LLM escolhe apenas o tipo (`kind`), colunas (`x`, `y`,
  `series`, `facet_by`) e textos de cartão (`title`, `subtitle`, `takeaway`).
- **Mapa do Brasil nativo (`brazil_map`):** 100% offline/HTML+SVG+JS com as 27 UFs (+ ZZ Exterior),
  mini-bandeiras geométricas (domínio público), escala coroplética, alternância para cores oficiais
  dos estados e painel interativo de detalhe no hover/clique.
- **Paleta eleitoral automática:** quando `x` ou `series` contém siglas de UFs brasileiras ou
  partidos registrados no TSE, aplica automaticamente badges e cores oficiais (sem logotipos
  protegidos por marca).
"""

from __future__ import annotations

import html
import json
import uuid
from dataclasses import dataclass
from typing import Any

from tsze.agent.charts import ChartError
from tsze.execution.models import QueryResult
from tsze.visuals.brazil import (
    BRAZIL_STATES,
    get_party_visual,
    get_state_visual,
    infer_entity_colors,
    render_party_badge_html,
    render_state_flag_svg,
)

ZTD_CHART_KINDS: tuple[str, ...] = (
    "area",
    "line",
    "stream",
    "horizon",
    "bar",
    "barRace",
    "dumbbell",
    "slope",
    "lollipop",
    "pareto",
    "waterfall",
    "radar",
    "donut",
    "waffle",
    "segmented",
    "treemap",
    "sunburst",
    "funnel",
    "sankey",
    "heatmap",
    "scatter",
    "bubble",
    "histogram",
    "box",
    "ridgeline",
    "gauge",
    "bullet",
    "radialBar",
    "sparkTable",
)

INTERACTIVE_CHART_KINDS: tuple[str, ...] = ("brazil_map", *ZTD_CHART_KINDS)
MAX_INTERACTIVE_ROWS = 4000


@dataclass(frozen=True, slots=True)
class InteractiveChartSpec:
    """Especificação validada para um gráfico interativo (`ztd-charts` ou `brazil_map`)."""

    kind: str
    x: str
    y: tuple[str, ...]
    title: str = ""
    subtitle: str = ""
    takeaway: str = ""
    series: str | None = None
    facet_by: str | None = None
    highlight: str | None = None
    stack: str | None = None


@dataclass(frozen=True, slots=True)
class InteractiveChart:
    """Artefato HTML interativo pronto para exibição em Colab/Jupyter."""

    spec: InteractiveChartSpec
    html: str
    query_id: int
    entity_type: str | None = None

    def _repr_html_(self) -> str:
        return self.html


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str).replace("</", "<\\/")


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _fmt_compact(val: float) -> str:
    av = abs(val)
    if av >= 1_000_000_000:
        return f"{val / 1_000_000_000:.2f}B"
    if av >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if av >= 1_000:
        return f"{val / 1_000:.1f}k"
    if float(val).is_integer():
        return f"{int(val)}"
    return f"{val:.2f}"


def parse_interactive_chart_spec(raw: dict[str, Any]) -> InteractiveChartSpec:
    """Valida e normaliza argumentos de `make_interactive_chart`."""
    allowed = {
        "kind",
        "x",
        "y",
        "title",
        "subtitle",
        "takeaway",
        "series",
        "facet_by",
        "highlight",
        "stack",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ChartError(f"Campos desconhecidos em make_interactive_chart: {sorted(unknown)}.")

    kind = str(raw.get("kind") or "").strip()
    if kind not in INTERACTIVE_CHART_KINDS:
        raise ChartError(
            f"Tipo interativo inválido '{kind}'. Use um de: {', '.join(INTERACTIVE_CHART_KINDS)}."
        )

    x = str(raw.get("x") or "").strip()
    if not x:
        raise ChartError("Campo `x` é obrigatório em make_interactive_chart.")

    raw_y = raw.get("y")
    if isinstance(raw_y, str):
        y_list = [p.strip() for p in raw_y.split(",") if p.strip()]
    elif isinstance(raw_y, list):
        y_list = [str(p).strip() for p in raw_y if str(p).strip()]
    else:
        y_list = []
    if not y_list:
        raise ChartError("Campo `y` deve conter pelo menos uma coluna numérica.")

    def _opt_str(key: str) -> str | None:
        v = raw.get(key)
        if v is None:
            return None
        s = str(v).strip()
        return s or None

    return InteractiveChartSpec(
        kind=kind,
        x=x,
        y=tuple(y_list),
        title=str(raw.get("title") or "").strip()[:140],
        subtitle=str(raw.get("subtitle") or "").strip()[:180],
        takeaway=str(raw.get("takeaway") or "").strip()[:240],
        series=_opt_str("series"),
        facet_by=_opt_str("facet_by"),
        highlight=_opt_str("highlight"),
        stack=_opt_str("stack"),
    )


def validate_interactive_chart_spec(
    result: QueryResult | None, spec: InteractiveChartSpec
) -> list[dict[str, Any]]:
    """Valida as colunas de `spec` contra o `QueryResult` e retorna as linhas prontas."""
    if result is None or not result.rows:
        raise ChartError("Nenhum resultado SQL disponível. Execute `run_query` antes.")
    cols = set(result.columns)
    needed = [spec.x, *spec.y]
    if spec.series:
        needed.append(spec.series)
    if spec.facet_by:
        needed.append(spec.facet_by)
    missing = [c for c in needed if c not in cols]
    if missing:
        raise ChartError(
            f"Coluna(s) ausente(s) no resultado: {missing}. Disponíveis: {list(result.columns)}."
        )
    rows = result.to_dicts()[:MAX_INTERACTIVE_ROWS]
    if not rows:
        raise ChartError("Resultado vazio; não há dados para plotar.")
    return rows


def _hex_lerp(c_low: str, c_high: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = int(c_low[1:3], 16), int(c_low[3:5], 16), int(c_low[5:7], 16)
    r2, g2, b2 = int(c_high[1:3], 16), int(c_high[3:5], 16), int(c_high[5:7], 16)
    r = round(r1 + (r2 - r1) * t)
    g = round(g1 + (g2 - g1) * t)
    b = round(b1 + (b2 - b1) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _render_brazil_map_html(
    rows: list[dict[str, Any]],
    spec: InteractiveChartSpec,
) -> str:
    """Renderiza mapa interativo das 27 UFs (+ ZZ) em grade geográfica 100% offline."""
    y_col = spec.y[0]
    by_uf: dict[str, float] = {}
    for row in rows:
        uf_raw = str(row.get(spec.x) or "").strip().upper()
        val = _to_float(row.get(y_col))
        if uf_raw in BRAZIL_STATES and val is not None:
            by_uf[uf_raw] = by_uf.get(uf_raw, 0.0) + val

    if not by_uf:
        raise ChartError(
            f"Nenhuma sigla de UF brasileira válida encontrada na coluna '{spec.x}' "
            f"com valores numéricos em '{y_col}'."
        )

    vals = list(by_uf.values())
    vmin, vmax = min(vals), max(vals)
    total = sum(vals)
    ranked = sorted(by_uf.items(), key=lambda kv: kv[1], reverse=True)
    rank_map = {uf: idx + 1 for idx, (uf, _) in enumerate(ranked)}
    top_uf = ranked[0][0]

    tile_data: dict[str, dict[str, Any]] = {}
    for uf, st in BRAZIL_STATES.items():
        if uf == "ZZ" and uf not in by_uf:
            continue
        val = by_uf.get(uf)
        norm = 0.0 if val is None else (1.0 if vmax == vmin else (val - vmin) / (vmax - vmin))
        choro_hex = "#f1f5f9" if val is None else _hex_lerp("#dbeafe", "#1d4ed8", norm)
        choro_text = "#64748b" if val is None else ("#ffffff" if norm >= 0.55 else "#0f172a")
        share_pct = (val / total * 100.0) if (val is not None and total > 0) else None
        tile_data[uf] = {
            "uf": uf,
            "name": st.name,
            "region": st.region,
            "col": st.grid_col,
            "row": st.grid_row,
            "value": val,
            "valueFmt": _fmt_compact(val) if val is not None else "—",
            "sharePct": round(share_pct, 2) if share_pct is not None else None,
            "rank": rank_map.get(uf),
            "choroColor": choro_hex,
            "choroText": choro_text,
            "stateColor": st.primary_color,
            "flagSvg": render_state_flag_svg(uf, width=22, height=14),
        }

    mount_id = f"tsze-brmap-{uuid.uuid4().hex[:8]}"
    title_html = html.escape(spec.title or f"Mapa do Brasil — {y_col}")
    subtitle_html = html.escape(spec.subtitle or f"{len(by_uf)} UFs com dados · passe o mouse ou clique em um estado")
    takeaway_html = html.escape(spec.takeaway) if spec.takeaway else ""
    payload_json = _safe_json(
        {
            "metric": y_col,
            "totalFmt": _fmt_compact(total),
            "minFmt": _fmt_compact(vmin),
            "maxFmt": _fmt_compact(vmax),
            "defaultUf": spec.highlight.upper() if spec.highlight and spec.highlight.upper() in tile_data else top_uf,
            "countWithData": len(by_uf),
            "tiles": tile_data,
        }
    )

    tiles_html_parts: list[str] = []
    for uf, td in tile_data.items():
        col_css = td["col"] + 1
        row_css = td["row"] + 1
        tiles_html_parts.append(
            f"<button type='button' class='tsze-uf-tile' data-uf='{uf}' "
            f"style='grid-column:{col_css};grid-row:{row_css};background:{td['choroColor']};color:{td['choroText']};"
            "border:1px solid rgba(15,23,42,0.12);border-radius:8px;padding:4px 2px;cursor:pointer;"
            "display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;"
            "transition:transform 0.12s ease,box-shadow 0.12s ease;min-height:52px;font-family:inherit;'>"
            f"<span style='display:inline-flex;align-items:center;gap:3px;font-size:11px;font-weight:700;'>"
            f"{td['flagSvg']}<span>{uf}</span></span>"
            f"<span style='font-size:10px;opacity:0.9;font-variant-numeric:tabular-nums;'>{html.escape(td['valueFmt'])}</span>"
            "</button>"
        )

    takeaway_block = (
        f"<div style='margin-top:10px;padding:8px 12px;border-radius:8px;background:#f8fafc;"
        f"border-left:3px solid #1d4ed8;font-size:12.5px;font-weight:600;color:#0f172a;'>"
        f"{takeaway_html}</div>"
        if takeaway_html
        else ""
    )

    return f"""
<div id="{mount_id}" style="margin:12px 0;padding:16px;border:1px solid #e2e8f0;border-radius:12px;background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,system-ui,sans-serif;color:#0f172a;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:12px;">
    <div>
      <div style="font-size:15px;font-weight:700;color:#0f172a;">{title_html}</div>
      <div style="font-size:12px;color:#64748b;margin-top:2px;">{subtitle_html}</div>
    </div>
    <div style="display:inline-flex;gap:4px;background:#f1f5f9;padding:3px;border-radius:8px;">
      <button type="button" data-mode="choro" style="border:none;border-radius:6px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer;background:#1d4ed8;color:#ffffff;">Coroplético</button>
      <button type="button" data-mode="state" style="border:none;border-radius:6px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer;background:transparent;color:#475569;">Cores das UFs</button>
    </div>
  </div>
  <div style="display:grid;grid-template-columns:minmax(280px,1.5fr) minmax(200px,1fr);gap:14px;align-items:start;">
    <div class="tsze-map-grid" style="display:grid;grid-template-columns:repeat(8,minmax(42px,1fr));gap:4px;">
      {"".join(tiles_html_parts)}
    </div>
    <div class="tsze-map-detail" style="border:1px solid #e2e8f0;border-radius:10px;padding:12px;background:#f8fafc;">
      <div style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:#64748b;">Estado selecionado</div>
      <div data-role="uf-title" style="display:flex;align-items:center;gap:8px;font-size:16px;font-weight:700;margin-top:6px;"></div>
      <div data-role="uf-region" style="font-size:12px;color:#64748b;margin-top:2px;"></div>
      <div data-role="uf-value" style="font-size:22px;font-weight:800;color:#1d4ed8;margin-top:10px;font-variant-numeric:tabular-nums;"></div>
      <div data-role="uf-meta" style="font-size:12px;color:#334155;margin-top:4px;"></div>
      <div style="margin-top:12px;padding-top:10px;border-top:1px solid #e2e8f0;font-size:11px;color:#64748b;">
        <div>Escala: <strong>{html.escape(_fmt_compact(vmin))}</strong> → <strong>{html.escape(_fmt_compact(vmax))}</strong></div>
        <div style="height:6px;border-radius:999px;margin-top:5px;background:linear-gradient(90deg,#dbeafe,#1d4ed8);"></div>
      </div>
    </div>
  </div>
  {takeaway_block}
</div>
<script>
(() => {{
  const root = document.getElementById("{mount_id}");
  if (!root) return;
  const payload = {payload_json};
  const tiles = root.querySelectorAll(".tsze-uf-tile");
  const titleEl = root.querySelector('[data-role="uf-title"]');
  const regionEl = root.querySelector('[data-role="uf-region"]');
  const valueEl = root.querySelector('[data-role="uf-value"]');
  const metaEl = root.querySelector('[data-role="uf-meta"]');
  const modeBtns = root.querySelectorAll("[data-mode]");
  let mode = "choro";

  function selectUf(uf) {{
    const d = payload.tiles[uf];
    if (!d) return;
    tiles.forEach((btn) => {{
      const active = btn.dataset.uf === uf;
      btn.style.boxShadow = active ? "0 0 0 2px #0f172a" : "none";
      btn.style.transform = active ? "scale(1.04)" : "scale(1)";
    }});
    titleEl.innerHTML = `${{d.flagSvg}} <span>${{d.name}} (${{d.uf}})</span>`;
    regionEl.textContent = `Região ${{d.region}}`;
    valueEl.textContent = d.value === null ? "Sem dados" : `${{d.valueFmt}}`;
    const rankTxt = d.rank ? `#${{d.rank}} de ${{payload.countWithData}} UFs` : "Sem classificação";
    const shareTxt = d.sharePct !== null ? ` · ${{d.sharePct.toFixed(1)}}% do total` : "";
    metaEl.textContent = `${{payload.metric}} · ${{rankTxt}}${{shareTxt}}`;
  }}

  function setMode(nextMode) {{
    mode = nextMode;
    modeBtns.forEach((b) => {{
      const active = b.dataset.mode === mode;
      b.style.background = active ? "#1d4ed8" : "transparent";
      b.style.color = active ? "#ffffff" : "#475569";
    }});
    tiles.forEach((btn) => {{
      const d = payload.tiles[btn.dataset.uf];
      if (!d) return;
      if (mode === "state") {{
        btn.style.background = d.value === null ? "#f1f5f9" : d.stateColor;
        btn.style.color = d.value === null ? "#64748b" : "#ffffff";
      }} else {{
        btn.style.background = d.choroColor;
        btn.style.color = d.choroText;
      }}
    }});
  }}

  tiles.forEach((btn) => {{
    btn.addEventListener("mouseenter", () => selectUf(btn.dataset.uf));
    btn.addEventListener("click", () => selectUf(btn.dataset.uf));
  }});
  modeBtns.forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  selectUf(payload.defaultUf);
}})();
</script>
"""


def _render_entity_legend_html(
    entity_type: str | None,
    entity_colors: dict[str, str],
) -> str:
    """Renderiza faixa discreta com bandeiras das UFs ou badges TSE dos partidos presentes."""
    if not entity_type or not entity_colors:
        return ""
    chips: list[str] = []
    for label in list(entity_colors)[:16]:
        if entity_type == "state":
            st = get_state_visual(label)
            if st is not None:
                chips.append(
                    "<span style='display:inline-flex;align-items:center;gap:4px;padding:2px 7px;"
                    "border-radius:999px;background:#f8fafc;border:1px solid #e2e8f0;font-size:11px;font-weight:600;color:#1e293b;'>"
                    f"{render_state_flag_svg(st.uf, width=18, height=12)}"
                    f"<span>{html.escape(st.uf)}</span></span>"
                )
        elif entity_type == "party":
            badge = render_party_badge_html(label)
            if badge:
                chips.append(badge)
    if not chips:
        return ""
    heading = "Estados (bandeiras em domínio público)" if entity_type == "state" else "Partidos (cores e nº TSE)"
    return (
        "<div style='display:flex;flex-wrap:wrap;align-items:center;gap:5px;margin:0 0 8px;'>"
        f"<span style='font-size:11px;color:#64748b;margin-right:4px;'>{heading}:</span>"
        f"{''.join(chips)}</div>"
    )


def _render_ztd_chart_html(
    rows: list[dict[str, Any]],
    spec: InteractiveChartSpec,
) -> tuple[str, str | None]:
    """Constrói o JSON spec da `ztd-charts` e o bloco React 19 + ESM pronto para Colab."""
    color_col = spec.series or spec.x
    entity_type, entity_colors = infer_entity_colors(row.get(color_col) for row in rows)

    encoding: dict[str, Any] = {
        "x": spec.x,
        "y": spec.y[0] if len(spec.y) == 1 else list(spec.y),
    }
    if spec.series:
        encoding["series"] = spec.series

    options: dict[str, Any] = {"format": "compact"}
    if spec.highlight:
        options["highlight"] = spec.highlight
    if spec.stack:
        options["stack"] = spec.stack
    elif spec.kind == "area" and (spec.series or len(spec.y) > 1):
        options["stack"] = "stacked"
    if entity_colors:
        options["colors"] = list(entity_colors.values())

    ztd_spec: dict[str, Any] = {
        "type": spec.kind,
        "data": rows,
        "encoding": encoding,
        "options": options,
        "card": {
            "title": spec.title or f"{spec.kind.title()} — {', '.join(spec.y)}",
            "subtitle": spec.subtitle or f"{spec.x} × {', '.join(spec.y)}",
            "takeaway": spec.takeaway or "",
        },
    }
    if spec.facet_by:
        ztd_spec["facet"] = {"by": spec.facet_by, "columns": 2, "scale": "shared"}

    mount_id = f"tsze-ztd-{uuid.uuid4().hex[:8]}"
    spec_json = _safe_json(ztd_spec)
    legend_html = _render_entity_legend_html(entity_type, entity_colors)
    min_height = 420 if not spec.facet_by else 460

    widget_html = f"""
<div style="margin:12px 0;padding:12px;border:1px solid #e2e8f0;border-radius:12px;background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,system-ui,sans-serif;">
  {legend_html}
  <div id="{mount_id}" style="min-height:{min_height}px;padding:4px;font-size:12.5px;color:#64748b;">
    Carregando gráfico interativo ({html.escape(spec.kind)})...
  </div>
</div>
<script type="module">
  const el = document.getElementById("{mount_id}");
  if (el) {{
    try {{
      const React = (await import("https://esm.sh/react@19")).default;
      const {{ createRoot }} = await import("https://esm.sh/react-dom@19/client");
      const {{ ThemeProvider, Chart }} = await import("https://esm.sh/ztd-charts?deps=react@19,react-dom@19");
      const spec = {spec_json};
      createRoot(el).render(
        React.createElement(
          ThemeProvider,
          {{ theme: "light", paint: true }},
          React.createElement(Chart, {{ spec }})
        )
      );
    }} catch (err) {{
      el.innerHTML = `<div style="color:#991b1b;background:#fef2f2;padding:10px 12px;border-radius:8px;font-size:12px;">Não foi possível carregar ztd-charts via CDN: ${{String(err)}}</div>`;
    }}
  }}
</script>
"""
    return widget_html, entity_type


def render_interactive_chart(
    result: QueryResult | None,
    spec: InteractiveChartSpec,
    *,
    query_id: int,
) -> InteractiveChart:
    """Valida os dados e renderiza o gráfico interativo (`brazil_map` ou `ztd-charts`)."""
    rows = validate_interactive_chart_spec(result, spec)
    if spec.kind == "brazil_map":
        rendered = _render_brazil_map_html(rows, spec)
        return InteractiveChart(spec=spec, html=rendered, query_id=query_id, entity_type="state")
    rendered, entity_type = _render_ztd_chart_html(rows, spec)
    return InteractiveChart(spec=spec, html=rendered, query_id=query_id, entity_type=entity_type)
