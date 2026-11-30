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
    load_brazil_geo,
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
MAX_INTERACTIVE_ROWS = 6000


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
        y_list = [
            part.strip()
            for item in raw_y
            for part in str(item).split(",")
            if part.strip()
        ]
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


def _resolve_col(col: str, col_map: dict[str, str]) -> str | None:
    return col_map.get(col.lower())


def validate_interactive_chart_spec(
    result: QueryResult | None, spec: InteractiveChartSpec
) -> tuple[list[dict[str, Any]], InteractiveChartSpec]:
    """Valida e normaliza (case-insensitive) as colunas de `spec` contra `QueryResult`."""
    if result is None or not result.rows:
        raise ChartError("Nenhum resultado SQL disponível. Execute `run_query` antes.")
    col_map = {c.lower(): c for c in result.columns}
    missing: list[str] = []

    rx = _resolve_col(spec.x, col_map)
    if rx is None:
        missing.append(spec.x)
    ry_list: list[str] = []
    for yc in spec.y:
        ry = _resolve_col(yc, col_map)
        if ry is None:
            missing.append(yc)
        else:
            ry_list.append(ry)
    rseries = None
    if spec.series:
        rseries = _resolve_col(spec.series, col_map)
        if rseries is None:
            missing.append(spec.series)
    rfacet = None
    if spec.facet_by:
        rfacet = _resolve_col(spec.facet_by, col_map)
        if rfacet is None:
            missing.append(spec.facet_by)

    if missing:
        raise ChartError(
            f"Coluna(s) ausente(s) no resultado: {missing}. Disponíveis: {list(result.columns)}."
        )
    rows = result.to_dicts()[:MAX_INTERACTIVE_ROWS]
    if not rows:
        raise ChartError("Resultado vazio; não há dados para plotar.")
    resolved_spec = InteractiveChartSpec(
        kind=spec.kind,
        x=rx or spec.x,
        y=tuple(ry_list),
        title=spec.title,
        subtitle=spec.subtitle,
        takeaway=spec.takeaway,
        series=rseries,
        facet_by=rfacet,
        highlight=spec.highlight,
        stack=spec.stack,
    )
    return rows, resolved_spec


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
    """Renderiza mapa vetorial SVG real das 27 UFs (malha oficial IBGE, domínio público).

    Suporta 3 modos interativos sem dependências externas:
    - Coroplético (escala contínua por intensidade da métrica)
    - Bolhas (mapa neutro com círculos proporcionais ao valor)
    - Cores das UFs (paleta oficial de cada estado)
    """
    import math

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

    geo = load_brazil_geo()
    view_box = str(geo["viewBox"])
    geo_states: dict[str, dict[str, Any]] = geo["states"]  # type: ignore[assignment]

    vals = list(by_uf.values())
    vmin, vmax = min(vals), max(vals)
    total = sum(vals)
    ranked = sorted(by_uf.items(), key=lambda kv: kv[1], reverse=True)
    rank_map = {uf: idx + 1 for idx, (uf, _) in enumerate(ranked)}
    top_uf = ranked[0][0]

    # Pequenos estados litorâneos/DF onde o rótulo interno é omitido para evitar poluição
    compact_ufs = {"DF", "SE", "AL", "RN", "PB", "PE", "ES", "RJ"}

    state_data: dict[str, dict[str, Any]] = {}
    svg_paths: list[str] = []
    svg_labels: list[str] = []
    svg_bubbles: list[str] = []

    for uf, st in BRAZIL_STATES.items():
        val = by_uf.get(uf)
        norm = 0.0 if val is None else (1.0 if vmax == vmin else (val - vmin) / (vmax - vmin))
        # Paleta editorial azul-petróleo limpa
        choro_hex = "#e2e8f0" if val is None else _hex_lerp("#cffafe", "#0f4c81", norm)
        label_fill = "#475569" if val is None else ("#ffffff" if norm >= 0.52 else "#0f172a")
        share_pct = (val / total * 100.0) if (val is not None and total > 0) else None
        radius = 0.0 if (val is None or vmax <= 0) else round(5.5 + 28.0 * math.sqrt(max(0.0, val) / vmax), 1)

        state_data[uf] = {
            "uf": uf,
            "name": st.name,
            "region": st.region,
            "value": val,
            "valueFmt": _fmt_compact(val) if val is not None else "—",
            "sharePct": round(share_pct, 2) if share_pct is not None else None,
            "rank": rank_map.get(uf),
            "choroColor": choro_hex,
            "labelColor": label_fill,
            "stateColor": st.primary_color,
            "flagSvg": render_state_flag_svg(uf, width=22, height=14),
        }

        if uf not in geo_states:
            continue
        g = geo_states[uf]
        d_path = str(g["d"])
        cx, cy = float(g["cx"]), float(g["cy"])

        svg_paths.append(
            f"<path class='tsze-uf-path' data-uf='{uf}' d='{d_path}' "
            f"fill='{choro_hex}' stroke='#ffffff' stroke-width='1.35' stroke-linejoin='round' "
            "style='cursor:pointer;transition:fill 0.16s ease,opacity 0.16s ease,filter 0.12s ease;'/>"
        )
        if uf not in compact_ufs:
            svg_labels.append(
                f"<text class='tsze-uf-label' data-uf='{uf}' x='{cx}' y='{cy}' "
                f"text-anchor='middle' dominant-baseline='central' fill='{label_fill}' "
                "style='font-size:11px;font-weight:700;pointer-events:none;user-select:none;'>"
                f"{uf}</text>"
            )
        if radius > 0:
            svg_bubbles.append(
                f"<g class='tsze-uf-bubble' data-uf='{uf}' style='display:none;cursor:pointer;'>"
                f"<circle cx='{cx}' cy='{cy}' r='{radius}' fill='{st.primary_color}' fill-opacity='0.78' "
                "stroke='#0f172a' stroke-width='1.1'/>"
                + (
                    f"<text x='{cx}' y='{cy}' text-anchor='middle' dominant-baseline='central' "
                    "fill='#ffffff' style='font-size:9.5px;font-weight:700;pointer-events:none;'>"
                    f"{uf}</text>"
                    if radius >= 12.5
                    else ""
                )
                + "</g>"
            )

    zz_chip = ""
    if "ZZ" in by_uf:
        zz = state_data["ZZ"]
        zz_chip = (
            "<button type='button' class='tsze-uf-chip' data-uf='ZZ' "
            "style='margin-top:8px;display:inline-flex;align-items:center;gap:6px;padding:4px 10px;"
            "border-radius:999px;border:1px solid #cbd5e1;background:#f8fafc;color:#334155;"
            "font-size:11.5px;font-weight:600;cursor:pointer;'>"
            f"{zz['flagSvg']}<span>Exterior (ZZ): {html.escape(zz['valueFmt'])}</span></button>"
        )

    top5_items = []
    for uf_k, _ in ranked[:5]:
        sd = state_data[uf_k]
        top5_items.append(
            f"<button type='button' class='tsze-top-row' data-uf='{uf_k}' "
            "style='width:100%;display:flex;align-items:center;justify-content:space-between;gap:6px;"
            "padding:5px 7px;border:none;border-radius:6px;background:transparent;cursor:pointer;"
            "font-size:12px;color:#1e293b;text-align:left;'>"
            f"<span style='display:inline-flex;align-items:center;gap:6px;'>"
            f"<span style='color:#64748b;font-weight:600;width:18px;'>#{sd['rank']}</span>"
            f"{sd['flagSvg']}<strong>{uf_k}</strong></span>"
            f"<span style='font-variant-numeric:tabular-nums;font-weight:600;'>{html.escape(sd['valueFmt'])}</span>"
            "</button>"
        )

    mount_id = f"tsze-brmap-{uuid.uuid4().hex[:8]}"
    title_html = html.escape(spec.title or f"Mapa do Brasil — {y_col}")
    subtitle_html = html.escape(
        spec.subtitle or f"{len(by_uf)} UFs com dados · passe o mouse ou clique em um estado (malha IBGE)"
    )
    takeaway_html = html.escape(spec.takeaway) if spec.takeaway else ""
    payload_json = _safe_json(
        {
            "metric": y_col,
            "totalFmt": _fmt_compact(total),
            "minFmt": _fmt_compact(vmin),
            "maxFmt": _fmt_compact(vmax),
            "defaultUf": (
                spec.highlight.upper()
                if spec.highlight and spec.highlight.upper() in state_data
                else top_uf
            ),
            "countWithData": len(by_uf),
            "states": state_data,
        }
    )

    takeaway_block = (
        f"<div style='margin-top:12px;padding:9px 12px;border-radius:8px;background:#f8fafc;"
        f"border-left:3px solid #0f4c81;font-size:12.5px;font-weight:600;color:#0f172a;'>"
        f"{takeaway_html}</div>"
        if takeaway_html
        else ""
    )

    return f"""
<div id="{mount_id}" style="margin:12px 0;padding:16px;border:1px solid #e2e8f0;border-radius:14px;background:#ffffff;font-family:-apple-system,BlinkMacSystemFont,system-ui,sans-serif;color:#0f172a;">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:10px;margin-bottom:10px;">
    <div>
      <div style="font-size:15.5px;font-weight:700;color:#0f172a;">{title_html}</div>
      <div style="font-size:12px;color:#64748b;margin-top:2px;">{subtitle_html}</div>
    </div>
    <div style="display:inline-flex;gap:3px;background:#f1f5f9;padding:3px;border-radius:8px;">
      <button type="button" data-mode="choro" style="border:none;border-radius:6px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer;background:#0f4c81;color:#ffffff;">Coroplético</button>
      <button type="button" data-mode="bubbles" style="border:none;border-radius:6px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer;background:transparent;color:#475569;">Bolhas</button>
      <button type="button" data-mode="state" style="border:none;border-radius:6px;padding:4px 10px;font-size:11.5px;font-weight:600;cursor:pointer;background:transparent;color:#475569;">Cores das UFs</button>
    </div>
  </div>
  <div style="display:grid;grid-template-columns:minmax(300px,1.55fr) minmax(215px,1fr);gap:16px;align-items:center;">
    <div style="position:relative;background:#f8fafc;border:1px solid #f1f5f9;border-radius:12px;padding:8px;">
      <svg viewBox="{view_box}" style="width:100%;height:auto;display:block;max-height:460px;" role="img" aria-label="Mapa do Brasil por UF">
        <g class="tsze-map-paths">{"".join(svg_paths)}</g>
        <g class="tsze-map-labels">{"".join(svg_labels)}</g>
        <g class="tsze-map-bubbles">{"".join(svg_bubbles)}</g>
      </svg>
      {zz_chip}
    </div>
    <div style="display:flex;flex-direction:column;gap:10px;">
      <div style="border:1px solid #e2e8f0;border-radius:10px;padding:12px;background:#f8fafc;">
        <div style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:#64748b;">Estado selecionado</div>
        <div data-role="uf-title" style="display:flex;align-items:center;gap:8px;font-size:16px;font-weight:700;margin-top:6px;"></div>
        <div data-role="uf-region" style="font-size:12px;color:#64748b;margin-top:2px;"></div>
        <div data-role="uf-value" style="font-size:24px;font-weight:800;color:#0f4c81;margin-top:8px;font-variant-numeric:tabular-nums;"></div>
        <div data-role="uf-meta" style="font-size:12px;color:#334155;margin-top:3px;"></div>
        <div style="margin-top:10px;padding-top:8px;border-top:1px solid #e2e8f0;font-size:11px;color:#64748b;">
          <div>Escala: <strong>{html.escape(_fmt_compact(vmin))}</strong> → <strong>{html.escape(_fmt_compact(vmax))}</strong></div>
          <div style="height:6px;border-radius:999px;margin-top:5px;background:linear-gradient(90deg,#cffafe,#0f4c81);"></div>
        </div>
      </div>
      <div style="border:1px solid #e2e8f0;border-radius:10px;padding:10px;background:#ffffff;">
        <div style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:#64748b;margin-bottom:4px;">Top 5 UFs</div>
        {"".join(top5_items)}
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
  const paths = root.querySelectorAll(".tsze-uf-path");
  const labels = root.querySelectorAll(".tsze-uf-label");
  const bubbles = root.querySelectorAll(".tsze-uf-bubble");
  const extras = root.querySelectorAll(".tsze-top-row, .tsze-uf-chip");
  const titleEl = root.querySelector('[data-role="uf-title"]');
  const regionEl = root.querySelector('[data-role="uf-region"]');
  const valueEl = root.querySelector('[data-role="uf-value"]');
  const metaEl = root.querySelector('[data-role="uf-meta"]');
  const modeBtns = root.querySelectorAll("[data-mode]");
  let mode = "choro";

  function selectUf(uf) {{
    const d = payload.states[uf];
    if (!d) return;
    paths.forEach((p) => {{
      const active = p.dataset.uf === uf;
      p.setAttribute("stroke", active ? "#0f172a" : "#ffffff");
      p.setAttribute("stroke-width", active ? "2.4" : "1.35");
      p.style.opacity = active ? "1" : (mode === "bubbles" ? "0.92" : "0.94");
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
      b.style.background = active ? "#0f4c81" : "transparent";
      b.style.color = active ? "#ffffff" : "#475569";
    }});
    paths.forEach((p) => {{
      const d = payload.states[p.dataset.uf];
      if (!d) return;
      if (mode === "bubbles") {{
        p.setAttribute("fill", "#eaeef3");
      }} else if (mode === "state") {{
        p.setAttribute("fill", d.value === null ? "#e2e8f0" : d.stateColor);
      }} else {{
        p.setAttribute("fill", d.choroColor);
      }}
    }});
    labels.forEach((lb) => {{
      const d = payload.states[lb.dataset.uf];
      if (!d) return;
      lb.style.display = mode === "bubbles" ? "none" : "block";
      lb.setAttribute("fill", mode === "state" ? "#ffffff" : d.labelColor);
    }});
    bubbles.forEach((g) => {{
      g.style.display = mode === "bubbles" ? "block" : "none";
    }});
  }}

  paths.forEach((el) => {{
    el.addEventListener("mouseenter", () => selectUf(el.dataset.uf));
    el.addEventListener("click", () => selectUf(el.dataset.uf));
  }});
  bubbles.forEach((el) => {{
    el.addEventListener("mouseenter", () => selectUf(el.dataset.uf));
    el.addEventListener("click", () => selectUf(el.dataset.uf));
  }});
  extras.forEach((el) => {{
    el.addEventListener("mouseenter", () => selectUf(el.dataset.uf));
    el.addEventListener("click", () => selectUf(el.dataset.uf));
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

    y0 = spec.y[0]
    y1 = spec.y[1] if len(spec.y) > 1 else None
    k = spec.kind
    if k in ("donut", "waffle", "segmented", "lollipop", "pareto", "funnel", "radialBar"):
        encoding: dict[str, Any] = {"label": spec.x, "value": y0}
    elif k == "barRace":
        encoding = {"label": spec.x, "value": y0, "frame": spec.series or spec.x}
    elif k == "dumbbell":
        encoding = {"label": spec.x, "start": y0, "end": y1 or y0}
    elif k == "slope":
        encoding = {"label": spec.x, "x": spec.series or spec.x, "value": y0}
    elif k == "waterfall":
        encoding = {"label": spec.x, "value": y0}
        wf_type = spec.series
        if not wf_type and rows:
            for cand in ("tipo", "type", "step_type", "etapa_tipo"):
                hit = next((c for c in rows[0] if c.lower() == cand), None)
                if hit is not None:
                    wf_type = hit
                    break
        if wf_type:
            encoding["type"] = wf_type
    elif k in ("treemap", "sunburst"):
        encoding = {"group": spec.series or spec.x, "label": spec.x, "value": y0}
    elif k == "sankey":
        encoding = {"source": spec.x, "target": spec.series or spec.x, "value": y0}
    elif k == "heatmap":
        same_axis = bool(spec.series and spec.series.lower() == spec.x.lower())
        if spec.series and not same_axis:
            encoding = {"x": spec.x, "y": spec.series, "value": y0}
        elif len(spec.y) >= 2:
            rows = [
                {"_row": r.get(spec.x), "_col": yc, "_val": r.get(yc)}
                for r in rows
                for yc in spec.y
            ]
            encoding = {"x": "_col", "y": "_row", "value": "_val"}
        else:
            raise ChartError(
                "heatmap exige `series` distinta de `x` (formato longo) ou 2+ colunas numéricas em `y` "
                "(matriz larga), evitando uma diagonal vazia."
            )
    elif k == "scatter":
        encoding = {"x": spec.x, "y": y0}
        lbl = spec.series
        if not lbl and rows:
            used = {spec.x, *spec.y}
            lbl = next((c for c, v in rows[0].items() if c not in used and isinstance(v, str)), None)
        if lbl:
            encoding["label"] = lbl
    elif k == "bubble":
        encoding = {"x": spec.x, "y": y0, "size": y1 or y0}
        lbl = spec.series
        if not lbl and rows:
            used = {spec.x, *spec.y}
            lbl = next((c for c, v in rows[0].items() if c not in used and isinstance(v, str)), None)
        if lbl:
            encoding["label"] = lbl
    elif k == "histogram":
        encoding = {"value": y0}
    elif k in ("box", "ridgeline"):
        encoding = {"group": spec.x, "value": y0}
    elif k == "radar":
        same_axis = bool(spec.series and spec.series.lower() == spec.x.lower())
        if (not spec.series or same_axis) and len(spec.y) >= 2:
            # Se as colunas tiverem escalas muito diferentes (razão > 10x), normaliza cada eixo para 0-100
            col_max: dict[str, float] = {}
            for yc in spec.y:
                vals_c = [abs(v) for r in rows if (v := _to_float(r.get(yc))) is not None]
                col_max[yc] = max(vals_c) if vals_c else 0.0
            pos_maxes = [m for m in col_max.values() if m > 0]
            normalize_radar = bool(pos_maxes and (max(pos_maxes) / min(pos_maxes) > 10.0))
            melted_rad: list[dict[str, Any]] = []
            for r in rows:
                for yc in spec.y:
                    raw_v = _to_float(r.get(yc))
                    if normalize_radar and raw_v is not None and col_max[yc] > 0:
                        val_out: Any = round((raw_v / col_max[yc]) * 100.0, 1)
                        axis_lbl = f"{yc} (idx 0-100)"
                    else:
                        val_out = r.get(yc)
                        axis_lbl = yc
                    melted_rad.append({"_axis": axis_lbl, "_series": r.get(spec.x), "_val": val_out})
            rows = melted_rad
            encoding = {"axis": "_axis", "value": "_val", "series": "_series"}
        else:
            encoding = {"axis": spec.x, "value": y0}
            if spec.series:
                encoding["series"] = spec.series
    elif k in ("gauge", "bullet"):
        encoding = {"value": y0}
        if y1:
            encoding["target"] = y1
    elif k == "sparkTable":
        encoding = {"label": spec.series or spec.x, "x": spec.x, "value": y0}
    else:
        encoding = {
            "x": spec.x,
            "y": y0 if len(spec.y) == 1 else list(spec.y),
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
    if entity_colors and entity_type == "party":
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
    rows, resolved_spec = validate_interactive_chart_spec(result, spec)
    if resolved_spec.kind == "brazil_map":
        rendered = _render_brazil_map_html(rows, resolved_spec)
        return InteractiveChart(spec=resolved_spec, html=rendered, query_id=query_id, entity_type="state")
    rendered, entity_type = _render_ztd_chart_html(rows, resolved_spec)
    return InteractiveChart(spec=resolved_spec, html=rendered, query_id=query_id, entity_type=entity_type)
