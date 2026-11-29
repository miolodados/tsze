"""Gráficos declarativos e seguros para respostas do TS-Zé.

O modelo NUNCA escreve código de plotagem: ele só envia uma especificação JSON pequena
(`ChartSpec`: tipo, colunas x/y, título). A validação confere as colunas contra o
último resultado do DuckDB e o `matplotlib` (backend `Agg`, sem janela) gera um PNG.

    modelo --(JSON: kind/x/y/title)--> validate_chart_spec --> matplotlib --> PNG
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

from tsze.execution.models import QueryResult

CHART_KINDS: tuple[str, ...] = ("bar", "barh", "line", "hist", "scatter", "stacked_area", "stacked_bar")
MAX_CATEGORIES = 100
MAX_POINTS = 3000


class ChartError(ValueError):
    """Erro de especificação ou renderização de gráfico (mensagem segura para o modelo)."""


@dataclass(frozen=True, slots=True)
class ChartSpec:
    """Especificação declarativa de um gráfico sobre o último resultado SQL."""

    kind: str
    x: str
    y: tuple[str, ...]
    title: str = ""
    series: str | None = None


class ChartImage:
    """PNG renderizado; `display(chart)` funciona em notebooks via `_repr_png_`."""

    def __init__(self, png: bytes, spec: ChartSpec) -> None:
        self.png = png
        self.spec = spec

    def _repr_png_(self) -> bytes:
        return self.png

    def __repr__(self) -> str:
        return f"ChartImage(kind={self.spec.kind!r}, x={self.spec.x!r}, y={self.spec.y!r})"


def parse_chart_spec(arguments: dict[str, Any]) -> ChartSpec:
    """Converte argumentos soltos do modelo em `ChartSpec` validada (sem avaliar nada)."""
    allowed = {"kind", "x", "y", "title", "series"}
    unknown = set(arguments) - allowed
    if unknown:
        raise ChartError(f"Argumentos desconhecidos em make_chart: {sorted(unknown)}.")
    kind = str(arguments.get("kind") or "").strip().lower()
    if kind not in CHART_KINDS:
        raise ChartError(f"`kind` deve ser um de {list(CHART_KINDS)}.")
    x = str(arguments.get("x") or "").strip()
    if not x:
        raise ChartError("`x` (nome de coluna) é obrigatório.")
    raw_y = arguments.get("y")
    if isinstance(raw_y, str):
        y_cols = tuple(c.strip() for c in raw_y.split(",") if c.strip())
    elif isinstance(raw_y, (list, tuple)):
        y_cols = tuple(str(c).strip() for c in raw_y if str(c).strip())
    else:
        y_cols = ()
    if kind != "hist" and not y_cols:
        raise ChartError("`y` (uma ou mais colunas numéricas) é obrigatório.")
    series = arguments.get("series")
    series_name = str(series).strip() if series else None
    title = str(arguments.get("title") or "").strip()[:140]
    return ChartSpec(kind=kind, x=x, y=y_cols, title=title, series=series_name or None)


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ChartError(f"Valor não numérico em coluna numérica: {value!r}.") from exc


def validate_chart_spec(result: QueryResult | None, spec: ChartSpec) -> QueryResult:
    """Garante que existe resultado e que todas as colunas citadas existem nele."""
    if result is None or not result.rows:
        raise ChartError("Execute `run_query` com resultado não vazio antes de `make_chart`.")
    cols = set(result.columns)
    needed = [spec.x, *spec.y] + ([spec.series] if spec.series else [])
    missing = [c for c in needed if c not in cols]
    if missing:
        raise ChartError(f"Colunas ausentes no resultado: {missing}. Disponíveis: {sorted(cols)}.")
    if spec.series and len(spec.y) != 1:
        raise ChartError("Com `series`, informe exatamente uma coluna em `y`.")
    return result


def render_chart_png(result: QueryResult | None, spec: ChartSpec) -> bytes:
    """Renderiza o gráfico em PNG usando `FigureCanvasAgg` sem alterar o backend global."""
    res = validate_chart_spec(result, spec)
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:  # pragma: no cover - depende do ambiente
        raise ChartError("matplotlib ausente; instale `tsze[viz]`.") from exc

    idx = {name: i for i, name in enumerate(res.columns)}
    rows = res.rows[:MAX_POINTS]
    fig = Figure(figsize=(8.6, 4.4), dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    try:
        if spec.kind == "hist":
            col = spec.y[0] if spec.y else spec.x
            ax.hist([_to_float(r[idx[col]]) for r in rows], bins=min(30, max(5, len(rows) // 3)))
            ax.set_xlabel(col)
            ax.set_ylabel("frequência")
        elif spec.kind == "scatter":
            ax.scatter(
                [_to_float(r[idx[spec.x]]) for r in rows],
                [_to_float(r[idx[spec.y[0]]]) for r in rows],
                s=14,
                alpha=0.75,
            )
            ax.set_xlabel(spec.x)
            ax.set_ylabel(spec.y[0])
        else:
            cats: list[str] = []
            for r in rows:
                label = str(r[idx[spec.x]])
                if label not in cats:
                    cats.append(label)
            if len(cats) > MAX_CATEGORIES:
                raise ChartError(
                    f"Categorias demais ({len(cats)} > {MAX_CATEGORIES}); agregue ou use LIMIT."
                )
            if spec.series:
                series_names: list[str] = []
                for r in rows:
                    s = str(r[idx[spec.series]])
                    if s not in series_names:
                        series_names.append(s)
                values = {
                    s: {
                        str(r[idx[spec.x]]): _to_float(r[idx[spec.y[0]]])
                        for r in rows
                        if str(r[idx[spec.series]]) == s
                    }
                    for s in series_names
                }
                groups = [(s, [values[s].get(c, 0.0) for c in cats]) for s in series_names]
            else:
                groups = [
                    (
                        yc,
                        [
                            _to_float(next(r[idx[yc]] for r in rows if str(r[idx[spec.x]]) == c))
                            for c in cats
                        ],
                    )
                    for yc in spec.y
                ]
            n = len(groups)
            width = 0.8 / max(n, 1)
            positions = list(range(len(cats)))
            if spec.kind == "stacked_area":
                ax.stackplot(
                    positions,
                    *[vals for _, vals in groups],
                    labels=[label for label, _ in groups],
                    alpha=0.9,
                )
            elif spec.kind == "stacked_bar":
                bottoms = [0.0] * len(cats)
                for label, vals in groups:
                    ax.bar(positions, vals, width=0.82, bottom=bottoms, label=label)
                    bottoms = [b + v for b, v in zip(bottoms, vals, strict=True)]
            else:
                for gi, (label, vals) in enumerate(groups):
                    offs = [p + (gi - (n - 1) / 2) * width for p in positions]
                    if spec.kind == "line":
                        ax.plot(positions, vals, marker="o", markersize=3.5 if len(cats) > 20 else 5.0, label=label)
                    elif spec.kind == "barh":
                        ax.barh(offs, vals, height=width, label=label)
                    else:
                        ax.bar(offs, vals, width=width, label=label)
            if spec.kind == "barh":
                ax.set_yticks(positions)
                ax.set_yticklabels(cats)
                ax.set_xlabel(", ".join(spec.y))
            else:
                rot = len(cats) > 6
                step = max(1, len(cats) // 24) if len(cats) > 24 else 1
                ax.set_xticks(positions[::step])
                ax.set_xticklabels(
                    cats[::step], rotation=45 if rot else 0, ha="right" if rot else "center"
                )
                ax.set_xlabel(spec.x)
                ax.set_ylabel(", ".join(spec.y))
            if n > 1:
                ax.legend(fontsize=8, ncol=min(4, max(1, (n + 5) // 6)))
        if spec.title:
            ax.set_title(spec.title)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        return buf.getvalue()
    finally:
        fig.clear()


def auto_chart_spec(result: QueryResult, kind: str = "bar", title: str = "") -> ChartSpec:
    """Escolhe x = 1ª coluna e y = colunas numéricas restantes (usado por `answer.plot()`)."""
    if not result.rows:
        raise ChartError("Resultado vazio; nada para plotar.")
    numeric: list[str] = []
    for i, name in enumerate(result.columns[1:], start=1):
        try:
            _to_float(result.rows[0][i])
        except ChartError:
            continue
        numeric.append(name)
    if not numeric:
        raise ChartError("Nenhuma coluna numérica para plotar.")
    return ChartSpec(kind=kind, x=result.columns[0], y=tuple(numeric[:3]), title=title)
