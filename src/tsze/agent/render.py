"""Renderização HTML minimalista inspirada no Open WebUI para `AgentAnswer` (`tsze.pergunta(...)`).

Layout limpo de chat:
  1. Bolha do usuário à direita;
  2. Turno do assistente à esquerda com cabeçalho discreto (`TS-Zé`);
  3. Bloco retrátil de raciocínio (`Pensamento`) exibido apenas quando há pensamentos capturados;
  4. Resposta em Markdown + gráficos interativos (`ztd-charts`/`brazil_map`) e/ou PNGs embutidos;
  5. Um único `<details>` discreto no rodapé para tabela DuckDB, SQL executado, skills, ferramentas e metadados.
"""

from __future__ import annotations

import base64
import html
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tsze.agent.loop import AgentAnswer

_INLINE_TOKEN_RE = re.compile(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)")

_STATUS_DOT: dict[str, tuple[str, str]] = {
    "ANSWERED": ("#10b981", "Respondido"),
    "ABSTAINED": ("#f59e0b", "Abstenção"),
    "BLOCKED": ("#ef4444", "Bloqueado"),
    "ERROR": ("#dc2626", "Erro"),
}


def _format_inline_md(raw_text: str) -> str:
    """Escapa HTML e converte marcações simples em linha (`code`, **negrito**, *itálico*)."""
    parts: list[str] = []
    pos = 0
    for m in _INLINE_TOKEN_RE.finditer(raw_text):
        if m.start() > pos:
            parts.append(html.escape(raw_text[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`"):
            inner = html.escape(tok[1:-1])
            parts.append(
                "<code style='background:#f3f4f6;color:#111827;padding:1px 5px;border-radius:4px;"
                f"font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:0.88em;'>{inner}</code>"
            )
        elif tok.startswith("**") and tok.endswith("**"):
            parts.append(f"<strong>{html.escape(tok[2:-2])}</strong>")
        elif tok.startswith("*") and tok.endswith("*"):
            parts.append(f"<em>{html.escape(tok[1:-1])}</em>")
        pos = m.end()
    if pos < len(raw_text):
        parts.append(html.escape(raw_text[pos:]))
    return "".join(parts)


def _is_table_sep(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c)


def _render_md_table(table_lines: list[str]) -> str:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in table_lines]
    if len(rows) >= 2 and _is_table_sep(table_lines[1]):
        header, body = rows[0], rows[2:]
    else:
        header, body = rows[0], rows[1:]
    th = "".join(
        f"<th style='text-align:left;padding:6px 10px;border-bottom:1px solid #e5e7eb;"
        f"color:#374151;font-size:12px;font-weight:600;'>{_format_inline_md(c)}</th>"
        for c in header
    )
    trs = []
    for r in body:
        tds = "".join(
            f"<td style='padding:5px 10px;border-bottom:1px solid #f3f4f6;font-size:12.5px;color:#1f2937;'>"
            f"{_format_inline_md(c)}</td>"
            for c in r
        )
        trs.append(f"<tr>{tds}</tr>")
    return (
        "<div style='overflow-x:auto;margin:10px 0;'>"
        "<table style='border-collapse:collapse;width:100%;font-family:inherit;'>"
        f"<thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
    )


_STRAY_CHART_PLACEHOLDER_RE = re.compile(
    r"\{\s*(?:interactive_)?chart_id\s*:\s*\d+\s*\}", re.IGNORECASE
)
_INLINE_LATEX_NUM_RE = re.compile(r"(?<!\\)\$([+-]?\d[\d.,]*%?)(?<!\\)\$")


def markdown_to_html(md_text: str) -> str:
    """Converte Markdown simples para HTML seguro e legível em notebooks."""
    cleaned_md = _STRAY_CHART_PLACEHOLDER_RE.sub("", md_text or "")
    cleaned_md = _INLINE_LATEX_NUM_RE.sub(r"\1", cleaned_md)
    lines = cleaned_md.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            code_buf: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_buf.append(lines[i])
                i += 1
            i += 1
            out.append(
                "<pre style='background:#111827;color:#f3f4f6;padding:10px 12px;border-radius:8px;"
                "overflow-x:auto;font-size:12px;line-height:1.45;margin:8px 0;'><code>"
                f"{html.escape(chr(10).join(code_buf))}</code></pre>"
            )
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and "|" in lines[i + 1]:
            tbl: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i])
                i += 1
            out.append(_render_md_table(tbl))
            continue
        heading = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading:
            lvl = len(heading.group(1))
            size = {1: "16px", 2: "15px", 3: "14px", 4: "13.5px"}[lvl]
            out.append(
                f"<div style='font-weight:600;font-size:{size};margin:12px 0 4px;color:#111827;'>"
                f"{_format_inline_md(heading.group(2))}</div>"
            )
            i += 1
            continue
        if re.match(r"^[-*]\s+", stripped):
            items: list[str] = []
            while i < len(lines) and re.match(r"^[-*]\s+", lines[i].strip()):
                item_txt = re.sub(r"^[-*]\s+", "", lines[i].strip())
                items.append(f"<li style='margin:3px 0;'>{_format_inline_md(item_txt)}</li>")
                i += 1
            out.append(f"<ul style='margin:6px 0 8px 18px;padding:0;'>{''.join(items)}</ul>")
            continue
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_txt = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                items.append(f"<li style='margin:3px 0;'>{_format_inline_md(item_txt)}</li>")
                i += 1
            out.append(f"<ol style='margin:6px 0 8px 18px;padding:0;'>{''.join(items)}</ol>")
            continue
        para: list[str] = []
        while i < len(lines):
            cur = lines[i].strip()
            if (
                not cur
                or cur.startswith(("```", "|", "#"))
                or re.match(r"^([-*]|\d+\.)\s+", cur)
            ):
                break
            para.append(cur)
            i += 1
        out.append(
            f"<p style='margin:6px 0;line-height:1.6;color:#1f2937;'>"
            f"{_format_inline_md(' '.join(para))}</p>"
        )
    return "".join(out)


def _render_result_table(answer: AgentAnswer, max_rows: int = 20) -> str:
    res = answer.result
    if res is None or not res.columns:
        return ""
    shown = res.rows[:max_rows]
    ths = "".join(
        f"<th style='text-align:left;padding:5px 8px;border-bottom:1px solid #e5e7eb;"
        f"background:#f9fafb;color:#374151;font-size:11.5px;font-weight:600;'>{html.escape(c)}</th>"
        for c in res.columns
    )
    trs = []
    for row in shown:
        tds = "".join(
            f"<td style='padding:4px 8px;border-bottom:1px solid #f3f4f6;font-size:11.5px;color:#374151;'>"
            f"{html.escape('' if v is None else str(v))}</td>"
            for v in row
        )
        trs.append(f"<tr>{tds}</tr>")
    trunc = f" · {len(shown)}/{res.row_count} linhas" if res.row_count > max_rows or res.truncated else ""
    return (
        "<div style='margin:10px 0 6px;'>"
        f"<div style='font-size:11.5px;font-weight:600;color:#4b5563;margin-bottom:4px;'>"
        f"Último resultado DuckDB ({res.elapsed_ms:.1f} ms{html.escape(trunc)})</div>"
        "<div style='overflow-x:auto;border:1px solid #e5e7eb;border-radius:6px;background:#ffffff;'>"
        "<table style='border-collapse:collapse;width:100%;font-family:inherit;'>"
        f"<thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div></div>"
    )


def _render_charts(answer: AgentAnswer) -> str:
    parts: list[str] = []
    if getattr(answer, "interactive_charts", None):
        for ichart in answer.interactive_charts:
            parts.append(ichart.html)
    if answer.charts:
        max_bytes = 600_000
        for chart in answer.charts:
            if len(chart.png) > max_bytes:
                continue
            b64 = base64.b64encode(chart.png).decode("ascii")
            alt = html.escape(chart.spec.title or f"gráfico {chart.spec.kind}")
            parts.append(
                f"<img alt='{alt}' src='data:image/png;base64,{b64}' "
                "style='display:block;max-width:100%;border:1px solid #e5e7eb;"
                "border-radius:10px;margin:10px 0;'>"
            )
    return "".join(parts)


def _render_thoughts_section(thoughts: tuple[str, ...]) -> str:
    if not thoughts:
        return ""
    items = "".join(
        f"<div style='margin:6px 0;white-space:pre-wrap;font-size:12.5px;line-height:1.5;color:#4b5563;'>"
        f"{html.escape(t)}</div>"
        for t in thoughts
    )
    label = f"Pensamento ({len(thoughts)} {'etapa' if len(thoughts) == 1 else 'etapas'})"
    return (
        "<details style='margin:4px 0 10px;'>"
        "<summary style='cursor:pointer;font-size:12.5px;font-weight:500;color:#6b7280;"
        f"user-select:none;list-style:none;'>&#9656; {label}</summary>"
        "<div style='margin:6px 0 0 4px;padding:6px 0 6px 12px;border-left:2px solid #e5e7eb;'>"
        f"{items}</div></details>"
    )


def _render_details_section(answer: AgentAnswer) -> str:
    parts: list[str] = []
    table_html = _render_result_table(answer)
    if table_html:
        parts.append(table_html)

    if getattr(answer, "loaded_skills", None):
        pills = " ".join(
            f"<code style='background:#eef2ff;color:#3730a3;padding:2px 6px;border-radius:999px;"
            f"font-size:11px;'>{html.escape(sk)}</code>"
            for sk in answer.loaded_skills
        )
        parts.append(
            f"<div style='margin:6px 0;font-size:11.5px;color:#4b5563;'>"
            f"<strong>Skills carregadas sob demanda:</strong> {pills}</div>"
        )

    if answer.executed_sqls:
        sql_blocks: list[str] = []
        for idx, sql in enumerate(answer.executed_sqls, start=1):
            sql_blocks.append(
                f"<div style='margin:6px 0;'>"
                f"<div style='font-size:11px;font-weight:600;color:#6b7280;'>SQL #{idx}</div>"
                "<pre style='margin:3px 0 0;background:#111827;color:#e5e7eb;padding:8px 10px;"
                "border-radius:6px;overflow-x:auto;font-size:11.5px;line-height:1.4;'>"
                f"<code>{html.escape(sql)}</code></pre></div>"
            )
        parts.append("".join(sql_blocks))

    if answer.trace:
        steps: list[str] = []
        for entry in answer.trace:
            tool_name = str(entry.get("tool") or entry.get("repeated_tool_call") or "evento")
            ok_flag = entry.get("ok")
            status_txt = "OK" if ok_flag is True else (str(entry.get("error_code") or "ERRO") if ok_flag is False else "INFO")
            extra = []
            if entry.get("row_count") is not None:
                extra.append(f"{entry['row_count']} linhas")
            if entry.get("elapsed_ms") is not None:
                extra.append(f"{entry['elapsed_ms']} ms")
            meta_str = f" ({', '.join(extra)})" if extra else ""
            steps.append(
                f"<li style='margin:2px 0;font-size:11.5px;color:#4b5563;'>"
                f"<code>{html.escape(tool_name)}</code> · {html.escape(status_txt)}{html.escape(meta_str)}</li>"
            )
        parts.append(
            "<div style='margin:8px 0 4px;font-size:11.5px;font-weight:600;color:#4b5563;'>"
            f"Ferramentas ({answer.tool_calls_used})</div>"
            f"<ol style='margin:2px 0 6px 18px;padding:0;'>{''.join(steps)}</ol>"
        )

    lims_html = "".join(
        f"<li style='margin:2px 0;'>{html.escape(item)}</li>" for item in answer.limitations
    )
    parts.append(
        "<div style='margin-top:8px;padding-top:8px;border-top:1px solid #f3f4f6;"
        "font-size:11px;color:#6b7280;line-height:1.45;'>"
        f"<div><strong>Fonte:</strong> <code>{html.escape(answer.dataset_handle)}</code> "
        f"(v{html.escape(answer.dataset_version)}) · {html.escape(answer.granularity)}</div>"
        f"<ul style='margin:4px 0 0 16px;padding:0;'>{lims_html}</ul></div>"
    )

    summary_bits = [
        f"{len(answer.executed_sqls)} SQL",
        f"{answer.tool_calls_used} ferramentas",
        f"{answer.elapsed_ms:.0f} ms",
    ]
    if getattr(answer, "loaded_skills", None):
        summary_bits.append(f"{len(answer.loaded_skills)} skill(s)")
    if answer.total_tokens:
        summary_bits.append(f"{answer.total_tokens} tokens")
    summary_text = " · ".join(summary_bits)

    return (
        "<details style='margin-top:10px;border-top:1px solid #f3f4f6;padding-top:8px;'>"
        "<summary style='cursor:pointer;font-size:12px;color:#6b7280;user-select:none;"
        f"list-style:none;'>&#9656; Detalhes técnicos · {html.escape(summary_text)}</summary>"
        f"<div style='margin-top:8px;'>{''.join(parts)}</div></details>"
    )


def render_answer_html(
    answer: AgentAnswer,
    *,
    show_thoughts: bool = True,
    show_tool_calls: bool = True,
) -> str:
    """Renderiza `AgentAnswer` em um bloco de chat minimalista inspirado no Open WebUI."""
    dot_color, status_label = _STATUS_DOT.get(answer.status.value, ("#6b7280", answer.status.value))
    thoughts_html = _render_thoughts_section(answer.thoughts) if show_thoughts else ""
    conclusion_html = markdown_to_html(answer.conclusion)
    charts_html = _render_charts(answer)
    details_html = _render_details_section(answer) if show_tool_calls else ""

    return (
        "<div style='max-width:860px;font-family:-apple-system,BlinkMacSystemFont,system-ui,Roboto,sans-serif;"
        "color:#111827;background:#ffffff;border:1px solid #e5e7eb;border-radius:14px;"
        "padding:16px 20px;margin:10px 0;'>"
        # User bubble (right-aligned, Open WebUI style)
        "<div style='display:flex;justify-content:flex-end;margin-bottom:14px;'>"
        "<div style='max-width:82%;background:#f3f4f6;color:#111827;padding:9px 14px;"
        "border-radius:18px 18px 4px 18px;font-size:13.5px;line-height:1.45;'>"
        f"{html.escape(answer.question)}</div></div>"
        # Assistant header
        "<div style='display:flex;align-items:center;gap:8px;margin-bottom:6px;'>"
        "<span style='display:inline-flex;align-items:center;justify-content:center;width:24px;height:24px;"
        "border-radius:999px;background:#111827;color:#ffffff;font-size:11px;font-weight:700;'>TZ</span>"
        "<span style='font-weight:600;font-size:13.5px;color:#111827;'>TS-Zé</span>"
        f"<span style='width:7px;height:7px;border-radius:999px;background:{dot_color};display:inline-block;' "
        f"title='{html.escape(status_label)}'></span>"
        f"<span style='font-size:11.5px;color:#6b7280;'>{html.escape(answer.model_name)}</span>"
        "</div>"
        # Assistant body
        "<div style='padding-left:32px;'>"
        f"{thoughts_html}"
        f"<div style='font-size:14px;'>{conclusion_html}</div>"
        f"{charts_html}"
        f"{details_html}"
        "</div></div>"
    )
