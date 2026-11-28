"""Renderização HTML autocontida para `AgentAnswer` (`display(agent.ask(...))`).

Converte conclusões em Markdown para HTML seguro (escapado contra HTML arbitrário),
formata tabelas DuckDB e inclui seções retráteis (`<details>`) para:
1. Pensamento interno do modelo (`thoughts`);
2. Chamadas de ferramentas (`get_guidelines`, `get_catalog`, `run_query`) e SQL exato.
"""

from __future__ import annotations

import base64
import html
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tsze.agent.loop import AgentAnswer

_INLINE_TOKEN_RE = re.compile(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)")

_STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    "ANSWERED": ("#065f46", "#d1fae5", "#10b981"),
    "ABSTAINED": ("#92400e", "#fef3c7", "#f59e0b"),
    "BLOCKED": ("#991b1b", "#fee2e2", "#ef4444"),
    "ERROR": ("#7f1d1d", "#fecaca", "#dc2626"),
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
                "<code style='background:#f1f5f9;padding:1px 5px;border-radius:4px;"
                f"font-family:monospace;font-size:0.9em;'>{inner}</code>"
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
        f"<th style='text-align:left;padding:6px 10px;border-bottom:2px solid #cbd5e1;"
        f"background:#f8fafc;color:#0f172a;font-size:12px;'>{_format_inline_md(c)}</th>"
        for c in header
    )
    trs = []
    for r in body:
        tds = "".join(
            f"<td style='padding:5px 10px;border-bottom:1px solid #e2e8f0;font-size:12.5px;'>"
            f"{_format_inline_md(c)}</td>"
            for c in r
        )
        trs.append(f"<tr>{tds}</tr>")
    return (
        "<div style='overflow-x:auto;margin:8px 0;'>"
        "<table style='border-collapse:collapse;width:100%;font-family:sans-serif;'>"
        f"<thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
    )


def markdown_to_html(md_text: str) -> str:
    """Converte Markdown simples para HTML seguro e legível em notebooks."""
    lines = (md_text or "").splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            code_html = html.escape("\n".join(code_lines))
            out.append(
                "<pre style='background:#0f172a;color:#e2e8f0;padding:10px 12px;"
                f"border-radius:6px;overflow-x:auto;font-size:12px;'><code>{code_html}</code></pre>"
            )
            continue

        if stripped.startswith("|") and "|" in stripped[1:]:
            tbl_lines = [line]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            out.append(_render_md_table(tbl_lines))
            continue

        heading = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading:
            lvl = min(4, len(heading.group(1)) + 1)
            out.append(
                f"<h{lvl} style='margin:10px 0 6px;color:#0f172a;'>"
                f"{_format_inline_md(heading.group(2))}</h{lvl}>"
            )
            i += 1
            continue

        if re.match(r"^[-*]\s+", stripped):
            items: list[str] = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*]\s+", "", lines[i])
                items.append(f"<li style='margin:2px 0;'>{_format_inline_md(item_txt)}</li>")
                i += 1
            out.append(f"<ul style='margin:6px 0 8px 18px;padding:0;'>{''.join(items)}</ul>")
            continue

        if re.match(r"^\d+\.\s+", stripped):
            items_ol: list[str] = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_txt = re.sub(r"^\s*\d+\.\s+", "", lines[i])
                items_ol.append(f"<li style='margin:2px 0;'>{_format_inline_md(item_txt)}</li>")
                i += 1
            out.append(f"<ol style='margin:6px 0 8px 18px;padding:0;'>{''.join(items_ol)}</ol>")
            continue

        if stripped in ("---", "***"):
            out.append("<hr style='border:none;border-top:1px solid #e2e8f0;margin:10px 0;'>")
            i += 1
            continue

        para_lines = [stripped]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "|", "```", "-", "*"))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
        ):
            para_lines.append(lines[i].strip())
            i += 1
        body_p = _format_inline_md(" ".join(para_lines))
        out.append(f"<p style='margin:6px 0;line-height:1.5;'>{body_p}</p>")
    return "\n".join(out)


def _render_result_table(answer: AgentAnswer) -> str:
    res = answer.result
    if res is None or not res.columns:
        return ""
    max_preview = 20
    ths = "".join(
        f"<th style='text-align:left;padding:6px 10px;border-bottom:2px solid #cbd5e1;"
        f"background:#eff6ff;color:#1e3a8a;font-size:12px;'>{html.escape(str(c))}</th>"
        for c in res.columns
    )
    trs: list[str] = []
    for row in res.rows[:max_preview]:
        tds = "".join(
            f"<td style='padding:5px 10px;border-bottom:1px solid #e2e8f0;font-size:12px;'>"
            f"{html.escape('NULL' if v is None else str(v))}</td>"
            for v in row
        )
        trs.append(f"<tr>{tds}</tr>")
    trunc_note = ""
    if res.row_count > max_preview or res.truncated:
        trunc_note = (
            f"<div style='font-size:11.5px;color:#475569;margin-top:4px;'>"
            f"Exibindo {min(len(res.rows), max_preview)} de {res.row_count} linha(s) "
            f"(execução DuckDB em {res.elapsed_ms:.1f} ms).</div>"
        )
    return (
        "<div style='margin:12px 0;'>"
        "<div style='font-weight:600;color:#0f172a;margin-bottom:4px;font-size:13px;'>"
        "Resultado Real no DuckDB</div>"
        "<div style='overflow-x:auto;border:1px solid #cbd5e1;border-radius:6px;'>"
        "<table style='border-collapse:collapse;width:100%;font-family:sans-serif;'>"
        f"<thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
        f"{trunc_note}</div>"
    )


def _render_charts(answer: AgentAnswer) -> str:
    if not answer.charts:
        return ""
    max_bytes = 600_000
    imgs: list[str] = []
    for chart in answer.charts:
        if len(chart.png) > max_bytes:
            continue
        b64 = base64.b64encode(chart.png).decode("ascii")
        alt = html.escape(chart.spec.title or f"gráfico {chart.spec.kind}")
        imgs.append(
            f"<img alt='{alt}' src='data:image/png;base64,{b64}' "
            "style='max-width:100%;border:1px solid #e2e8f0;border-radius:6px;margin:6px 0;'>"
        )
    if not imgs:
        return ""
    return (
        "<div style='margin:12px 0;'>"
        "<div style='font-weight:600;color:#0f172a;margin-bottom:4px;font-size:13px;'>"
        "Gráfico</div>" + "".join(imgs) + "</div>"
    )


def _render_thoughts_details(thoughts: tuple[str, ...]) -> str:
    count = len(thoughts)
    summary_label = f"Pensamento do TS-Zé ({count} bloco(s) — clique para expandir)"
    if thoughts:
        blocks = "".join(
            "<div style='margin:6px 0;padding:8px 10px;background:#ffffff;"
            "border-left:3px solid #6366f1;border-radius:4px;font-size:12.5px;'>"
            f"<div style='font-size:11px;color:#4f46e5;font-weight:600;'>Passo {idx}</div>"
            f"{markdown_to_html(t)}</div>"
            for idx, t in enumerate(thoughts, start=1)
        )
    else:
        blocks = (
            "<p style='margin:6px 0;font-size:12px;color:#475569;'>"
            "O modelo respondeu diretamente via chamadas de ferramenta sem expor blocos "
            "internos de <code>thinking</code> nesta rodada.</p>"
        )
    return (
        "<details style='margin:10px 0;border:1px solid #c7d2fe;background:#eef2ff;"
        "border-radius:6px;padding:8px 12px;'>"
        f"<summary style='cursor:pointer;font-weight:600;color:#312e81;font-size:13px;'>"
        f"{html.escape(summary_label)}</summary>"
        f"<div style='margin-top:8px;'>{blocks}</div></details>"
    )


def _render_tools_details(answer: AgentAnswer) -> str:
    trace_items: list[dict[str, Any]] = [dict(t) for t in answer.trace]
    sqls = list(answer.executed_sqls) or ([answer.executed_sql] if answer.executed_sql else [])
    summary_label = (
        f"Chamadas de Ferramentas ({answer.tool_calls_used}) & SQL Executado ({len(sqls)}) "
        "— clique para expandir"
    )
    rows_html: list[str] = []
    for idx, step in enumerate(trace_items, start=1):
        tool_name = str(step.get("tool") or step.get("llm_error") or "evento")
        if "transient_retry" in step:
            badge_bg, badge_fg, badge_txt = "#fef3c7", "#92400e", "RETRY"
        elif step.get("ok") is True:
            badge_bg, badge_fg, badge_txt = "#d1fae5", "#065f46", "OK"
        elif step.get("ok") is False or step.get("llm_error"):
            badge_bg = "#fee2e2"
            badge_fg = "#991b1b"
            badge_txt = str(step.get("error_code") or "ERR")
        else:
            badge_bg, badge_fg, badge_txt = "#e2e8f0", "#334155", "INFO"

        meta_bits: list[str] = [f"iter {step.get('iteration', '?')}"]
        if step.get("row_count") is not None:
            meta_bits.append(f"{step['row_count']} linha(s)")
        if step.get("elapsed_ms") is not None:
            meta_bits.append(f"{step['elapsed_ms']} ms")
        preview = str(step.get("args_preview") or step.get("message") or "").strip()
        preview_html = (
            "<pre style='margin:6px 0 0;background:#0f172a;color:#e2e8f0;padding:8px;"
            f"border-radius:4px;overflow-x:auto;font-size:11.5px;'><code>{html.escape(preview)}"
            "</code></pre>"
            if preview
            else ""
        )
        rows_html.append(
            "<div style='margin:6px 0;padding:8px 10px;background:#ffffff;"
            "border:1px solid #cbd5e1;border-radius:4px;'>"
            f"<div style='font-size:12.5px;'><strong>#{idx} {html.escape(tool_name)}</strong> "
            f"<span style='background:{badge_bg};color:{badge_fg};padding:1px 6px;"
            f"border-radius:999px;font-size:11px;font-weight:600;'>{html.escape(badge_txt)}</span>"
            f" <span style='color:#64748b;font-size:11.5px;'>({html.escape(', '.join(meta_bits))})"
            f"</span></div>{preview_html}</div>"
        )

    sql_section = ""
    if sqls:
        sql_blocks = "".join(
            "<div style='margin:6px 0;'>"
            f"<div style='font-size:11.5px;font-weight:600;color:#334155;'>SQL Executado #{i}</div>"
            "<pre style='margin:4px 0 0;background:#0f172a;color:#38bdf8;padding:8px 10px;"
            f"border-radius:4px;overflow-x:auto;font-size:11.5px;'><code>{html.escape(s)}</code></pre>"
            "</div>"
            for i, s in enumerate(sqls, start=1)
        )
        sql_section = f"<div style='margin-top:8px;'>{sql_blocks}</div>"

    body = "".join(rows_html) + sql_section
    if not body:
        body = (
            "<p style='margin:6px 0;font-size:12px;color:#475569;'>"
            "Nenhuma ferramenta externa foi invocada.</p>"
        )

    return (
        "<details style='margin:10px 0;border:1px solid #cbd5e1;background:#f8fafc;"
        "border-radius:6px;padding:8px 12px;'>"
        f"<summary style='cursor:pointer;font-weight:600;color:#0f172a;font-size:13px;'>"
        f"{html.escape(summary_label)}</summary>"
        f"<div style='margin-top:8px;'>{body}</div></details>"
    )


def render_answer_html(
    answer: AgentAnswer,
    *,
    show_thoughts: bool = True,
    show_tool_calls: bool = True,
) -> str:
    """Renderiza `AgentAnswer` em HTML rico e seguro para `IPython.display.display()`."""
    fg, bg, border = _STATUS_STYLE.get(
        answer.status.value, ("#1e293b", "#f1f5f9", "#64748b")
    )
    thoughts_html = _render_thoughts_details(answer.thoughts) if show_thoughts else ""
    tools_html = _render_tools_details(answer) if show_tool_calls else ""
    table_html = _render_result_table(answer)
    conclusion_html = markdown_to_html(answer.conclusion)
    lims_html = "".join(f"<li>{html.escape(lim)}</li>" for lim in answer.limitations)

    return (
        f"<div style='font-family:system-ui,-apple-system,sans-serif;color:#1e293b;"
        f"background:#ffffff;border:1px solid #cbd5e1;border-left:5px solid {border};"
        "border-radius:8px;padding:14px 18px;margin:8px 0;'>"
        "<div style='display:flex;flex-wrap:wrap;justify-content:space-between;"
        "align-items:center;gap:8px;margin-bottom:10px;'>"
        f"<span style='background:{bg};color:{fg};padding:3px 10px;border-radius:999px;"
        f"font-weight:700;font-size:12px;'>TS-Zé · {html.escape(answer.status.value)}</span>"
        f"<span style='font-size:12px;color:#475569;'>"
        f"modelo: <code>{html.escape(answer.model_name)}</code> · "
        f"{answer.iterations_used} iterações · {answer.tool_calls_used} ferramentas · "
        f"{answer.elapsed_ms:.0f} ms · {answer.total_tokens} tokens</span></div>"
        "<div style='background:#f8fafc;border-radius:6px;padding:8px 12px;"
        "margin-bottom:10px;font-size:13.5px;'>"
        f"<strong>Pergunta:</strong> {html.escape(answer.question)}</div>"
        f"<div style='font-size:13.5px;'>{conclusion_html}</div>"
        f"{table_html}{_render_charts(answer)}{thoughts_html}{tools_html}"
        "<div style='margin-top:12px;padding-top:8px;border-top:1px solid #e2e8f0;"
        "font-size:11.5px;color:#475569;'>"
        f"<div><strong>Dataset:</strong> <code>{html.escape(answer.dataset_handle)}</code> "
        f"(v{html.escape(answer.dataset_version)}, esquema {html.escape(answer.schema_version)}) · "
        f"<strong>Granularidade:</strong> {html.escape(answer.granularity)}</div>"
        f"<div><strong>Metodologia:</strong> {html.escape(answer.methodology)}</div>"
        f"<ul style='margin:4px 0 0 18px;padding:0;'>{lims_html}</ul>"
        "</div></div>"
    )
