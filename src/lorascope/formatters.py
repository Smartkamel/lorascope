"""Terminal, JSON, and self-contained interactive HTML report formatters."""

from __future__ import annotations

import html
import json
import math
import os
import sys
from typing import Any

from .analyzer import AdapterReport, DiffReport, LayerMetrics


def _use_color(force_color: bool | None = None) -> bool:
    if force_color is not None:
        return force_color
    if os.environ.get("NO_COLOR") is not None:
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


class _Ansi:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def wrap(self, text: str, code: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self.wrap(text, "1")

    def dim(self, text: str) -> str:
        return self.wrap(text, "2")

    def green(self, text: str) -> str:
        return self.wrap(text, "32")

    def yellow(self, text: str) -> str:
        return self.wrap(text, "33")

    def red(self, text: str) -> str:
        return self.wrap(text, "31")

    def cyan(self, text: str) -> str:
        return self.wrap(text, "36")


def _fmt_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _fmt_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _fmt_float(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Inf"
    return f"{value:.{digits}f}"


def _short_layer_name(name: str, max_len: int = 44) -> str:
    trimmed = name.removeprefix("base_model.model.")
    if len(trimmed) <= max_len:
        return trimmed
    return "..." + trimmed[-(max_len - 3) :]


def _bar(ratio: float, width: int = 12) -> str:
    clamped = max(0.0, min(1.0, ratio))
    filled = round(clamped * width)
    return "[" + ("#" * filled) + ("." * (width - filled)) + "]"


def _render_table(headers: list[str], rows: list[list[str]], right_align: set[int]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def fmt_row(cols: list[str]) -> str:
        parts = []
        for idx, col in enumerate(cols):
            if idx in right_align:
                parts.append(col.rjust(widths[idx]))
            else:
                parts.append(col.ljust(widths[idx]))
        return "  ".join(parts)

    sep = "  ".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    lines.extend(fmt_row(r) for r in rows)
    return lines


def format_inspect_terminal(
    report: AdapterReport,
    *,
    top: int = 12,
    all_layers: bool = False,
    color: bool | None = None,
) -> str:
    """Format an AdapterReport as a compact terminal diagnostic summary."""
    ansi = _Ansi(_use_color(color))
    lines: list[str] = []

    status_badge = report.status
    if report.status == "HEALTHY":
        status_badge = ansi.green(report.status)
    elif report.status == "WARN":
        status_badge = ansi.yellow(report.status)
    else:
        status_badge = ansi.red(report.status)

    lines.append(f"{ansi.bold('lorascope inspect')}  {ansi.cyan(report.source)}")
    lines.append(
        f"Status: {status_badge} | Format: {report.format_name} | "
        f"Layers: {report.layer_count} | Params: {_fmt_params(report.total_params)} "
        f"({_fmt_bytes(report.disk_bytes)})"
    )
    dtype_text = ", ".join(f"{k}({v})" for k, v in sorted(report.dtypes.items())) or "none"
    cfg = report.config
    cfg_bits = [f"adapter={report.selected_adapter}", f"dtypes={dtype_text}"]
    if cfg.r is not None:
        cfg_bits.append(f"r={cfg.r}")
    if cfg.lora_alpha is not None:
        cfg_bits.append(f"alpha={cfg.lora_alpha:g}")
    if cfg.use_rslora:
        cfg_bits.append("rslora=on")
    if cfg.use_dora:
        cfg_bits.append("dora=on")
    lines.append(ansi.dim(" | ".join(cfg_bits)))
    lines.append(
        f"Mean effective rank: {report.mean_effective_rank:.2f} "
        f"({report.mean_utilization * 100:.1f}% utilization) | "
        f"Max rank@95% energy: {report.recommended_rank_95}"
    )

    if report.module_groups:
        lines.append("")
        lines.append(ansi.bold("Module Summary"))
        group_rows = [
            [
                g.module_type,
                str(g.layer_count),
                _fmt_params(g.total_params),
                f"{g.mean_effective_rank:.2f}",
                f"{g.mean_utilization * 100:.1f}% {_bar(g.mean_utilization, 10)}",
                _fmt_float(g.mean_delta_frobenius, 3),
                f"{g.untrained_count}/{g.collapsed_count}",
            ]
            for g in report.module_groups
        ]
        lines.extend(
            _render_table(
                ["Module", "Count", "Params", "EffRank", "Utilization", "Mean ||dW||", "Zero/LowR"],
                group_rows,
                right_align={1, 2, 3, 5, 6},
            )
        )

    if report.layers:
        lines.append("")
        ordered = sorted(
            report.layers,
            key=lambda m: (
                0 if any(i.severity == "error" for i in m.issues) else 1,
                0 if m.issues else 1,
                -(m.delta_frobenius if math.isfinite(m.delta_frobenius) else -1.0),
            ),
        )
        shown = ordered if all_layers else ordered[:top]
        title = f"Layers ({len(shown)} of {len(report.layers)})"
        lines.append(ansi.bold(title))

        layer_rows: list[list[str]] = []
        for m in shown:
            flags = ",".join(i.code for i in m.issues) if m.issues else "OK"
            fp16_txt = (
                "OVF"
                if m.fp16_overflow
                else ("UNF" if m.fp16_underflow else f"{(m.fp16_rel_error or 0.0) * 100:.2f}%")
            )
            layer_rows.append(
                [
                    _short_layer_name(m.name),
                    f"{m.effective_rank:.1f}/{m.rank}",
                    f"{m.rank_95}",
                    _fmt_float(m.delta_frobenius, 3),
                    fp16_txt,
                    flags,
                ]
            )
        lines.extend(
            _render_table(
                ["Layer", "EffR/r", "r@95%", "||dW||_F", "fp16 err", "Flags"],
                layer_rows,
                right_align={1, 2, 3, 4},
            )
        )

    if report.issues:
        lines.append("")
        lines.append(ansi.bold(f"Findings ({len(report.issues)})"))
        for issue in report.issues[:20]:
            tag = f"[{issue.severity.upper()}:{issue.code}]"
            if issue.severity == "error":
                tag = ansi.red(tag)
            elif issue.severity == "warn":
                tag = ansi.yellow(tag)
            loc = f" {_short_layer_name(issue.layer, 48)}:" if issue.layer else ""
            lines.append(f"  {tag}{loc} {issue.message}")
        if len(report.issues) > 20:
            lines.append(ansi.dim(f"  ... and {len(report.issues) - 20} more findings"))

    return "\n".join(lines)


def format_rank_terminal(
    report: AdapterReport,
    *,
    energy: float = 0.95,
    color: bool | None = None,
) -> str:
    """Format a focused rank utilization and pruning recommendation table."""
    ansi = _Ansi(_use_color(color))
    lines = [
        f"{ansi.bold('lorascope rank')}  {ansi.cyan(report.source)}",
        f"Mean effective rank: {report.mean_effective_rank:.2f} | "
        f"Mean utilization: {report.mean_utilization * 100:.1f}%",
        "",
    ]

    rows: list[list[str]] = []
    for m in sorted(report.layers, key=lambda x: x.rank_utilization):
        if energy <= 0.90:
            target_r = m.rank_90
        elif energy <= 0.95:
            target_r = m.rank_95
        else:
            target_r = m.rank_99

        if m.rank > 0 and target_r > 0 and target_r <= m.rank // 2:
            suggestion = f"try r={max(1, target_r)}"
        elif m.delta_frobenius == 0.0:
            suggestion = "zero/untrained"
        else:
            suggestion = "keep"

        rows.append(
            [
                _short_layer_name(m.name),
                str(m.rank),
                f"{m.effective_rank:.2f}",
                str(m.rank_90),
                str(m.rank_95),
                str(m.rank_99),
                f"{m.rank_utilization * 100:.1f}%",
                suggestion,
            ]
        )

    lines.extend(
        _render_table(
            ["Layer", "r", "EffRank", "r@90%", "r@95%", "r@99%", "Util", "Suggestion"],
            rows,
            right_align={1, 2, 3, 4, 5, 6},
        )
    )
    return "\n".join(lines)


def format_diff_terminal(
    report: DiffReport,
    *,
    top: int = 15,
    all_layers: bool = False,
    color: bool | None = None,
) -> str:
    """Format a DiffReport comparing two LoRA checkpoints."""
    ansi = _Ansi(_use_color(color))
    lines = [
        f"{ansi.bold('lorascope diff')}  {ansi.cyan(report.source_a)} -> {ansi.cyan(report.source_b)}",
        f"Common: {report.common_layers} | Only in A: {report.only_in_a} | "
        f"Only in B: {report.only_in_b} | Incompatible: {report.incompatible_layers}",
        f"Mean cosine similarity: {_fmt_float(report.mean_cosine_similarity, 4)} | "
        f"Mean relative delta: {_fmt_float(report.mean_relative_change, 4)}",
        "",
    ]

    ordered = sorted(
        report.layers,
        key=lambda d: (
            0 if d.status != "common" else 1,
            -(
                d.delta_frobenius
                if d.delta_frobenius is not None and math.isfinite(d.delta_frobenius)
                else -1.0
            ),
        ),
    )
    shown = ordered if all_layers else ordered[:top]
    rows: list[list[str]] = []
    for d in shown:
        rank_str = f"{d.rank_a or '-'}->{d.rank_b or '-'}"
        eff_str = (
            f"{_fmt_float(d.effective_rank_a, 1)}->{_fmt_float(d.effective_rank_b, 1)}"
            if d.status == "common"
            else "-"
        )
        rows.append(
            [
                _short_layer_name(d.name),
                d.status,
                rank_str,
                _fmt_float(d.cosine_similarity, 4),
                _fmt_float(d.delta_frobenius, 4),
                _fmt_float(d.relative_change, 3),
                eff_str,
            ]
        )

    lines.extend(
        _render_table(
            ["Layer", "Status", "Rank", "Cosine", "||dW_B-dW_A||", "RelChg", "EffRank"],
            rows,
            right_align={2, 3, 4, 5, 6},
        )
    )
    return "\n".join(lines)


def _sanitize_for_json(obj: Any) -> Any:
    """Replace non-standard NaN/Inf floats with None for strict RFC-8259 JSON output."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def to_json(report: AdapterReport | DiffReport) -> str:
    return json.dumps(_sanitize_for_json(report.to_dict()), indent=2)


def _sparkline_svg(values: list[float], width: int = 96, height: int = 24) -> str:
    if not values:
        return '<span class="muted">-</span>'
    peak = max(values)
    if peak <= 0.0:
        return '<span class="muted">0</span>'
    n = len(values)
    bar_w = max(2.0, (width - 2.0) / n)
    rects: list[str] = []
    for idx, val in enumerate(values):
        h = max(1.0, (val / peak) * (height - 2.0))
        x = 1.0 + idx * bar_w
        y = height - 1.0 - h
        rects.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(1.0, bar_w - 1.0):.1f}" '
            f'height="{h:.1f}" rx="1" fill="#38bdf8" />'
        )
    return f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">{"".join(rects)}</svg>'


def _layer_status_badge(m: LayerMetrics) -> str:
    if any(i.severity == "error" for i in m.issues):
        codes = ", ".join(i.code for i in m.issues)
        return f'<span class="badge err">{html.escape(codes)}</span>'
    if m.issues:
        codes = ", ".join(i.code for i in m.issues)
        return f'<span class="badge warn">{html.escape(codes)}</span>'
    return '<span class="badge ok">OK</span>'


def render_html_report(report: AdapterReport) -> str:
    """Render a self-contained interactive dark-mode HTML diagnostic report."""
    status_cls = {"HEALTHY": "ok", "WARN": "warn", "ERROR": "err"}.get(report.status, "warn")
    esc = html.escape

    group_bars_html: list[str] = []
    for g in report.module_groups:
        pct = max(0.0, min(100.0, g.mean_utilization * 100.0))
        group_bars_html.append(
            f"""
            <div class="bar-row">
              <div class="bar-label">{esc(g.module_type)} <span class="muted">({g.layer_count})</span></div>
              <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>
              <div class="bar-val">{g.mean_effective_rank:.2f} ({pct:.1f}%)</div>
            </div>
            """
        )

    findings_html: list[str] = []
    for issue in report.issues:
        cls = "err" if issue.severity == "error" else ("warn" if issue.severity == "warn" else "ok")
        loc = f"<code>{esc(_short_layer_name(issue.layer, 60))}</code> " if issue.layer else ""
        findings_html.append(
            f'<li><span class="badge {cls}">{esc(issue.code)}</span> {loc}{esc(issue.message)}</li>'
        )

    table_rows: list[str] = []
    for m in report.layers:
        fp16_cell = (
            "OVERFLOW"
            if m.fp16_overflow
            else ("UNDERFLOW" if m.fp16_underflow else f"{(m.fp16_rel_error or 0.0) * 100:.3f}%")
        )
        util_pct = m.rank_utilization * 100.0
        table_rows.append(
            f"""
            <tr data-status="{"err" if any(i.severity == "error" for i in m.issues) else ("warn" if m.issues else "ok")}">
              <td class="mono" title="{esc(m.name)}">{esc(_short_layer_name(m.name, 54))}</td>
              <td>{esc(m.module_type)}</td>
              <td class="num" data-val="{m.rank}">{m.rank}</td>
              <td class="num" data-val="{m.effective_rank:.4f}">{m.effective_rank:.2f}</td>
              <td class="num" data-val="{util_pct:.4f}">{util_pct:.1f}%</td>
              <td class="num" data-val="{m.rank_95}">{m.rank_95}</td>
              <td class="num" data-val="{m.delta_frobenius if math.isfinite(m.delta_frobenius) else -1:.6f}">{_fmt_float(m.delta_frobenius, 4)}</td>
              <td class="num">{fp16_cell}</td>
              <td>{_sparkline_svg(m.singular_values)}</td>
              <td>{_layer_status_badge(m)}</td>
            </tr>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>lorascope report: {esc(report.source)}</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --border: #1f2937;
    --text: #e5e7eb; --muted: #9ca3af; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 28px; line-height: 1.45; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; margin-bottom: 22px; }}
  h1 {{ margin: 0; font-size: 1.45rem; }}
  h2 {{ margin: 0 0 12px 0; font-size: 1.05rem; color: #f3f4f6; }}
  .muted {{ color: var(--muted); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.84rem; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .card, .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .panel {{ margin-bottom: 20px; }}
  .k {{ font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .v {{ font-size: 1.35rem; font-weight: 600; margin-top: 4px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; }}
  .badge.ok {{ background: rgba(34,197,94,0.16); color: #86efac; }}
  .badge.warn {{ background: rgba(245,158,11,0.18); color: #fcd34d; }}
  .badge.err {{ background: rgba(239,68,68,0.18); color: #fca5a5; }}
  .bar-row {{ display: grid; grid-template-columns: 180px 1fr 130px; align-items: center; gap: 12px; margin: 8px 0; font-size: 0.88rem; }}
  .bar-track {{ height: 10px; background: #1f2937; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: linear-gradient(90deg, #0284c7, #38bdf8); border-radius: 999px; }}
  .bar-val {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .controls {{ display: flex; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }}
  input, select {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 0.88rem; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
  th {{ color: var(--muted); cursor: pointer; user-select: none; font-weight: 600; }}
  th:hover {{ color: var(--accent); }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  ul.findings {{ margin: 0; padding-left: 18px; display: flex; flex-direction: column; gap: 6px; font-size: 0.88rem; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>lorascope <span class="badge {status_cls}">{esc(report.status)}</span></h1>
      <div class="muted mono">{esc(report.source)} ({esc(report.format_name)}, adapter={esc(report.selected_adapter)})</div>
    </div>
    <div class="muted">{_fmt_bytes(report.disk_bytes)} | {_fmt_params(report.total_params)} params</div>
  </header>

  <section class="cards">
    <div class="card"><div class="k">LoRA Layers</div><div class="v">{report.layer_count}</div></div>
    <div class="card"><div class="k">Mean Effective Rank</div><div class="v">{report.mean_effective_rank:.2f}</div></div>
    <div class="card"><div class="k">Mean Utilization</div><div class="v">{report.mean_utilization * 100:.1f}%</div></div>
    <div class="card"><div class="k">Max Rank @ 95% Energy</div><div class="v">{report.recommended_rank_95}</div></div>
    <div class="card"><div class="k">Findings</div><div class="v">{len(report.issues)}</div></div>
  </section>

  <section class="panel">
    <h2>Rank Utilization by Module Type</h2>
    {"".join(group_bars_html) if group_bars_html else '<p class="muted">No layers found.</p>'}
  </section>

  {f'<section class="panel"><h2>Findings ({len(report.issues)})</h2><ul class="findings">{"".join(findings_html)}</ul></section>' if findings_html else ""}

  <section class="panel">
    <h2>Layer Breakdown</h2>
    <div class="controls">
      <input id="search" type="text" placeholder="Filter layers..." />
      <select id="statusFilter">
        <option value="all">All statuses</option>
        <option value="err">Errors only</option>
        <option value="warn">Warnings only</option>
        <option value="ok">Healthy only</option>
      </select>
    </div>
    <div class="table-wrap">
      <table id="layerTable">
        <thead>
          <tr>
            <th data-col="0">Layer</th>
            <th data-col="1">Module</th>
            <th class="num" data-col="2" data-num="1">r</th>
            <th class="num" data-col="3" data-num="1">EffRank</th>
            <th class="num" data-col="4" data-num="1">Util</th>
            <th class="num" data-col="5" data-num="1">r@95%</th>
            <th class="num" data-col="6" data-num="1">||dW||_F</th>
            <th class="num" data-col="7">fp16 err</th>
            <th>Spectrum</th>
            <th data-col="9">Flags</th>
          </tr>
        </thead>
        <tbody>
          {"".join(table_rows)}
        </tbody>
      </table>
    </div>
  </section>
</div>
<script>
  const search = document.getElementById('search');
  const statusFilter = document.getElementById('statusFilter');
  const tbody = document.querySelector('#layerTable tbody');
  const rows = Array.from(tbody.querySelectorAll('tr'));
  function applyFilter() {{
    const q = search.value.toLowerCase();
    const st = statusFilter.value;
    for (const r of rows) {{
      const txt = r.cells[0].textContent.toLowerCase() + ' ' + r.cells[1].textContent.toLowerCase();
      const matchQ = !q || txt.includes(q);
      const matchS = st === 'all' || r.dataset.status === st;
      r.style.display = (matchQ && matchS) ? '' : 'none';
    }}
  }}
  search.addEventListener('input', applyFilter);
  statusFilter.addEventListener('change', applyFilter);
  let sortDir = 1;
  document.querySelectorAll('#layerTable th[data-col]').forEach(th => {{
    th.addEventListener('click', () => {{
      const col = Number(th.dataset.col);
      const isNum = th.dataset.num === '1';
      sortDir *= -1;
      rows.sort((a, b) => {{
        const av = isNum ? Number(a.cells[col].dataset.val || 0) : a.cells[col].textContent;
        const bv = isNum ? Number(b.cells[col].dataset.val || 0) : b.cells[col].textContent;
        return av < bv ? -sortDir : (av > bv ? sortDir : 0);
      }});
      rows.forEach(r => tbody.appendChild(r));
    }});
  }});
</script>
</body>
</html>
"""
