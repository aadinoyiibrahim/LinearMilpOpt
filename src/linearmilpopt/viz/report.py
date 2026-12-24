"""Write a self-contained HTML report: KPI tiles plus interactive figures."""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

from linearmilpopt.viz.export import REPORT_ACTIONS, chart_config
from linearmilpopt.viz.theme import FONT, palette


def fmt(value: Any) -> str:
    """Compact human formatting for KPI values."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value != 0 and abs(value) < 1e-2:
            return f"{value:.2e}"
        return f"{value:,.2f}" if abs(value) < 1e6 else f"{value:,.0f}"
    return "—" if value is None else str(value)


def run_kpis(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Standard tiles for a single solve."""
    tiles: dict[str, Any] = {
        "Status": summary.get("status"),
        "Objective": summary.get("objective"),
        "Gap": summary.get("gap"),
        "Runtime (s)": summary.get("runtime_s"),
        "Backend": summary.get("backend"),
    }
    if summary.get("reference") is not None:
        tiles["Known optimum"] = summary["reference"]
        tiles["Deviation"] = summary.get("reference_gap")
    return tiles


def model_subtitle(summary: Mapping[str, Any]) -> str:
    """One-line model size description."""
    stats = summary.get("model", {})
    return ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in stats.items())


def write_report(
    path: Path,
    title: str,
    figures: Sequence[go.Figure],
    *,
    kpis: Mapping[str, Any],
    subtitle: str = "",
    dark: bool = False,
) -> Path:
    """Embed Plotly once for portable reports with figure downloads and print styles."""
    p = palette(dark)
    tiles = "".join(
        f'<div class="kpi"><div class="v">{html.escape(fmt(value))}</div>'
        f'<div class="l">{html.escape(label)}</div></div>'
        for label, value in kpis.items()
    )
    sections = [
        fig.to_html(
            full_html=False, include_plotlyjs=i == 0, auto_play=False, config=chart_config(fig)
        )
        for i, fig in enumerate(figures)
    ]
    actions = (
        '<div class="actions"><output></output><button data-format="svg">SVG</button>'
        '<button data-format="png">PNG · 3×</button></div>'
    )
    panels = [f"<section>{s}{actions}</section>" for s in sections]
    if [fig.layout.meta for fig in figures[:2]] == [{"panel": "routes"}, {"panel": "loads"}]:
        panels[:2] = ['<div class="fleet">' + "".join(panels[:2]) + "</div>"]
    body = "".join(panels)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{margin:0;background:{p.surface};color:{p.ink};font-family:{FONT}}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px}}
h1{{font-size:22px;margin:0 0 4px}}
.sub{{color:{p.ink_secondary};font-size:13px;margin-bottom:16px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  gap:12px;margin-bottom:16px}}
.kpi{{background:{p.surface};border:1px solid {p.border};border-radius:8px;
  padding:12px 14px}}
.kpi .v{{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}}
.kpi .l{{color:{p.ink_secondary};font-size:12px;margin-top:2px}}
section{{background:{p.surface};border:1px solid {p.border};border-radius:8px;
  margin-bottom:16px;padding:8px}}
@media screen and (min-width:800px){{
  .fleet{{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:16px;align-items:start}}
}}
.actions{{display:flex;justify-content:flex-end;align-items:center;gap:8px}}
button{{background:{p.page};color:{p.ink};border:1px solid {p.axis};border-radius:6px;
  padding:7px 12px;cursor:pointer;font:inherit;font-size:13px}}
button:hover{{border-color:{p.flow}}}
.print{{float:right}}
@media print{{
  @page{{size:A4 portrait;margin:10mm}}
  *{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}
  main{{padding:0}}
  .kpis{{grid-template-columns:repeat(3,1fr)}}
  section{{break-inside:avoid;border:0;padding:0;overflow:hidden}}
  .actions,.print,.modebar{{display:none!important}}
  section > div:first-child{{zoom:0.64;width:1080px}}
}}
</style></head><body><main>
<button class="print" onclick="window.print()">Print / Save PDF</button>
<h1>{html.escape(title)}</h1><div class="sub">{html.escape(subtitle)}</div>
<div class="kpis">{tiles}</div>{body}</main>{REPORT_ACTIONS}</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
