"""Render the German transport preset with Plotly and headless Chrome.

Run from the repository root with
``uv run --extra app --extra highs --with playwright python scripts/make_readme_gif.py``.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from plotly.offline import get_plotlyjs

from linearmilpopt.core.config import BackendName, load_config
from linearmilpopt.core.result import SolveStatus
from linearmilpopt.problems.registry import model_from_config
from linearmilpopt.problems.transport import TransportInstance, TransportSolution
from linearmilpopt.viz.theme import LIGHT
from linearmilpopt.viz.transport import flow_map

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/transport_de_cities.toml"
OUT = ROOT / "docs" / "assets" / "transport_flows.gif"

PAGE = """<!doctype html><meta charset="utf-8"><style>
body{margin:0;color:#163b65;font:16px Arial,sans-serif}
header{margin:22px 26px 0;height:76px;display:grid;grid-template-columns:1fr auto;
align-items:center;gap:6px 12px}
small{font-size:13px;font-weight:bold;letter-spacing:1.6px;color:#007869}
strong{font-size:22px}span{color:#475569;text-align:right}
.track{margin:12px 26px 0;background:#e2e8f0;height:4px}
#progress{height:100%;background:#008779}
</style><header><small>GERMANY &nbsp; / &nbsp; OPTIMAL TRANSPORT</small><span id="step"></span>
<strong id="route"></strong><span id="cost"></span></header>
<div class="track"><div id="progress"></div></div><div id="map"></div>"""

DRAW = """async ([spec,step,route,cost,progress]) => {
  for (const [id,value] of Object.entries({step,route,cost}))
    document.getElementById(id).textContent=value;
  document.getElementById("progress").style.width=progress+"%";
  const {data,layout}=JSON.parse(spec);
  await Plotly.react("map",data,layout,{staticPlot:true});
}"""


def frames(inst: TransportInstance, sol: TransportSolution) -> list[Image.Image]:
    """Reveal each shipment, checking the accumulated cost before rendering."""
    routes = sol.routes()
    costs = np.cumsum([flow * inst.cost[i, j] for i, j, flow in routes])
    if not len(routes) or not np.isclose(costs[-1], sol.total_cost, rtol=1e-9):
        raise RuntimeError("Route costs do not add up to the objective")
    fig = flow_map(inst, sol)
    fig.update_layout(
        width=720,
        height=700,
        title_text="",
        margin=dict(l=12, r=12, t=10, b=48),
        legend_font_size=15,
    )
    fig.update_annotations(font_size=13)
    for trace in fig.data[: len(routes)]:
        trace.visible = False
    images = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 720, "height": 814})
        page.set_content(PAGE)
        page.add_script_tag(content=get_plotlyjs())
        for step in range(len(routes) + 2):
            if step > 1:
                previous = fig.data[step - 2]
                previous.line.color = LIGHT.flow
                previous.marker.color = LIGHT.flow
                previous.opacity = 0.73
            if step == 0:
                title = f"{len(inst.sources)} depots · {len(inst.sinks)} customers"
                label = f"{len(routes)} active routes"
                cost = "Largest shipments first"
            elif step <= len(routes):
                i, j, _ = routes[step - 1]
                current = fig.data[step - 1]
                current.visible = True
                current.line.color = current.marker.color = LIGHT.categorical[3]
                current.opacity = 1
                title = f"{inst.sources[i]} → {inst.sinks[j]}"
                label = f"Route {step} of {len(routes)}"
                cost = f"Cost so far  {costs[step - 1]:,.0f} {inst.cost_unit}·units"
            else:
                title = f"Optimal cost  {sol.total_cost:,.0f} {inst.cost_unit}·units"
                label = "HiGHS · feasibility verified"
                cost = f"{sol.flow.sum() / inst.supply.sum():.1%} capacity used"
            progress = 100 * min(1, step / len(routes))
            page.evaluate(DRAW, [fig.to_json(), label, title, cost, progress])
            images.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
        browser.close()
    return images


def main() -> None:
    """Write a reproducible animation using a single shared colour palette."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--output", type=Path, default=OUT)
    args = ap.parse_args()
    cfg = load_config(CONFIG)
    model = model_from_config(cfg)
    result = model.solve(cfg.solver.model_copy(update={"backend": BackendName.HIGHS}))
    if result.raw.status != SolveStatus.OPTIMAL or not result.ok or result.solution is None:
        raise RuntimeError(f"Expected a validated optimum, got {result.summary()}")
    images = frames(model.data, result.solution)
    sample = Image.new("RGB", (images[0].width * 2, images[0].height))
    sample.paste(images[1])
    sample.paste(images[-1], (images[0].width, 0))
    pal = sample.quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    gif = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in images]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    gif[0].save(
        args.output,
        save_all=True,
        append_images=gif[1:],
        duration=[1600] + [380] * (len(gif) - 2) + [4200],
        loop=0,
        disposal=1,
        optimize=True,
    )
    print(f"Wrote {args.output} · {len(gif)} frames")


if __name__ == "__main__":
    main()
