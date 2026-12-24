"""Check rendered transport maps and the responsive dashboard in Chrome."""

from __future__ import annotations

import argparse
import io
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image, ImageChops, ImageStat
from playwright.sync_api import Page, sync_playwright

from linearmilpopt.core.config import BackendName, load_config
from linearmilpopt.problems.registry import model_from_config
from linearmilpopt.viz.theme import palette
from linearmilpopt.viz.transport import flow_map

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/visuals"
BASE = ROOT / "tests/visual"
GIF = ROOT / "docs/assets/transport_flows.gif"


@contextmanager
def dashboard() -> Iterator[str]:
    """Start a temporary loopback-only server and always clean it up."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "src/linearmilpopt/app/main.py",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--server.headless=true",
            "--server.fileWatcherType=none",
        ],
        cwd=ROOT,
    ) as server:
        try:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("Streamlit stopped during startup")
                try:
                    with urlopen(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except URLError:
                    time.sleep(0.15)
            else:
                raise TimeoutError("Streamlit did not become ready")
            yield url
        finally:
            server.terminate()


def compare_map(page: Page, dark: bool, update: bool) -> None:
    """Compare blurred-down samples so small font rasterisation changes are harmless."""
    mode = "dark" if dark else "light"
    cfg = load_config(ROOT / "configs/transport_de_cities.toml")
    model = model_from_config(cfg)
    result = model.solve(cfg.solver.model_copy(update={"backend": BackendName.HIGHS}))
    assert result.ok
    assert result.solution is not None
    fig = flow_map(model.data, result.solution, dark=dark)
    fig.update_layout(width=680, height=780)
    path = OUT / f"{mode}.html"
    fig.write_html(path, config={"staticPlot": True})
    page.goto(path.as_uri())
    page.locator(".scatterlayer .point:visible").first.wait_for()
    png = page.locator(".js-plotly-plot").screenshot(path=OUT / f"{mode}.png")
    sample = Image.open(io.BytesIO(png)).convert("RGB").resize((136, 156), Image.Resampling.BOX)
    baseline = BASE / f"transport-{mode}.png"
    if update:
        baseline.parent.mkdir(parents=True, exist_ok=True)
        sample.save(baseline)
    with Image.open(baseline) as expected:
        delta = ImageChops.difference(expected, sample)
        score = max(ImageStat.Stat(delta).mean)
        print(f"{mode} map mean pixel difference {score:.3f}")
        if score > 2.0:
            delta.save(OUT / f"{mode}-diff.png")
            raise AssertionError(f"{mode} map changed, inspect {OUT}")
    if not dark:
        with Image.open(GIF) as gif:
            assert gif.n_frames == len(result.solution.routes()) + 2
            assert gif.size == (720, 814)
            gif.seek(gif.n_frames - 1)
            assert gif.info["duration"] >= 3000


def check_dashboard(page: Page, url: str) -> None:
    """Verify phone, tablet and desktop page geometry in both themes."""
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    page.get_by_test_id("stBaseButton-primary").click()
    page.get_by_text("Highlight depot", exact=True).wait_for()
    for dark in (False, True):
        mode = "dark" if dark else "light"
        if dark:
            page.get_by_text("Dark mode", exact=True).click()
        page.wait_for_function(
            """surface => {
            const plots = Array.from(document.querySelectorAll('.js-plotly-plot'));
            return plots.length>=2 && plots.every(p=>p.layout?.paper_bgcolor===surface &&
                p.layout?.plot_bgcolor===surface);
        }""",
            arg=palette(dark).surface,
        )
        for width in (1440, 768, 390):
            page.set_viewport_size({"width": width, "height": 1140})
            page.wait_for_timeout(800)
            page.get_by_test_id("stMain").evaluate("el=>el.scrollTop=0")
            logo = page.locator(".lmo-logo img" if width == 1440 else ".lmo-brand img")
            assert logo.evaluate("""img => {
                const rect = img.getBoundingClientRect();
                const toolbar = document.querySelector('[data-testid="stHeader"]');
                return img.naturalWidth > 0 && rect.width > 0 && rect.left >= 0 &&
                    rect.right <= innerWidth && rect.top >= toolbar.getBoundingClientRect().bottom;
            }"""), (mode, width, "logo obscured")
            page.screenshot(path=OUT / f"dashboard-{mode}-{width}.png")
            main = page.get_by_test_id("stMain")
            assert main.evaluate("el=>el.scrollWidth<=el.clientWidth+1"), (mode, width, "overflow")
            assert main.evaluate("el=>getComputedStyle(el).backgroundColor") == (
                "rgb(16, 28, 44)" if dark else "rgb(255, 255, 255)"
            )
            charts = main.locator(".js-plotly-plot:visible")
            assert charts.count() >= 2
            metrics = main.get_by_test_id("stMetric")
            assert metrics.count() == 4
            assert main.locator(".lmo-status .verified").is_visible()
            assert metrics.evaluate_all("""items => items.every(item => {
                const value = item.querySelector('[data-testid="stMetricValue"] > div');
                return value && value.scrollWidth <= value.clientWidth + 1;
            })"""), (mode, width, "clipped metric")
            if width == 1440:
                main.get_by_text("Solver details", exact=True).click()
                page.get_by_text("Best bound", exact=False).first.wait_for()
                page.keyboard.press("Escape")
            if width == 390:
                assert metrics.evaluate_all("""items => {
                    const ys = items.map(el=>Math.round(el.getBoundingClientRect().top));
                    return new Set(ys).size === 2;
                }"""), "Phone metrics should occupy two rows"
                charts.first.screenshot(path=OUT / f"phone-map-{mode}.png")
            for chart in charts.all()[:2]:
                box = chart.bounding_box()
                assert box
                assert box["x"] >= 0
                assert box["x"] + box["width"] <= width + 1, (width, box)
            assert not page.get_by_test_id("stException").count()
        page.set_viewport_size({"width": 1440, "height": 1140})
        page.wait_for_timeout(600)
    assert not errors, errors


def main() -> None:
    """Run screenshot checks or explicitly refresh the two reference images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update", action="store_true", help="Replace both map baselines")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 1140}, device_scale_factor=1)
        for dark in (False, True):
            compare_map(page, dark, args.update)
        with dashboard() as url:
            check_dashboard(page, url)
        browser.close()


if __name__ == "__main__":
    main()
