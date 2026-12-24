"""One visual system for every figure: palette, typography and Plotly templates.

Colours follow a CVD-validated categorical order (slots are assigned in fixed
order, never cycled), a single-hue sequential ramp for magnitudes, and recessive
chrome (hairline grids, muted axes) so the data carries the ink. Both a light
and a dark template are provided; dark steps are chosen for the dark surface,
not inverted.
"""

from __future__ import annotations

from dataclasses import dataclass

import plotly.graph_objects as go
import plotly.io as pio


@dataclass(frozen=True)
class Palette:
    """Colour roles for one mode."""

    surface: str
    page: str
    ink: str
    ink_secondary: str
    muted: str
    grid: str
    axis: str
    categorical: tuple[str, ...]
    sequential: tuple[str, ...]
    depot: str
    customer: str
    flow: str
    land: str
    border: str


LIGHT = Palette(
    surface="#ffffff",
    page="#f8fafc",
    ink="#0f172a",
    ink_secondary="#475569",
    muted="#64748b",
    grid="#e2e8f0",
    axis="#cbd5e1",
    categorical=("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"),
    sequential=("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"),
    depot="#163b65",
    customer="#008779",
    flow="#3978c5",
    land="#e9eef4",
    border="rgba(11,11,11,0.10)",
)
DARK = Palette(
    surface="#101c2c",
    page="#0b1321",
    ink="#ffffff",
    ink_secondary="#cbd5e1",
    muted="#94a3b8",
    grid="#293950",
    axis="#42556b",
    categorical=("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9"),
    sequential=("#104281", "#184f95", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef", "#cde2fb"),
    depot="#ffbd62",
    customer="#46d4bd",
    flow="#79b5ff",
    land="#283445",
    border="rgba(255,255,255,0.10)",
)
FONT = "Inter, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"


def palette(dark: bool = False) -> Palette:
    """The palette for the requested mode."""
    return DARK if dark else LIGHT


def _template(p: Palette) -> go.layout.Template:
    axis = {
        "gridcolor": p.grid,
        "gridwidth": 1,
        "linecolor": p.axis,
        "zeroline": False,
        "ticks": "",
        "tickfont": {"color": p.muted, "size": 12},
        "title": {"font": {"color": p.ink_secondary, "size": 13}},
        "automargin": True,
        "ticklabelstandoff": 6,
    }
    return go.layout.Template(
        layout={
            "font": {"family": FONT, "color": p.ink, "size": 13},
            "paper_bgcolor": p.surface,
            "plot_bgcolor": p.surface,
            "colorway": list(p.categorical),
            "title": {"font": {"size": 16, "color": p.ink}, "x": 0, "xanchor": "left"},
            "xaxis": axis,
            "yaxis": axis,
            "legend": {"font": {"color": p.ink_secondary}, "bgcolor": "rgba(0,0,0,0)"},
            "hoverlabel": {
                "bgcolor": p.surface,
                "bordercolor": p.axis,
                "font": {"family": FONT, "color": p.ink, "size": 13},
            },
            "margin": {"l": 16, "r": 16, "t": 56, "b": 16},
            "colorscale": {"sequential": [[i / 6, c] for i, c in enumerate(p.sequential)]},
            "geo": {
                "bgcolor": p.surface,
                "landcolor": p.land,
                "showland": True,
                "showcountries": True,
                "countrycolor": p.axis,
                "showcoastlines": True,
                "coastlinecolor": p.axis,
                "showlakes": False,
                "showframe": False,
            },
        }
    )


TEMPLATE_LIGHT = "linearmilpopt"
TEMPLATE_DARK = "linearmilpopt_dark"
pio.templates[TEMPLATE_LIGHT] = _template(LIGHT)
pio.templates[TEMPLATE_DARK] = _template(DARK)


def template(dark: bool = False) -> str:
    """Registered template name for the mode."""
    return TEMPLATE_DARK if dark else TEMPLATE_LIGHT


def sequential_scale(dark: bool = False) -> list[list[float | str]]:
    """Plotly colourscale built from the sequential ramp (low -> high)."""
    ramp = palette(dark).sequential
    return [[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)]
