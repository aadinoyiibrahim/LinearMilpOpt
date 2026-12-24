"""Offline geographic layers and label placement for German city networks."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from linearmilpopt.viz.theme import palette

# Local equirectangular projection with equal axis scales at Germany's centre.
COS_LAT = float(np.cos(np.deg2rad(51.2)))


def project(points: np.ndarray) -> np.ndarray:
    """Convert latitude/longitude rows to local east/north coordinates."""
    return np.column_stack(((points[:, 1] - 10.5) * COS_LAT, points[:, 0] - 51.2))


@cache
def _paths() -> dict[str, str]:
    """Build SVG paths in data coordinates so zooming keeps every layer aligned."""
    asset = Path(__file__).parents[1] / "data/fixtures/germany.geojson"
    paths = {}
    for feature in json.loads(asset.read_text())["features"]:
        geometry = feature["geometry"]
        polygons = geometry["type"] == "MultiPolygon"
        coords = geometry["coordinates"]
        rings = [ring for polygon in coords for ring in polygon] if polygons else coords
        paths[feature["properties"]["layer"]] = " ".join(
            "M"
            + " L".join(f"{x:.4f},{y:.4f}" for x, y in project(np.array(ring)[:, ::-1]))
            + (" Z" if polygons else "")
            for ring in rings
        )
    return paths


def germany(fig: go.Figure, dark: bool) -> None:
    """Draw the national outline and federal state borders on an unframed canvas."""
    p = palette(dark)
    replay = bool(fig.layout.sliders)
    fig.update_layout(
        plot_bgcolor=p.surface,
        paper_bgcolor=p.surface,
        dragmode="pan",
        height=840 if replay else 780,
        margin=dict(t=46, b=90 if replay else 38, l=6, r=6),
        legend=dict(x=0.5, xanchor="center", font_size=11, itemsizing="constant"),
    )
    for layer, fill, stroke, width in (
        ("country", p.page, p.muted, 1.15),
        ("states", "rgba(0,0,0,0)", p.axis, 0.65),
    ):
        fig.add_shape(
            name=layer,
            type="path",
            path=_paths()[layer],
            layer="below",
            fillcolor=fill,
            line=dict(color=stroke, width=width),
        )
    fig.update_xaxes(visible=False, range=[-3.4, 3.4], constrain="domain")
    fig.update_yaxes(visible=False, range=[-4.07, 4.07], scaleanchor="x", constrain="domain")


def city_labels(
    fig: go.Figure, points: np.ndarray, names: tuple[str, ...], priority: list[int], dark: bool
) -> None:
    """Greedily fit labels around high priority cities at a compact reference size."""
    p = palette(dark)
    positions = project(points) * 62
    boxes = [(x - 8, y - 8, x + 8, y + 8) for x, y in positions]
    placed = 0
    for i in priority:
        x, y = positions[i]
        width = 6.2 * len(names[i]) + 6
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cx, cy = x + dx * (width / 2 + 10), y + dy * 18
            left, bottom, right, top = cx - width / 2, cy - 8, cx + width / 2, cy + 8
            if max(abs(left), abs(right)) > 204 or max(abs(bottom), abs(top)) > 244:
                continue
            if any(left < r and right > x0 and bottom < t and top > b for x0, b, r, t in boxes):
                continue
            boxes.append((left, bottom, right, top))
            fig.add_annotation(
                name="city",
                x=x / 62,
                y=y / 62,
                xshift=cx - x,
                yshift=cy - y,
                text=names[i],
                xanchor="center",
                yanchor="middle",
                showarrow=False,
                font=dict(size=11, color=p.ink),
                bgcolor=p.surface,
                opacity=0.93,
                borderpad=1,
            )
            placed += 1
            break
        if placed == 12:
            break


def set_layers(fig: go.Figure, *, labels: bool, states: bool) -> None:
    """Toggle the optional overlays without touching non-map annotations."""
    fig.update_annotations(selector=dict(name="city"), visible=labels)
    fig.update_shapes(selector=dict(name="states"), visible=states)
