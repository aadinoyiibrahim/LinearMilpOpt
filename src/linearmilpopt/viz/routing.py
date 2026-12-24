"""Figures for the TSP and the CVRP."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np
import plotly.graph_objects as go

from linearmilpopt.core.ir import FloatArray
from linearmilpopt.problems.cvrp import CVRPInstance, CVRPSolution
from linearmilpopt.problems.tsp import TSPInstance, TSPSolution
from linearmilpopt.viz import maps
from linearmilpopt.viz.mip import mip_progress
from linearmilpopt.viz.theme import palette, template

NODE, DEPOT = 1, 0


def _coords(xy: FloatArray | None, n: int) -> FloatArray:
    if xy is not None:
        return xy
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([np.cos(angle), np.sin(angle)])


def _trace(geographic: bool) -> Any:
    """Trace class: map projection for lat/lon, plain axes otherwise."""
    return go.Scattergeo if geographic else go.Scatter


def _xy(points: FloatArray, geographic: bool) -> dict[str, FloatArray]:
    if geographic:
        return {"lat": points[:, 0], "lon": points[:, 1]}
    return {"x": points[:, 0], "y": points[:, 1]}


def _network_coords(inst: TSPInstance | CVRPInstance) -> tuple[FloatArray, bool]:
    """Project German cities once for all routes and replay frames."""
    pts = _coords(inst.coords, inst.n)
    if inst.geographic and inst.region == "DE":
        return maps.project(pts), False
    return pts, inst.geographic


def _frame(
    fig: go.Figure, inst: TSPInstance | CVRPInstance, dark: bool, height: int = 620
) -> go.Figure:
    if inst.geographic and inst.region == "DE":
        assert inst.coords is not None
        maps.germany(fig, dark)
        maps.city_labels(fig, inst.coords, inst.names, list(range(inst.n)), dark)
        return fig
    if inst.geographic:
        fig.update_geos(fitbounds="locations", projection_type="mercator", resolution=50)
    else:
        fig.update_xaxes(showgrid=False, showticklabels=False, zeroline=False, constrain="domain")
        fig.update_yaxes(showgrid=False, showticklabels=False, zeroline=False, scaleanchor="x")
    fig.update_layout(height=height)
    return fig


def _segments(points: FloatArray, edges: Sequence[tuple[int, int]]) -> FloatArray:
    """Edges as one polyline with NaN separators (one trace, fast to draw)."""
    out = np.full((3 * len(edges), 2), np.nan)
    for k, (a, b) in enumerate(edges):
        out[3 * k], out[3 * k + 1] = points[a], points[b]
    return out


def tour_map(inst: TSPInstance, sol: TSPSolution, *, dark: bool = False) -> go.Figure:
    """The optimal tour; hover a city for its position in the tour."""
    p = palette(dark)
    pts, geo = _network_coords(inst)
    closed = np.array([*sol.tour, sol.tour[0]])
    trace = _trace(geo)
    position = {v: k for k, v in enumerate(sol.tour)}
    fig = go.Figure(
        [
            trace(
                **_xy(pts[closed], geo),
                mode="lines",
                line={"width": 2, "color": p.categorical[0]},
                hoverinfo="skip",
                name="tour",
                showlegend=False,
            ),
            trace(
                **_xy(pts, geo),
                mode="markers",
                marker={
                    "size": 9,
                    "color": p.customer if inst.region == "DE" else p.categorical[NODE],
                    "line": {"width": 2, "color": p.surface},
                },
                text=[
                    f"<b>{name}</b><br>stop {position[v] + 1} of {inst.n}"
                    for v, name in enumerate(inst.names)
                ],
                hoverinfo="text",
                name="city",
                showlegend=False,
            ),
        ]
    )
    title = f"Optimal tour · length {sol.length:,.0f} {inst.unit}"
    if inst.reference is not None:
        title += f" (published optimum {inst.reference:,.0f})"
    fig.update_layout(template=template(dark), title=title)
    return _frame(fig, inst, dark)


def subtour_history(inst: TSPInstance, sol: TSPSolution, *, dark: bool = False) -> go.Figure:
    """Replay the integer candidates the separator rejected, ending with the tour.

    Each frame shows one candidate of the lazy-constraint loop; its subtours are
    what the next cuts eliminate. Use the slider or press play.
    """
    p = palette(dark)
    pts, geo = _network_coords(inst)
    frames_src = [f for f in sol.history if f.n_subtours > 1][:60]
    final = (tuple(sol.edges()), 1)
    steps = [(f.edges, f.n_subtours) for f in frames_src] + [final]
    trace = _trace(geo)

    def edge_trace(edges: Sequence[tuple[int, int]]) -> go.Scatter | go.Scattergeo:
        return trace(
            **_xy(_segments(pts, edges), geo),
            mode="lines",
            line={"width": 2, "color": p.categorical[0]},
            hoverinfo="skip",
            showlegend=False,
        )

    cities = trace(
        **_xy(pts, geo),
        mode="markers",
        marker={
            "size": 8,
            "color": p.customer if inst.region == "DE" else p.categorical[NODE],
            "line": {"width": 2, "color": p.surface},
        },
        text=list(inst.names),
        hoverinfo="text",
        showlegend=False,
    )

    def label(k: int, n_sub: int) -> str:
        if k == len(steps) - 1:
            return "optimal tour"
        return f"candidate {k + 1}: {n_sub} subtours"

    fig = go.Figure(
        data=[edge_trace(steps[0][0]), cities],
        frames=[
            go.Frame(
                data=[edge_trace(edges)],
                traces=[0],
                name=str(k),
                layout={"title": {"text": label(k, n)}},
            )
            for k, (edges, n) in enumerate(steps)
        ],
    )
    fig.update_layout(
        template=template(dark),
        title=label(0, steps[0][1]),
        updatemenus=[
            {
                "type": "buttons",
                "bgcolor": p.surface,
                "bordercolor": p.axis,
                "font": {"color": p.ink},
                "showactive": False,
                "x": 0,
                "y": -0.06,
                "xanchor": "left",
                "buttons": [
                    {
                        "label": "▶ play",
                        "method": "animate",
                        "args": [
                            None,
                            {"frame": {"duration": 700, "redraw": True}, "fromcurrent": True},
                        ],
                    }
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "bgcolor": p.axis,
                "bordercolor": p.axis,
                "tickcolor": p.muted,
                "font": {"color": p.ink},
                "x": 0.12,
                "len": 0.88,
                "y": -0.04,
                "currentvalue": {"visible": False},
                "steps": [
                    {
                        "label": str(k + 1),
                        "method": "animate",
                        "args": [
                            [str(k)],
                            {"mode": "immediate", "frame": {"duration": 0, "redraw": True}},
                        ],
                    }
                    for k in range(len(steps))
                ],
            }
        ],
    )
    return _frame(fig, inst, dark, height=660)


# Pixel offsets keep the warehouse legible at every zoom level.
_DEPOT_PIN = "M 0,0 C -3,4 -12,12 -12,19 C -12,35 12,35 12,19 C 12,12 3,4 0,0 Z"
_WAREHOUSE = (
    "M -7,15 L -7,21 L 0,24 L 7,21 L 7,15 L 5,15 L 5,20 L -5,20 L -5,15 Z "
    "M -4,17 L 4,17 L 4,18 L -4,18 Z M -4,15 L 4,15 L 4,16 L -4,16 Z"
)


def route_map(inst: CVRPInstance, sol: CVRPSolution, *, dark: bool = False) -> go.Figure:
    """Vehicle routes with colours and identifiers shared by the load chart."""
    p = palette(dark)
    pts, geo = _network_coords(inst)
    trace = _trace(geo)
    fig = go.Figure()
    stop_labels = [""] * inst.n
    for k, (route, load, cost) in enumerate(zip(sol.routes, sol.loads, sol.costs, strict=True)):
        path = np.array([0, *route, 0])
        color = p.categorical[k % len(p.categorical)]
        for stop, v in enumerate(route, 1):
            stop_labels[v] = (
                f"<b>{inst.names[v]}</b><br>R{k + 1} · stop {stop}<br>Demand {inst.demand[v]:g}"
            )
        fig.add_trace(
            trace(
                **_xy(pts[path], geo),
                mode="lines",
                line={"width": 2.5, "color": color},
                opacity=0.9,
                name=f"R{k + 1}",
                text=f"<b>R{k + 1}</b><br>Load {load:g} / {inst.capacity:g}<br>Cost {cost:,.0f}",
                hoverinfo="text",
                showlegend=True,
            )
        )
    fig.add_trace(
        trace(
            **_xy(pts[1:], geo),
            mode="markers",
            name="Customer",
            marker={
                "size": 6 + 8 * np.sqrt(inst.demand[1:] / max(inst.demand[1:].max(), 1e-12)),
                "color": p.customer,
                "opacity": 1,
                "line": {"width": 1.4, "color": p.surface},
            },
            text=stop_labels[1:],
            hoverinfo="text",
        )
    )
    fig.add_trace(
        trace(
            **_xy(pts[:1], geo),
            mode="markers",
            name="Depot",
            legendgroup="depot",
            marker={
                "size": 18 if geo else 10,
                "symbol": "triangle-down",
                "color": p.depot,
                "line": {"width": 2, "color": p.surface},
            },
            text=[
                "<b>Depot</b>"
                if inst.names[0].lower() == "depot"
                else f"<b>{inst.names[0]}</b> (depot)"
            ],
            hoverinfo="text",
        )
    )
    _frame(fig, inst, dark)
    # All dashboard instances use Cartesian axes, including projected German
    # cities. Standalone Scattergeo plots only support native markers.
    if not geo:
        add_icon = partial(
            fig.add_shape,
            type="path",
            name="Depot",
            legendgroup="depot",
            xsizemode="pixel",
            ysizemode="pixel",
            xanchor=float(pts[0, 0]),
            yanchor=float(pts[0, 1]),
        )
        add_icon(path=_DEPOT_PIN, fillcolor=p.depot, line=dict(color=p.surface, width=1))
        add_icon(path=_WAREHOUSE, fillcolor=p.surface, line_width=0)
    unit = "" if inst.unit == "distance" else f" {inst.unit}"
    fig.update_layout(
        template=template(dark),
        title=f"{len(sol.routes)} routes · total distance {sol.total_cost:,.0f}{unit}",
        legend=dict(
            orientation="h", y=-0.03, x=0.5, xanchor="center", font_size=11, itemsizing="constant"
        ),
        margin=dict(l=8, r=8, t=50, b=60),
        meta={"panel": "routes"},
    )
    return fig


def route_loads(inst: CVRPInstance, sol: CVRPSolution, *, dark: bool = False) -> go.Figure:
    """Load of each route against the vehicle capacity."""
    p = palette(dark)
    names = [f"R{k + 1}" for k in range(len(sol.routes))]
    fig = go.Figure(
        go.Bar(
            x=list(sol.loads),
            y=names,
            orientation="h",
            marker=dict(
                color=[p.categorical[k % len(p.categorical)] for k in range(len(names))],
                line_width=0,
                cornerradius=4,
            ),
            text=[f"{load:g}" for load in sol.loads],
            texttemplate="%{text}",
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=p.ink, size=13),
            customdata=np.column_stack([[len(r) for r in sol.routes], sol.costs]),
            hovertemplate="<b>%{text}</b> loaded<br>%{customdata[0]} stops · cost %{customdata[1]:,.0f}"
            "<br>%{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=inst.capacity,
        line={"dash": "dot", "width": 1.5, "color": p.muted},
    )
    fig.update_layout(
        template=template(dark),
        title="Vehicle loads",
        meta={"panel": "loads"},
        margin=dict(t=50, b=54, l=30, r=48),
        xaxis={"title": f"Capacity per vehicle · {inst.capacity:g}", "range": [0, inst.capacity]},
        yaxis={"showgrid": False, "autorange": "reversed"},
        height=max(280, 42 * len(names) + 108),
        bargap=0.36,
    )
    return fig


def tsp_figures(inst: TSPInstance, sol: TSPSolution, *, dark: bool = False) -> list[go.Figure]:
    """Every TSP figure, in reading order."""
    figs = [tour_map(inst, sol, dark=dark)]
    if any(f.n_subtours > 1 for f in sol.history):
        figs.append(subtour_history(inst, sol, dark=dark))
    if sol.progress:
        figs.append(mip_progress(sol.progress, reference=inst.reference, dark=dark))
    return figs


def cvrp_figures(inst: CVRPInstance, sol: CVRPSolution, *, dark: bool = False) -> list[go.Figure]:
    """Every CVRP figure, in reading order."""
    figs = [route_map(inst, sol, dark=dark), route_loads(inst, sol, dark=dark)]
    if sol.progress:
        figs.append(mip_progress(sol.progress, reference=inst.reference, dark=dark))
    return figs
