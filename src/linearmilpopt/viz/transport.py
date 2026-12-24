"""Figures for the transportation problem."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from linearmilpopt.problems.transport import TOL, TransportInstance, TransportSolution
from linearmilpopt.viz import maps
from linearmilpopt.viz.theme import palette, sequential_scale, template

DEPOT, CUSTOMER = 0, 1


def _xy(points: np.ndarray, geographic: bool) -> dict[str, np.ndarray]:
    """Map coordinates to Plotly trace fields."""
    return (
        {"lat": points[:, 0], "lon": points[:, 1]}
        if geographic
        else {"x": points[:, 0], "y": points[:, 1]}
    )


def flow_map(inst: TransportInstance, sol: TransportSolution, *, dark: bool = False) -> go.Figure:
    """Plot shipments with line widths scaled by the square root of flow."""
    p = palette(dark)
    german = inst.geographic and inst.region == "DE"
    trace = go.Scattergeo if inst.geographic and not german else go.Scatter

    def coords(points: np.ndarray) -> dict[str, np.ndarray]:
        """Prepare shipment coordinates for the selected map projection."""
        return _xy(maps.project(points), False) if german else _xy(points, inst.geographic)

    fig = go.Figure()

    routes = sol.routes()
    peak = max((f for _, _, f in routes), default=1.0)
    for i, j, f in routes:
        ends = np.vstack([inst.source_xy[i], inst.sink_xy[j]])
        arrow = None
        if german and np.linalg.norm(np.diff(maps.project(ends), axis=0)) > 1:
            ends = np.vstack([ends[0], ends.mean(axis=0), ends[1]])
            arrow = dict(
                symbol="arrow", angleref="previous", size=[0, 10, 0], color=p.flow, line_width=0
            )
        fig.add_trace(
            trace(
                **coords(ends),
                mode="lines+markers" if arrow else "lines",
                marker=arrow,
                line={"width": 0.8 + 4.2 * np.sqrt(f / peak), "color": p.flow},
                opacity=0.73,
                hoverinfo="text",
                text=f"<b>{f:,.1f}</b> units<br>{inst.sources[i]} → {inst.sinks[j]}"
                f"<br>{inst.cost[i, j]:,.1f} {inst.cost_unit} per unit",
                showlegend=False,
            )
        )

    used = sol.flow.sum(axis=1)
    customer_hover = []
    for j, name in enumerate(inst.sinks):
        suppliers = np.flatnonzero(sol.flow[:, j] > TOL)
        allocation = "".join(
            f"<br>{inst.sources[i]} · {sol.flow[i, j]:,.1f} units" for i in suppliers
        )
        customer_hover.append(f"<b>{name}</b><br>Demand {inst.demand[j]:,.1f}{allocation}")
    if german:
        priority = [
            *np.argsort(-inst.supply).tolist(),
            *(len(inst.sources) + np.argsort(-inst.demand)).tolist(),
        ]
        maps.city_labels(
            fig,
            np.vstack([inst.source_xy, inst.sink_xy]),
            inst.sources + inst.sinks,
            priority,
            dark,
        )
    for slot, label, xy, mass, hover in (
        (
            DEPOT,
            "Depot (size = capacity)",
            inst.source_xy,
            inst.supply,
            [
                f"<b>{n}</b><br>ships {u:,.1f} of {s:,.1f}"
                for n, u, s in zip(inst.sources, used, inst.supply, strict=True)
            ],
        ),
        (
            CUSTOMER,
            "Customer (size = demand)",
            inst.sink_xy,
            inst.demand,
            customer_hover,
        ),
    ):
        size = (9 if slot == DEPOT else 5) + 8 * np.sqrt(mass / max(mass.max(), 1e-12))
        fig.add_trace(
            trace(
                **coords(xy),
                mode="markers",
                name=label,
                marker={
                    "size": size,
                    "color": p.depot if slot == DEPOT else p.customer,
                    "opacity": 1,
                    "line": {"width": 1.3, "color": p.surface},
                    "symbol": "square" if slot == DEPOT else "circle",
                },
                hoverinfo="text",
                text=hover,
            )
        )

    fig.update_layout(
        template=template(dark),
        title=f"Shipments · total cost {sol.total_cost:,.1f} {inst.cost_unit}·units",
        legend={"orientation": "h", "y": -0.02, "x": 0},
        height=620,
    )
    if german:
        maps.germany(fig, dark)
        fig.update_layout(legend=dict(itemclick=False, itemdoubleclick=False))
        fig.data[-2].name = "Depot · capacity"
        fig.data[-1].name = "City · demand"
        fig.add_scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color=p.flow, width=3),
            name="Width · √flow",
            hoverinfo="skip",
        )
    elif inst.geographic:
        fig.update_geos(fitbounds="locations", projection_type="mercator", resolution=50)
    else:
        fig.update_xaxes(showgrid=False, showticklabels=False, constrain="domain")
        fig.update_yaxes(showgrid=False, showticklabels=False, scaleanchor="x")
    return fig


def shadow_prices(
    inst: TransportInstance, sol: TransportSolution, *, dark: bool = False, limit: int | None = None
) -> go.Figure:
    """Demand duals: marginal cost of serving one more unit at each customer."""
    if sol.demand_duals is None:
        raise ValueError("solution has no duals (MIP or non-optimal LP)")
    p = palette(dark)
    order = np.argsort(sol.demand_duals)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        order = order[-limit:]
    names = [inst.sinks[k] for k in order]
    values = sol.demand_duals[order]
    fig = go.Figure(
        go.Bar(
            x=values,
            texttemplate="%{x:,.2f}",
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=p.ink),
            y=names,
            orientation="h",
            marker={"color": p.categorical[DEPOT], "line": {"width": 0}, "cornerradius": 4},
            hovertemplate="<b>%{x:,.2f}</b> "
            + inst.cost_unit
            + " per extra unit<br>%{y}<extra></extra>",
        )
    )
    fig.update_layout(
        template=template(dark),
        title="Demand shadow prices",
        margin=dict(r=76),
        xaxis_title=f"Marginal cost of one more unit ({inst.cost_unit})",
        yaxis={"showgrid": False},
        height=max(320, 24 * len(names) + 120),
        bargap=0.25,
    )
    return fig


def depot_utilisation(
    inst: TransportInstance, sol: TransportSolution, *, dark: bool = False
) -> go.Figure:
    """Show depot utilisation and the value of extra capacity."""
    p = palette(dark)
    util = sol.utilisation(inst.supply)
    order = np.argsort(util)
    shipped = sol.flow.sum(axis=1)
    details = np.column_stack([shipped, inst.supply, inst.supply - shipped])
    hover = (
        "<b>%{y} · %{x:.1f}%</b><br>Shipped %{customdata[0]:,.1f} of %{customdata[1]:,.1f}"
        "<br>Remaining %{customdata[2]:,.1f}"
    )
    if sol.supply_duals is not None:
        details = np.column_stack([details, -sol.supply_duals])
        hover += "<br>Marginal saving %{customdata[3]:,.2f} " + inst.cost_unit + "/unit"
    fig = go.Figure(
        go.Bar(
            x=util[order] * 100,
            y=[inst.sources[k] for k in order],
            orientation="h",
            marker=dict(color=p.flow, line_width=0, cornerradius=4),
            texttemplate="%{x:.1f}%",
            textposition="outside",
            textfont=dict(color=p.ink),
            cliponaxis=False,
            customdata=details[order],
            hovertemplate=hover + "<extra></extra>",
        )
    )
    fig.add_vline(x=100, line_dash="dot", line_color=p.muted, line_width=1)
    fig.update_layout(
        template=template(dark),
        title="Depot utilisation",
        xaxis={"ticksuffix": "%", "range": [0, 100]},
        margin=dict(r=62),
        yaxis={"showgrid": False},
        height=max(280, 26 * len(order) + 120),
        bargap=0.3,
    )
    return fig


MATRIX_MODES = {
    "flow": "Shipment quantity",
    "demand": "Share of customer demand",
    "capacity": "Share of depot capacity",
    "cost": "Transport cost",
}


def flow_matrix(
    inst: TransportInstance, sol: TransportSolution, *, dark: bool = False, mode: str = "flow"
) -> go.Figure:
    """Group customers by primary depot and rank by volume within each group."""
    if mode not in MATRIX_MODES:
        raise ValueError(f"Unknown matrix mode {mode}")
    order = np.lexsort((-sol.flow.max(axis=0), sol.flow.argmax(axis=0)))
    z = sol.flow.copy()
    unit = "units"
    percentage = mode in ("demand", "capacity")
    if percentage:
        base = inst.demand[None, :] if mode == "demand" else inst.supply[:, None]
        z = np.divide(
            100 * sol.flow, base, out=np.full_like(sol.flow, np.nan, dtype=float), where=base > 0
        )
        unit = "%"
    elif mode == "cost":
        z = sol.flow * inst.cost
        unit = inst.cost_unit + "·units"
    z = np.where(sol.flow > TOL, z, np.nan)
    fig = go.Figure(
        go.Heatmap(
            z=z[:, order],
            x=[inst.sinks[i] for i in order],
            y=list(inst.sources),
            colorscale=sequential_scale(dark),
            hoverongaps=False,
            zmin=0 if percentage else None,
            zmax=100 if percentage else None,
            colorbar=dict(title=dict(text=unit), thickness=12, outlinewidth=0),
            hovertemplate="<b>%{y} → %{x}</b><br>%{z:,.2f} " + unit + "<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    fig.update_layout(
        template=template(dark),
        title=MATRIX_MODES[mode],
        xaxis=dict(showgrid=False, tickangle=-45, type="category"),
        yaxis=dict(showgrid=False, autorange="reversed", type="category"),
        height=max(340, 24 * len(inst.sources) + 200),
    )
    return fig


def all_figures(
    inst: TransportInstance, sol: TransportSolution, *, dark: bool = False
) -> list[go.Figure]:
    """Every transport figure, in reading order."""
    figs = [flow_map(inst, sol, dark=dark), depot_utilisation(inst, sol, dark=dark)]
    if sol.demand_duals is not None:
        figs.append(shadow_prices(inst, sol, dark=dark))
    figs.append(flow_matrix(inst, sol, dark=dark))
    return figs


def overview_map(
    fig: go.Figure,
    inst: TransportInstance,
    sol: TransportSolution,
    focus: str | None,
    *,
    dark: bool = False,
) -> go.Figure:
    """Highlight a depot's shipments on a compact copy, preserving the full report."""
    view = go.Figure(fig)
    view.update_layout(
        height=660 if inst.region == "DE" else 490, title_text="Shipment network", margin_t=40
    )
    if focus is not None:
        routes = sol.routes()
        for trace, (i, _, _) in zip(view.data[: len(routes)], routes, strict=True):
            if inst.sources[i] == focus:
                trace.opacity = 1
                trace.line.color = palette(dark).categorical[3]
                if trace.mode == "lines+markers":
                    trace.marker.color = trace.line.color
            else:
                trace.opacity = 0.12
    return view
