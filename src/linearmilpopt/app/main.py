"""LinearMilpOpt dashboard.

Run with ``uv run linearmilpopt app`` (or ``streamlit run src/linearmilpopt/app/main.py``).
All logic lives in :mod:`linearmilpopt.app.logic`; this file only draws widgets.

"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from linearmilpopt.app import logic
from linearmilpopt.app.appearance import ASSETS, page_header, sidebar_logo, stylesheet
from linearmilpopt.core.backends import available_backends
from linearmilpopt.core.config import ProblemKind, RunConfig

LOGO_MARK = ASSETS / "logo_mark.png"

st.set_page_config(page_title="LinearMilpOpt", page_icon=str(LOGO_MARK), layout="wide")

COLUMN_NAMES = {
    "lp_bound": "LP bound",
    "root_gap": "root gap (%)",
    "runtime_s": "runtime (s)",
    "constraints": "rows",
    "variables": "columns",
}


def render_specs(
    specs: list[logic.WidgetSpec], defaults: dict[str, Any], prefix: str
) -> dict[str, Any]:
    """Draw one input per spec; ``prefix`` scopes widget state to the selected configuration."""
    values: dict[str, Any] = {}
    for spec in specs:
        label = spec.name.replace("_", " ")
        default = defaults.get(spec.name, spec.default)
        key = f"{prefix}:{spec.name}"
        if spec.kind == "select":
            choices = list(spec.choices)
            index = choices.index(default) if default in choices else 0
            values[spec.name] = st.selectbox(
                label, choices, index=index, key=key, help=spec.help or None
            )
        elif spec.kind == "bool":
            values[spec.name] = st.checkbox(
                label, value=bool(default), key=key, help=spec.help or None
            )
        elif spec.kind == "int":
            lo = None if spec.minimum is None else int(spec.minimum)
            hi = None if spec.maximum is None else int(spec.maximum)
            values[spec.name] = int(
                st.number_input(
                    label, value=int(default), min_value=lo, max_value=hi, step=1, key=key
                )
            )
        elif spec.kind == "float":
            values[spec.name] = float(
                st.number_input(
                    label,
                    value=float(default),
                    min_value=spec.minimum,
                    max_value=spec.maximum,
                    key=key,
                )
            )
        else:
            values[spec.name] = st.text_input(label, value=str(default), key=key)
    return values


def sidebar() -> tuple[ProblemKind, RunConfig | None, bool]:
    """All settings; returns the problem, a validated config (or None) and the chart theme."""
    sb = st.sidebar
    sb.html(sidebar_logo())
    kind: ProblemKind = sb.selectbox(
        "Problem", list(logic.PROBLEMS), format_func=lambda k: logic.PROBLEMS[k], key="kind"
    )
    choices = logic.instance_choices(kind)
    if not choices:
        sb.error("No instance available. Download data with `uv run linearmilpopt data ...`.")
        return kind, None, False

    configs = logic.presets(kind)
    # Keep the existing default datasets, including German transport and berlin52.
    defaults: dict[str, str] = {}
    for cfg in configs.values():
        src, ident = cfg.instance.source, cfg.instance.id
        if src in choices and ident is not None and ident in choices[src]:
            defaults.setdefault(src, ident)

    sources = list(choices)
    source = sb.selectbox(
        "Data source",
        sources,
        index=sources.index(next(iter(defaults), sources[0])),
        format_func=lambda s: logic.SOURCE_LABELS.get(s, s),
        key=f"source:{kind.value}",
    )
    ids = choices[source]
    instance_id = defaults.get(source, ids[0])
    if len(ids) > 1 or source not in ("synthetic", "geonames-de"):
        instance_id = sb.selectbox(
            "Instance", ids, index=ids.index(instance_id), key=f"instance:{kind.value}:{source}"
        )
    prefix = f"{kind.value}:{source}:{instance_id}"
    summary = sb.empty() if kind == ProblemKind.CVRP else None
    specs = logic.widget_specs(logic.params_model(kind, source))
    parameters = sb.expander("Instance settings") if specs or source == "synthetic" else None
    matches = {
        name: cfg
        for name, cfg in configs.items()
        if cfg.instance.source == source and cfg.instance.id == instance_id
    }
    with sb.expander("Model settings"):
        base = next(iter(matches.values()), None)
        if len(matches) > 1:

            def config_label(name: str) -> str:
                problem_name = matches[name].problem.name
                if problem_name == instance_id:
                    return "Standard"
                return problem_name.removeprefix(instance_id + "-").replace("_", " ").capitalize()

            selected = st.selectbox(
                "Configuration",
                list(matches),
                format_func=config_label,
                key=f"{prefix}:configuration",
            )
            base = matches[selected]
            prefix = f"{prefix}:{selected}"
        options = render_specs(
            logic.widget_specs(logic.options_model(kind)),
            dict(base.model) if base else {},
            f"{prefix}:model",
        )
    seed = base.instance.seed if base else 0
    params = {}
    if parameters is not None:
        with parameters:
            if source == "synthetic":
                seed = int(
                    st.number_input(
                        "Random seed", value=seed, min_value=0, step=1, key=f"{prefix}:seed"
                    )
                )
            params = render_specs(
                specs, dict(base.instance.params) if base else {}, f"{prefix}:params"
            )

    with sb.expander("Solver settings"):
        backends = ["auto", *(b.value for b in available_backends())]
        default_backend = base.solver.backend.value if base else "auto"
        backend = st.selectbox(
            "Backend", backends, index=backends.index(default_backend) if default_backend in backends else 0,
            key=f"{prefix}:backend",
        )  # fmt: skip
        time_limit = st.number_input(
            "Time limit (s)", value=float(base.solver.time_limit if base else 60.0), min_value=1.0,
            max_value=3600.0, key=f"{prefix}:time_limit",
        )  # fmt: skip
        default_gap = base.solver.mip_gap if base else 1e-4
        gap_choices = sorted({0.0, 1e-4, 1e-3, 1e-2, 5e-2, default_gap})
        mip_gap = st.select_slider(
            "Relative MIP gap", gap_choices, value=default_gap,
            format_func=lambda g: f"{100 * g:g}%", key=f"{prefix}:gap",
        )  # fmt: skip
        native = (
            {"gurobi": dict(base.solver.gurobi), "highs": dict(base.solver.highs)} if base else {}
        )
        if any(native.values()):
            st.caption(f"Native solver parameters: {json.dumps(native)}")

    dark = sb.toggle("Dark mode", value=False, key="dark")
    try:
        cfg = logic.build_config(
            kind,
            base.problem.name if base else instance_id,
            source=source,
            instance_id=instance_id,
            seed=seed,
            params=params,
            options=options,
            solver={
                **(base.solver.model_dump(exclude={"export"}) if base else {}),
                "backend": backend,
                "time_limit": time_limit,
                "mip_gap": mip_gap,
            },
        )
    except ValueError as exc:
        sb.error(f"Invalid settings: {exc}")
        return kind, None, dark
    if summary is not None:
        built = preview(cfg.model_copy(update={"solver": type(cfg.solver)()}).model_dump_json())
        if built.model is not None:
            data = built.model.data
            details = f"{data.n - 1} customers · {data.vehicles} vehicles  \nCapacity **{data.capacity:g}**"
            if data.reference is not None:
                details += f" · Known optimum **{data.reference:,.0f}**"
            summary.caption(details)
    return kind, cfg, dark


@st.cache_resource(show_spinner="Loading instance ...", max_entries=16)
def preview(cfg_json: str) -> logic.Outcome:
    """Build (but do not solve) the model; cached per instance and options."""
    return logic.build_model(RunConfig.model_validate_json(cfg_json))


def chart(fig: Any, dark: bool) -> None:
    """Render a figure with our own template (not Streamlit's theme).

    Backgrounds are pinned explicitly: otherwise Streamlit paints the chart with
    its secondary background colour.
    """
    from linearmilpopt.viz.export import chart_config
    from linearmilpopt.viz.theme import palette

    surface = palette(dark).surface
    fig.update_layout(paper_bgcolor=surface, plot_bgcolor=fig.layout.plot_bgcolor or surface)
    st.plotly_chart(
        fig,
        width="stretch",
        theme=None,
        config=chart_config(fig, st.session_state.get("image_type", "png")),
    )


def stored_result(name: str, key: str) -> Any:
    """A stored result for the current problem kind (``None`` if absent or for another kind).

    Results stay in the session while settings change, so that the page can
    say they are stale - but results from other datasets are hidden.
    """
    stored = st.session_state.get(f"result:{name}")
    if stored is None:
        return None
    stored_key, value = stored
    previous, current = json.loads(stored_key), json.loads(key)
    if previous["problem"] != current["problem"] or any(
        previous["instance"][field] != current["instance"][field] for field in ("source", "id")
    ):
        return None
    if stored_key != key:
        st.warning("Settings changed since this result was computed.", icon=":material/history:")
    return value


def _fmt(value: Any) -> str:
    """Readable numbers: thousands separators, no scientific notation for objectives."""
    if value is None:
        return "—"
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-6 * max(1.0, abs(value)):
            return f"{round(value):,}"
        return f"{value:,.3f}"
    return str(value)


def show_solution(kind: ProblemKind, cfg: RunConfig, key: str, dark: bool) -> None:
    """Solve button, KPIs, validation status, figures and downloads."""
    if st.sidebar.button(
        "Solve", width="stretch", type="primary", key="solve", icon=":material/play_arrow:"
    ):
        with st.spinner("Solving ..."):
            st.session_state["result:solve"] = (key, logic.solve(cfg))
    outcome = stored_result("solve", key)
    if outcome is None:
        st.info("Adjust the settings in the sidebar, then press **Solve**.")
        return
    if outcome.error:
        st.error(outcome.error)
        return
    result = outcome.result
    s = result.summary()
    transport = kind == ProblemKind.TRANSPORT and result.solution is not None
    if transport:
        inst, sol = outcome.model.data, result.solution
        shipped = sol.flow.sum()
        capacity = inst.supply.sum()
        average = sol.total_cost / shipped if shipped else None
        cols = st.columns(4)
        cols[0].metric("Objective", _fmt(s["objective"]), help=f"{inst.cost_unit} · units")
        cols[1].metric(
            "Mean distance",
            f"{average:,.1f} {inst.cost_unit}" if average is not None else "—",
            help="Weighted by shipment volume",
        )
        cols[2].metric("Capacity used", f"{shipped / capacity:.1%}" if capacity else "—")
        cols[3].metric("Active routes", f"{len(sol.routes())} / {sol.flow.size}")

    else:
        cols = st.columns(6)
        cols[0].metric("Status", s["status"])
        cols[1].metric("Objective", _fmt(s["objective"]))
        cols[2].metric("Gap", "—" if s["gap"] is None else f"{100 * s['gap']:.3g}%")
        cols[3].metric("Runtime", f"{s['runtime_s']:.3g} s")
        cols[4].metric("Nodes", f"{s['nodes']:,}")
        cols[5].metric("Backend", result.raw.backend, help=f"version {result.raw.backend_version}")
    if s.get("reference") is not None:
        dev = s["reference_gap"]
        deviation = f" · deviation {dev:.2e}" if dev is not None else ""
        st.caption(f"Published optimum **{s['reference']:,g}**{deviation}")
    if result.violations:
        st.error("Independent validation failed:\n\n- " + "\n- ".join(result.violations[:10]))
    elif result.solution is not None:
        st.success(
            (
                f"{s['status']} · {result.raw.backend} · {s['runtime_s']:.3g} s · Solution re-checked"
                if transport
                else "Solution re-checked against the raw data. All constraints hold."
            ),
            icon=":material/verified:",
        )
    if result.solution is None:
        return

    from linearmilpopt.viz import figures_for

    figures = figures_for(outcome.model.kind.value, outcome.model.data, result.solution, dark=dark)
    if getattr(outcome.model.data, "region", None) == "DE":
        from linearmilpopt.viz.maps import set_layers

        with st.sidebar.expander("Map layers"):
            labels = st.checkbox("City labels", True, key="map_labels")
            states = st.checkbox("State boundaries", True, key="map_states")
        for fig in figures:
            set_layers(fig, labels=labels, states=states)
    if transport:
        from linearmilpopt.problems.transport import TOL
        from linearmilpopt.viz.transport import (
            MATRIX_MODES,
            flow_matrix,
            overview_map,
            shadow_prices,
        )

        left, right = st.columns([1.55, 1])
        with right:
            focus = st.selectbox(
                "Highlight depot",
                [None, *inst.sources],
                key="transport_focus",
                format_func=lambda name: name or "All depots",
            )
            chart(figures[1], dark)
            full = int((sol.utilisation(inst.supply) >= 1 - TOL).sum())
            split = int(((sol.flow > TOL).sum(axis=0) > 1).sum())
            st.markdown(
                f"**{full} of {len(inst.sources)}** depots at capacity  \n"
                f"**{split} of {len(inst.sinks)}** customers supplied by multiple depots"
            )
        with left:
            chart(overview_map(figures[0], inst, sol, focus, dark=dark), dark)
        with st.expander("Analysis · allocations, routes and marginal costs"):
            matrix, routes, sensitivity = st.tabs(["Allocations", "Routes", "Marginal costs"])
            with matrix:
                mode = st.selectbox(
                    "Matrix values",
                    list(MATRIX_MODES),
                    format_func=MATRIX_MODES.__getitem__,
                    key="matrix_mode",
                )
                st.caption(
                    "Customers are grouped by their primary depot. Blank cells are unused routes."
                )
                chart(flow_matrix(inst, sol, mode=mode, dark=dark), dark)
            with routes:
                rows = [
                    {
                        "Depot": inst.sources[i],
                        "Customer": inst.sinks[j],
                        "Units": flow,
                        f"Distance ({inst.cost_unit})": float(inst.cost[i, j]),
                        "Cost": float(flow * inst.cost[i, j]),
                    }
                    for i, j, flow in sol.routes()
                ]
                table = pd.DataFrame(rows)
                st.dataframe(table, hide_index=True, width="stretch")
                st.download_button(
                    "Routes (CSV)",
                    table.to_csv(index=False).encode("utf-8-sig"),
                    "routes.csv",
                    "text/csv",
                )
            with sensitivity:
                if sol.demand_duals is None:
                    st.info("Demand shadow prices are unavailable for this solve.")
                else:
                    st.caption(
                        "Local change in objective per extra unit of demand, while the current LP basis remains valid."
                    )
                    show_all = len(inst.sinks) <= 10 or st.checkbox(
                        "Show all customers", key="all_prices"
                    )
                    chart(shadow_prices(inst, sol, dark=dark, limit=None if show_all else 10), dark)
    elif kind == ProblemKind.CVRP:
        from copy import deepcopy

        inst, sol = outcome.model.data, result.solution
        network, loads = st.columns([1.45, 1])
        with network:
            route_map = deepcopy(figures[0])
            route_map.update_layout(height=625 if inst.region == "DE" else 485)
            chart(route_map, dark)
        with loads:
            chart(figures[1], dark)
            used = len(sol.routes)
            st.caption(
                f"{used} of {inst.vehicles} vehicles used · "
                f"{sum(sol.loads) / (used * inst.capacity):.1%} of dispatched capacity"
            )
        for fig in figures[2:]:
            chart(fig, dark)
    else:
        for fig in figures:
            chart(fig, dark)

    from linearmilpopt.viz.report import model_subtitle, run_kpis, write_report

    kpis = run_kpis(s)
    if transport:
        kpis.pop("Gap", None)
        kpis["Active routes"] = len(sol.routes())
        kpis["Capacity used"] = f"{shipped / capacity:.1%}" if capacity else "—"
    with tempfile.TemporaryDirectory() as tmp:
        path = write_report(
            Path(tmp) / "report.html", f"{cfg.problem.name} · {kind.value}", figures,
            kpis=kpis, subtitle=model_subtitle(s), dark=dark,
        )  # fmt: skip
        html = path.read_bytes()
    c1, c2 = st.columns(2)
    c1.download_button(
        "HTML report", html, f"{cfg.problem.name}.html", "text/html", icon=":material/download:"
    )
    c2.download_button(
        "Summary (JSON)", json.dumps(s, indent=2), f"{cfg.problem.name}.json", "application/json",
        icon=":material/data_object:",
    )  # fmt: skip


def comparison_settings(cfg: RunConfig, tab: str, solves: int) -> RunConfig:
    """Give interactive CVRP comparisons a separate, visible time budget."""
    if cfg.problem.kind != ProblemKind.CVRP:
        return cfg
    limit = st.number_input(
        "Seconds per solve",
        min_value=1.0,
        max_value=3600.0,
        value=min(10.0, cfg.solver.time_limit),
        step=1.0,
        key=f"{tab}:limit:{cfg.instance.source}:{cfg.instance.id}:{cfg.solver.time_limit}",
        help="Applies to this tab only. Increase it to allow longer searches.",
    )
    st.caption(
        f"{solves} sequential solves · up to about {limit * solves:g} seconds of solver time. "
        "The Solution tab keeps its own time limit."
    )
    return logic.comparison_config(cfg, limit)


def comparison_table(target: Any, rows: list[dict[str, Any]]) -> None:
    """Show completed rows, including missing objectives on time limits."""
    table = pd.DataFrame(rows)
    for col, digits in (("root_gap", 3), ("gap", 3), ("lp_bound", 3), ("runtime_s", 3)):
        if col in table:
            values = pd.to_numeric(table[col], errors="coerce")
            if col in ("root_gap", "gap"):
                values = values * 100
            table[col] = values.round(digits)
    target.dataframe(
        table.rename(columns={**COLUMN_NAMES, "gap": "gap (%)"}), hide_index=True, width="stretch"
    )


def comparison_notes(rows: list[dict[str, Any]]) -> None:
    """Distinguish a time-limited incumbent from an optimal solution."""
    for row in rows:
        label = row.get("variant") or row["backend"]
        if row["status"] == "error":
            st.error(f"{label} · {row['message']}")
        elif row["status"] == "time_limit":
            detail = (
                "Feasible solution found, optimality unproven."
                if row.get("valid")
                else "No validated solution returned."
            )
            st.warning(f"{label} reached the time limit. {detail}")


def show_compare(cfg: RunConfig) -> None:
    """Compare installed solvers, publishing one row at a time."""
    backends = list(available_backends())
    st.write("Compare the current model across installed solvers.")
    cfg = comparison_settings(cfg, "compare", len(backends))
    key = cfg.model_dump_json()
    if cfg.problem.kind == ProblemKind.CVRP and cfg.model.get("formulation") == "two_index":
        st.caption(
            "HiGHS may solve the model many times to enforce vehicle capacity. Gurobi adds cuts during one search."
        )
    run = st.button("Run all backends", key="compare", icon=":material/compare_arrows:")
    table = st.empty()
    if run:
        rows = []
        for i, name in enumerate(backends, 1):
            with st.spinner(f"{i} of {len(backends)} · Solving with {name.value}", show_time=True):
                try:
                    row = logic.backend_row(cfg, name.value)
                except Exception as exc:
                    row = {"backend": name.value, "status": "error", "message": str(exc)}
                rows.append(row)
            if i < len(backends):
                comparison_table(table, rows)
        st.session_state["result:compare"] = (key, rows)
    stored = stored_result("compare", key)
    if not stored:
        return
    comparison_table(table, stored)
    comparison_notes(stored)
    objectives = [r["objective"] for r in stored if r.get("valid") and r["status"] == "optimal"]
    if len(objectives) == len(stored) and len(objectives) > 1:
        spread = (max(objectives) - min(objectives)) / max(1.0, abs(objectives[0]))
        if spread < 1e-6:
            st.success("All backends agree on the objective.")
        else:
            st.warning(f"Objectives differ by {spread:.2e} (relative).")


def show_variants(cfg: RunConfig, dark: bool) -> None:
    """Compare formulations without losing successful rows if another run fails."""
    from linearmilpopt.core.study import run_variants
    from linearmilpopt.problems import registry

    variants = registry.MODEL_CLASSES[cfg.problem.kind].variants()
    if not variants:
        st.info("This problem has a single formulation.")
        return
    st.write("Each formulation runs an LP relaxation followed by an integer solve.")
    cfg = comparison_settings(cfg, "variants", 2 * len(variants))
    key = cfg.model_dump_json()
    run = st.button("Compare formulations", key="variants", icon=":material/science:")
    table = st.empty()
    if run:
        built = logic.build_model(cfg)
        if built.model is None:
            st.error(built.error)
            return
        rows = []
        results = []
        phase = st.empty()
        for i, (name, overrides) in enumerate(variants.items(), 1):
            with st.spinner(f"{i} of {len(variants)} · {name}", show_time=True):
                try:
                    result = run_variants(
                        built.model, cfg.solver, variants={name: overrides}, on_phase=phase.caption
                    )[0]
                    results.append(result)
                    row = result.row()
                    row["LP status"] = result.relaxation.status.value
                    row["gap"] = result.result.raw.gap
                except Exception as exc:
                    row = {"variant": name, "status": "error", "message": str(exc)}
                rows.append(row)
            if i < len(variants):
                comparison_table(table, rows)
        phase.empty()
        st.session_state["result:variants"] = (key, (rows, results))
    stored = stored_result("variants", key)
    if stored is None:
        return
    rows, results = stored
    comparison_table(table, rows)
    comparison_notes(rows)
    if not results:
        return
    from linearmilpopt.viz import mip

    if any(r.root_gap is not None for r in results):
        st.caption(
            "Root gap uses the best solution found for each formulation. A time-limited solution can overstate the gap."
        )
        chart(mip.variant_root_gaps(results, dark=dark), dark)
    for fig in mip.variant_effort(results, dark=dark):
        chart(fig, dark)
    progress = mip.variant_progress(results, dark=dark)
    if progress.data:
        chart(progress, dark)


def show_model(cfg: RunConfig, built: logic.Outcome) -> None:
    """Model structure and exports (LP file, reproducible TOML config)."""
    assert built.model is not None
    lm = built.model.build()
    stats = lm.stats()
    st.caption(
        f"{stats['integer_variables']:,} integer variables · {stats['nonzeros']:,} non-zeros"
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Variable blocks")
        st.dataframe(
            pd.DataFrame([{"block": b.name, "shape": "×".join(map(str, b.shape)), "size": b.size} for b in lm.var_blocks.values()]),
            hide_index=True, width="stretch",
        )  # fmt: skip
    with right:
        st.subheader("Constraint blocks")
        st.dataframe(
            pd.DataFrame([{"block": b.name, "rows": b.size, "sense": b.sense.value} for b in lm.constr_blocks.values()]),
            hide_index=True, width="stretch",
        )  # fmt: skip
    st.caption(
        "Lazy constraints and cuts are added during the solve and are not part of these blocks."
    )

    st.subheader("Reproduce from the command line")
    toml = logic.to_toml(cfg)
    st.code(toml, language="toml")
    c1, c2 = st.columns(2)
    c1.download_button(
        "Config (TOML)",
        toml,
        f"{cfg.problem.name}.toml",
        "application/toml",
        icon=":material/settings:",
    )
    try:
        lp = logic.export_model(built.model, cfg.solver.backend.value)
        c2.download_button(
            "Model (.lp)", lp, f"{cfg.problem.name}.lp", "text/plain", icon=":material/description:"
        )
    except Exception as exc:
        c2.caption(f"LP export unavailable: {exc}")
    st.caption(f"Then run: `uv run linearmilpopt solve {cfg.problem.name}.toml --html report.html`")


def main() -> None:
    """Draw the page."""
    kind, cfg, dark = sidebar()
    st.html(stylesheet(dark))
    with st.sidebar.expander("Figure downloads"):
        st.selectbox(
            "Camera format",
            ["png", "svg"],
            format_func=lambda x: "PNG · 3×" if x == "png" else "SVG",
            key="image_type",
        )
        st.caption(
            "Use the camera on a chart to save it. Open the HTML report to print or save a PDF."
        )
    if cfg is None:
        st.subheader(logic.PROBLEMS[kind])
        return
    key = cfg.model_dump_json()
    built = preview(cfg.model_copy(update={"solver": type(cfg.solver)()}).model_dump_json())
    if built.model is None:
        st.error(built.error)
        return
    stats = built.model.build().stats()
    source = logic.SOURCE_LABELS.get(cfg.instance.source or "", cfg.instance.source)
    if cfg.instance.source == "geonames-de":
        dataset = f"Germany · {cfg.instance.params['n_cities']} cities · GeoNames"
    elif cfg.instance.source == "synthetic":
        dataset = f"Synthetic data · Seed {cfg.instance.seed}"
    else:
        dataset = f"{source} · {cfg.instance.id}"
    st.html(page_header(logic.PROBLEMS[kind], dataset, stats["variables"], stats["constraints"]))
    if warning := logic.licence_warning(built.model, cfg.solver.backend.value):
        st.warning(warning, icon=":material/warning:")

    if kind == ProblemKind.TRANSPORT:
        solution, compare, model = st.tabs(["Overview", "Compare backends", "Model & export"])
        formulations = None
    else:
        solution, compare, formulations, model = st.tabs(
            ["Solution", "Compare backends", "Formulations", "Model & export"]
        )
    with solution:
        show_solution(kind, cfg, key, dark)
    with compare:
        show_compare(cfg)
    if formulations is not None:
        with formulations:
            show_variants(cfg, dark)
    with model:
        show_model(cfg, built)


main()
