"""Dashboard: pure logic (unit tests) and the real page (Streamlit AppTest)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from linearmilpopt.app import logic
from linearmilpopt.core.config import ProblemKind, RunConfig, load_config
from linearmilpopt.problems import registry

from .conftest import CONFIG_DIR, INSTALLED

pytest.importorskip("pandas")


def test_every_problem_has_presets_and_instances() -> None:
    for kind in ProblemKind:
        assert logic.presets(kind, CONFIG_DIR), kind
        choices = logic.instance_choices(kind)
        assert choices["synthetic"] == (
            ["taillard"] if kind == ProblemKind.JOB_SHOP else ["uniform"]
        )


def test_presets_skip_invalid_files(tmp_path: Path) -> None:
    (tmp_path / "broken.toml").write_text("[problem\n")
    (tmp_path / "ok.toml").write_text((CONFIG_DIR / "tsp_synthetic.toml").read_text())
    assert list(logic.presets(ProblemKind.TSP, tmp_path)) == ["ok"]
    assert logic.presets(ProblemKind.CVRP, tmp_path) == {}


def test_widget_specs_from_options_and_params() -> None:
    specs = {s.name: s for s in logic.widget_specs(logic.options_model(ProblemKind.JOB_SHOP))}
    assert specs["formulation"].kind == "select"
    assert specs["formulation"].choices == ("disjunctive", "time_indexed")
    params = {
        s.name: s for s in logic.widget_specs(logic.params_model(ProblemKind.CVRP, "synthetic"))
    }
    assert params["n_customers"].kind == "int" and params["n_customers"].minimum == 1
    capacity = params["capacity"]
    assert capacity.kind == "float" and capacity.minimum is not None and capacity.minimum > 0
    bools = {s.name: s for s in logic.widget_specs(logic.options_model(ProblemKind.TSP))}
    assert bools["root_cuts"].kind == "bool" and bools["root_cuts"].default is True
    assert logic.widget_specs(None) == []


def test_build_config_validates_every_section() -> None:
    cfg = logic.build_config(
        ProblemKind.TSP, "t", source="synthetic", instance_id="uniform", seed=3,
        params={"n": 12}, options={"formulation": "mtz"}, solver={"time_limit": 5},
    )  # fmt: skip
    assert cfg.instance.params == {"n": 12} and cfg.model["formulation"] == "mtz"
    with pytest.raises(ValueError, match="n"):
        logic.build_config(
            ProblemKind.TSP, "t", source="synthetic", instance_id="u", params={"n": 1}
        )
    with pytest.raises(ValueError, match="formulation"):
        logic.build_config(
            ProblemKind.TSP, "t", source="synthetic", instance_id="u", options={"formulation": "x"}
        )


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.toml")), ids=lambda p: p.stem)
def test_toml_export_round_trips(path: Path) -> None:
    cfg = load_config(path)
    assert RunConfig.model_validate(tomllib.loads(logic.to_toml(cfg))) == cfg


def test_available_ids() -> None:
    assert registry.available_ids("synthetic") == ["uniform"]
    assert registry.available_ids("nowhere") == []
    for source in ("tsplib", "jsplib", "orlib-cap", "cvrplib"):
        assert isinstance(registry.available_ids(source), list)


@pytest.mark.skipif(not INSTALLED, reason="no solver backend installed")
def test_solve_compare_and_export() -> None:
    cfg = load_config(CONFIG_DIR / "jobshop_synthetic.toml")
    out = logic.solve(cfg)
    assert out.error is None and out.result is not None and out.result.ok
    rows = logic.compare_backends(cfg)
    assert len(rows) == len(INSTALLED)
    assert all(r["valid"] for r in rows)
    assert out.model is not None
    lp = logic.export_model(out.model, "auto").decode().lower()
    assert "makespan" in lp and ("subject to" in lp or "st" in lp)


def test_build_errors_become_messages() -> None:
    cfg = load_config(CONFIG_DIR / "tsp_synthetic.toml")
    cfg = cfg.model_copy(update={"instance": cfg.instance.model_copy(update={"source": "nowhere"})})
    out = logic.solve(cfg)
    assert out.result is None and out.error is not None and "unsupported" in out.error


def test_licence_warning() -> None:
    small = registry.model_from_config(load_config(CONFIG_DIR / "tsp_synthetic.toml"))
    assert logic.licence_warning(small, "gurobi") is None
    cfg = logic.build_config(
        ProblemKind.TSP, "big", source="synthetic", instance_id="uniform", params={"n": 80}
    )
    big = registry.model_from_config(cfg)
    assert logic.licence_warning(big, "gurobi") is not None
    assert logic.licence_warning(big, "highs") is None


APP = Path(__file__).resolve().parents[1] / "src" / "linearmilpopt" / "app" / "main.py"


@pytest.fixture
def app():  # type: ignore[no-untyped-def]
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP), default_timeout=120)


@pytest.mark.skipif(not INSTALLED, reason="no solver backend installed")
@pytest.mark.parametrize("kind", [kind.value for kind in ProblemKind])
def test_page_solves_every_problem(app, kind: str) -> None:  # type: ignore[no-untyped-def]
    app.run()
    assert not app.exception
    app.selectbox(key="kind").set_value(kind).run()
    assert all(w.label != "Preset" for w in app.selectbox)
    app.selectbox(key=f"source:{kind}").set_value("synthetic").run()
    app.button(key="solve").click().run()
    assert not app.exception, app.exception
    assert any("re-checked" in s.value for s in app.caption)
    assert [m.label for m in app.metric] == {
        "transport": ["Total cost", "Mean distance", "Capacity used", "Active routes"],
        "facility_location": ["Total cost", "Open facilities", "Capacity used", "Customers served"],
        "job_shop": ["Makespan", "Machines", "Operations", "Runtime"],
        "cvrp": ["Total distance", "Vehicles used", "Capacity used", "Optimality gap"],
        "tsp": ["Tour length", "Cities", "Runtime", "Optimality gap"],
    }[kind]


@pytest.mark.skipif(not INSTALLED, reason="no solver backend installed")
def test_page_compare_variants_and_switching(app) -> None:  # type: ignore[no-untyped-def]
    app.run()
    app.selectbox(key="kind").set_value("job_shop").run()
    app.selectbox(key="source:job_shop").set_value("synthetic").run()
    app.button(key="solve").click().run()
    app.button(key="compare").click().run()
    app.button(key="variants").click().run()
    assert not app.exception
    assert len(app.dataframe) >= 4
    app.selectbox(key="kind").set_value("cvrp").run()
    assert not app.exception
    assert any("press **Solve**" in i.value for i in app.info)


@pytest.mark.skipif(not INSTALLED, reason="no solver backend installed")
def test_german_transport_overview(app) -> None:  # type: ignore[no-untyped-def]
    app.run()
    app.selectbox(key="kind").set_value("transport").run()
    app.selectbox(key="source:transport").set_value("geonames-de").run()
    app.button(key="solve").click().run()
    assert not app.exception
    assert "Formulations" not in [tab.label for tab in app.tabs]
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Mean distance"] == "205.3 km"
    assert metrics["Capacity used"] == "90.9%"
    app.selectbox(key="transport_focus").set_value("Munich").run()
    app.toggle(key="dark").set_value(True).run()
    assert not app.exception
    assert app.selectbox(key="transport_focus").value == "Munich"


@pytest.mark.skipif(not INSTALLED, reason="no solver backend installed")
def test_analysis_settings_and_map_layers(app) -> None:  # type: ignore[no-untyped-def]
    app.run()
    app.selectbox(key="kind").set_value("transport").run()
    app.selectbox(key="source:transport").set_value("geonames-de").run()
    app.button(key="solve").click().run()
    app.checkbox(key="map_states").uncheck()
    app.checkbox(key="map_labels").uncheck()
    app.checkbox(key="all_prices").check()
    app.selectbox(key="matrix_mode").set_value("cost")
    app.selectbox(key="image_type").set_value("svg")
    app.toggle(key="dark").set_value(True).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 39
    assert app.dataframe[0].value["Cost"].sum() == pytest.approx(3386420.149593147)
    assert app.selectbox(key="matrix_mode").value == "cost"


def test_instance_switch_applies_matching_configuration(app) -> None:  # type: ignore[no-untyped-def]
    app.run()
    app.selectbox(key="kind").set_value("cvrp").run()
    selector = "instance:cvrp:cvrplib"
    assert app.selectbox(key=selector).options == registry.available_ids("cvrplib")
    app.selectbox(key=selector).set_value("A-n44-k6").run()
    assert app.selectbox(key="cvrp:cvrplib:A-n44-k6:model:formulation").value == "mtz"
    assert any("MIPFocus" in c.value for c in app.sidebar.caption)
    assert any("43 customers" in c.value and "937" in c.value for c in app.sidebar.caption)
    app.selectbox(key=selector).set_value("A-n33-k5").run()
    assert app.selectbox(key="cvrp:cvrplib:A-n33-k5:model:formulation").value == "two_index"
    assert not any("MIPFocus" in c.value for c in app.sidebar.caption)
    assert not app.exception


def test_cap41_alternatives(app) -> None:  # type: ignore[no-untyped-def]
    app.run()
    app.selectbox(key="kind").set_value("facility_location").run()
    key = "facility_location:orlib-cap:cap41:configuration"
    assert app.selectbox(key=key).options == ["Standard", "Textbook"]
    app.selectbox(key=key).set_value("facility_cap41_textbook").run()
    assert any("Presolve" in c.value for c in app.sidebar.caption)
    app.selectbox(key="source:facility_location").set_value("synthetic").run()
    assert all(w.label not in ("Configuration", "Instance") for w in app.sidebar.selectbox)
    assert not app.exception


def test_comparison_limit_is_independent() -> None:
    cfg = load_config(CONFIG_DIR / "cvrp_a_n32_k5.toml")
    solver = cfg.solver.model_copy(
        update={"gurobi": {"TimeLimit": 300, "MIPFocus": 1}, "highs": {"time_limit": 300}}
    )
    cfg = cfg.model_copy(update={"solver": solver})
    short = logic.comparison_config(cfg, 2)
    assert short.solver.time_limit == 2
    assert short.solver.gurobi == {"MIPFocus": 1}
    assert short.solver.highs == {}
    assert cfg.solver.time_limit == 300
    assert cfg.solver.gurobi["TimeLimit"] == 300


@pytest.mark.skipif(not INSTALLED, reason="no solver backend installed")
def test_cvrp_comparisons_return_partial_results(app) -> None:  # type: ignore[no-untyped-def]
    app.run()
    app.selectbox(key="kind").set_value("cvrp").run()
    controls = [w for w in app.number_input if w.label == "Seconds per solve"]
    assert [w.value for w in controls] == [10, 10]
    for control in controls:
        control.set_value(1.0)
    app.run()
    app.button(key="compare").click().run()
    app.button(key="variants").click().run()
    assert not app.exception
    tables = [d.value for d in app.dataframe if "status" in d.value]
    backends, variants = tables
    assert len(backends) == len(INSTALLED)
    assert set(variants["variant"]) == {"two-index + cuts", "mtz load"}
    assert "LP status" in variants
    for table in tables:
        assert set(table["status"]) <= {"optimal", "time_limit"}
    assert app.number_input(key="cvrp:cvrplib:A-n32-k5:time_limit").value == 300


@pytest.mark.skipif(not INSTALLED, reason="no solver backend installed")
def test_formulation_failure_preserves_completed_rows(app, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    from linearmilpopt.core import study
    from linearmilpopt.solvers import LicenseLimitError

    original = study.run_variants

    def restricted(*args, **kwargs):  # type: ignore[no-untyped-def]
        if "mtz load" in kwargs["variants"]:
            raise LicenseLimitError("test licence limit")
        return original(*args, **kwargs)

    monkeypatch.setattr(study, "run_variants", restricted)
    app.run()
    app.selectbox(key="kind").set_value("cvrp").run()
    app.selectbox(key="source:cvrp").set_value("synthetic").run()
    app.number_input(key="cvrp:synthetic:uniform:params:n_customers").set_value(6).run()
    app.button(key="variants").click().run()
    assert not app.exception
    table = next(d.value for d in app.dataframe if "variant" in d.value)
    assert list(table["status"]) == ["optimal", "error"]
    assert any("test licence limit" in e.value for e in app.error)
