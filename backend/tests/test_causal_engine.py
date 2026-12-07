"""Rigorous verification tests for causal discovery, SCM do()-calculus, and API."""

from __future__ import annotations

from fastapi.testclient import TestClient
import numpy as np

from app.baseline_ml import BaselineMLComparator
from app.causal_discovery import CausalDiscoveryEngine
from app.main import app
from app.optimizer import InterventionOptimizer
from app.scm_engine import SCMEngine
from app.simulator import CLOUD_VARIABLE_SPECS, CloudAIOpsSimulator


def test_causal_discovery_rejects_spurious_symptom_edges_to_failure() -> None:
    """Discovery must uncover real failure parents and reject retry/cpu symptom traps."""
    sim = CloudAIOpsSimulator(seed=42)
    sim.trigger_scenario("bad_deploy", steps=50)
    df = sim.get_dataframe()

    engine = CausalDiscoveryEngine(alpha_sig=0.015, n_bootstrap=10, seed=7)
    dag, edges, drift, _, _, _ = engine.discover(df, CLOUD_VARIABLE_SPECS, target_node="failure_probability")

    assert len(edges) >= 5
    failure_parents = set(dag.predecessors("failure_probability"))
    # True direct drivers of failure_probability are db_pool_saturation & api_p99_latency_ms
    assert "db_pool_saturation" in failure_parents or "api_p99_latency_ms" in failure_parents
    # Symptom traps must NOT be oriented as direct causes of failure_probability
    assert "retry_storm_rate" not in failure_parents
    assert "cpu_utilization" not in failure_parents
    assert isinstance(drift, bool)


def test_do_calculus_distinguishes_root_cause_from_symptom_trap() -> None:
    """Intervening on DB pool / deploy cures failure; intervening on retry rate does not."""
    sim = CloudAIOpsSimulator(seed=42)
    sim.trigger_scenario("bad_deploy", steps=45)
    df = sim.get_dataframe()

    discovery = CausalDiscoveryEngine(alpha_sig=0.015, n_bootstrap=10, seed=7)
    dag, _, _, _, _, _ = discovery.discover(df, CLOUD_VARIABLE_SPECS, target_node="failure_probability")

    scm = SCMEngine(n_bootstrap=20, seed=101)
    scm.fit(df, dag, CLOUD_VARIABLE_SPECS)

    factual = {
        s.id: float(df.iloc[-1][s.id])
        for s in CLOUD_VARIABLE_SPECS
        if s.id in df.columns
    }
    assert factual["failure_probability"] > 0.45

    # Intervention on true actionable lever: +50% DB pool capacity
    sim_db = scm.simulate_intervention(
        factual_state=factual,
        raw_interventions={"db_pool_capacity": 50.0},
        mode="delta_pct",
        target_node="failure_probability",
    )
    # Check against ground-truth simulator oracle!
    oracle_db = CloudAIOpsSimulator.oracle_intervene(
        factual, {"db_pool_capacity": factual["db_pool_capacity"] * 1.5}
    )

    assert sim_db.target_reduction_pct_points > 15.0
    assert abs(sim_db.counterfactual_target - oracle_db["failure_probability"]) < 0.22

    # Intervention on spurious symptom trap: -50% retry_storm_rate
    sim_retry = scm.simulate_intervention(
        factual_state=factual,
        raw_interventions={"retry_storm_rate": -50.0},
        mode="delta_pct",
        target_node="failure_probability",
    )
    assert abs(sim_retry.target_reduction_pct_points) < 3.0


def test_optimizer_finds_minimal_root_cause_and_remediates_simulator() -> None:
    """Optimizer must recommend a genuine root-cause lever that actually cures the cluster."""
    sim = CloudAIOpsSimulator(seed=42)
    sim.trigger_scenario("bad_deploy", steps=45)
    df = sim.get_dataframe()

    discovery = CausalDiscoveryEngine(alpha_sig=0.015, n_bootstrap=10, seed=7)
    dag, _, _, _, warnings, _ = discovery.discover(df, CLOUD_VARIABLE_SPECS, target_node="failure_probability")

    scm = SCMEngine(n_bootstrap=20, seed=101)
    scm.fit(df, dag, CLOUD_VARIABLE_SPECS)

    factual = {
        s.id: float(df.iloc[-1][s.id])
        for s in CLOUD_VARIABLE_SPECS
        if s.id in df.columns
    }
    comp = BaselineMLComparator.compare(df, CLOUD_VARIABLE_SPECS, scm, "failure_probability")
    assert comp.rf_r2_score > 0.70
    assert any(item.is_spurious_trap for item in comp.items)

    rec = InterventionOptimizer.recommend(
        factual_state=factual,
        specs=CLOUD_VARIABLE_SPECS,
        scm=scm,
        target_node="failure_probability",
        safe_threshold=0.15,
        confounder_warnings=warnings,
    )
    assert rec.best_intervention is not None
    assert rec.best_intervention.lever not in ("retry_storm_rate", "cpu_utilization")
    assert rec.best_intervention.failure_reduction_pts > 20.0

    # Apply recommended fix to the actual ground-truth simulator and verify recovery!
    sim.apply_remediation(rec.best_intervention.lever, rec.best_intervention.recommended_value, steps=20)
    post_fail = float(sim.get_dataframe().iloc[-1]["failure_probability"])
    assert post_fail < factual["failure_probability"] - 0.25


def test_fastapi_end_to_end_and_csv_upload() -> None:
    """Verify REST endpoints, incident simulation, what-if, and custom CSV upload."""
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_scen = client.post("/api/scenario", json={"action": "bad_deploy", "steps": 40})
    assert r_scen.status_code == 200
    payload = r_scen.json()
    assert payload["telemetry"]["current_failure_prob"] > 0.45
    assert payload["recommendation"]["best_intervention"] is not None

    r_tick = client.post("/api/scenario", json={"action": "step_tick", "steps": 3})
    assert r_tick.status_code == 200
    assert r_tick.json()["telemetry"]["total_steps"] == payload["telemetry"]["total_steps"] + 3

    r_sim = client.post(
        "/api/simulate",
        json={"interventions": {"db_pool_capacity": 45.0}, "mode": "delta_pct"},
    )
    assert r_sim.status_code == 200
    assert r_sim.json()["target_reduction_pct_points"] > 10.0

    # Test heterogeneous CSV upload
    rng = np.random.default_rng(12)
    rows = ["step,load,event_flag,pressure,risk"]
    for i in range(60):
        load = 50 + 20 * np.sin(i / 5.0) + rng.normal(0, 3)
        ev = 1 if 35 <= i < 50 else 0
        pressure = 0.6 * load + 25 * ev + rng.normal(0, 2)
        risk = 1.0 / (1.0 + np.exp(-(0.09 * (pressure - 55))))
        rows.append(f"{i},{load:.2f},{ev},{pressure:.2f},{risk:.4f}")
    csv_text = "\n".join(rows)

    r_up = client.post(
        "/api/upload-csv",
        json={"filename": "plant.csv", "csv_text": csv_text},
    )
    assert r_up.status_code == 200
    assert r_up.json()["graph"]["nodes"][-1]["id"] == "risk"

    # Reset back to cloud AIOps twin
    r_reset = client.post("/api/reset-cloud")
    assert r_reset.status_code == 200


def test_closed_loop_verification_scorecard() -> None:
    """Applying recommended fix records predicted vs actual post-remediation accuracy."""
    client = TestClient(app)
    client.post("/api/reset-cloud")
    r_bad = client.post("/api/scenario", json={"action": "bad_deploy", "steps": 45})
    assert r_bad.status_code == 200

    r_fix = client.post("/api/scenario", json={"action": "apply_recommended_fix", "steps": 30})
    assert r_fix.status_code == 200
    body = r_fix.json()

    scorecard = body["verification"]
    assert scorecard["total_verifications"] >= 1
    latest = scorecard["latest"]
    assert latest is not None
    assert latest["actual_post_failure_prob"] < latest["pre_failure_prob"] - 0.25
    assert latest["abs_error_pts"] < 15.0

    r_get = client.get("/api/verification-scorecard")
    assert r_get.status_code == 200
    assert r_get.json()["total_verifications"] == scorecard["total_verifications"]


def test_joint_multi_lever_optimizer_and_pareto_options() -> None:
    """Optimizer evaluates 2-lever combinations, Pareto options, and applies joint fixes."""
    client = TestClient(app)
    client.post("/api/reset-cloud")
    r_surge = client.post("/api/scenario", json={"action": "traffic_surge", "steps": 40})
    assert r_surge.status_code == 200
    rec = r_surge.json()["recommendation"]
    pareto = rec["pareto_options"]
    assert len(pareto) >= 2
    assert any(opt["is_joint"] and len(opt["actions"]) == 2 for opt in pareto)

    joint_opt = next(opt for opt in pareto if opt["is_joint"])
    actions_map = {a["lever"]: a["recommended_value"] for a in joint_opt["actions"]}
    r_apply = client.post(
        "/api/apply-intervention",
        json={
            "actions": actions_map,
            "label": joint_opt["label"],
            "predicted_failure_prob": joint_opt["predicted_failure_prob"],
            "ci_low": joint_opt["ci_low"],
            "ci_high": joint_opt["ci_high"],
        },
    )
    assert r_apply.status_code == 200
    ver = r_apply.json()["verification"]
    assert ver["total_verifications"] >= 1


def test_industry_preset_switcher_manufacturing_and_ecommerce() -> None:
    """Switching between Manufacturing & E-Commerce presets discovers causal fixes cleanly."""
    client = TestClient(app)

    # 1. Smart Manufacturing preset
    r_mfg = client.post("/api/switch-preset", json={"preset": "smart_manufacturing"})
    assert r_mfg.status_code == 200
    assert r_mfg.json()["telemetry"]["preset_id"] == "smart_manufacturing"

    r_fault = client.post("/api/scenario", json={"action": "bad_deploy", "steps": 40})
    assert r_fault.status_code == 200
    mfg_rec = r_fault.json()["recommendation"]
    assert r_fault.json()["telemetry"]["current_failure_prob"] > 0.45
    assert mfg_rec["best_intervention"] is not None
    assert mfg_rec["best_intervention"]["lever"] not in ("vibration_alarm_score", "housing_fan_power")

    r_cure = client.post("/api/scenario", json={"action": "apply_recommended_fix", "steps": 30})
    assert r_cure.status_code == 200
    assert r_cure.json()["telemetry"]["current_failure_prob"] < 0.30

    # 2. E-Commerce preset
    r_eco = client.post("/api/switch-preset", json={"preset": "ecommerce_ops"})
    assert r_eco.status_code == 200
    assert r_eco.json()["telemetry"]["preset_id"] == "ecommerce_ops"

    r_sale = client.post("/api/scenario", json={"action": "traffic_surge", "steps": 35})
    assert r_sale.status_code == 200
    eco_rec = r_sale.json()["recommendation"]
    assert eco_rec["best_intervention"] is not None
    assert eco_rec["best_intervention"]["lever"] not in ("support_ticket_volume", "cart_abandonment_pct")

    # Restore default Cloud AIOps preset
    client.post("/api/reset-cloud")


def test_rca_report_export_markdown_and_json() -> None:
    """Exporting incident RCA yields populated Markdown and JSON reports."""
    client = TestClient(app)
    client.post("/api/reset-cloud")
    client.post("/api/scenario", json={"action": "bad_deploy", "steps": 40})

    r_md = client.get("/api/export-rca?format=markdown")
    assert r_md.status_code == 200
    assert "text/markdown" in r_md.headers["content-type"]
    md = r_md.text
    assert "# CausalTwin Incident Root-Cause Analysis (RCA)" in md
    assert "## 2. Correlation (Naive ML) vs. Intervention Causality" in md
    assert "### Recommended Action" in md

    r_json = client.get("/api/export-rca?format=json")
    assert r_json.status_code == 200
    data = r_json.json()
    assert data["scenario_name"] == "Cloud Microservices AIOps"
    assert len(data["discovered_edges"]) >= 5
    assert data["recommendation"]["best_intervention"] is not None


def test_time_lag_early_warning_signals() -> None:
    """Early-warning analyzer surfaces upstream causal ancestors and excludes symptom traps."""
    client = TestClient(app)
    client.post("/api/reset-cloud")
    client.post("/api/scenario", json={"action": "bad_deploy", "steps": 45})

    r_graph = client.get("/api/causal-graph")
    assert r_graph.status_code == 200
    ew = r_graph.json()["early_warnings"]
    assert len(ew) >= 1
    ew_vars = {item["variable"] for item in ew}
    assert "retry_storm_rate" not in ew_vars
    assert "cpu_utilization" not in ew_vars
    assert all(item["path_hops"] >= 1 for item in ew)


def test_walk_forward_validation_and_placebo_refutation() -> None:
    """Chronological 75/25 holdout and DoWhy-style placebo refutation run cleanly."""
    client = TestClient(app)
    client.post("/api/reset-cloud")
    client.post("/api/scenario", json={"action": "bad_deploy", "steps": 45})

    r_comp = client.get("/api/baseline-comparison")
    assert r_comp.status_code == 200
    body = r_comp.json()

    val = body["validation"]
    assert val is not None
    assert val["train_rows"] > val["test_rows"] >= 8
    assert val["scm_holdout_rmse"] < 0.30
    assert val["scm_brier_score"] < 0.12

    ref = body["placebo_refutation"]
    assert ref is not None
    assert ref["passed"] is True
    assert ref["placebo_edge_rejected"] is True
    assert ref["placebo_noise_ate_pts"] < 2.5
    assert ref["permuted_lever_ate_pts"] < 3.5


def test_quantitative_benchmark_thresholds() -> None:
    """Vectorized SCM and causal discovery meet speed, Edge F1, and oracle MAE bounds."""
    from benchmark import run_benchmark

    metrics = run_benchmark(seed=42, n_queries=24)
    assert metrics["scm_fit_ms"] < 250.0
    assert metrics["spurious_trap_rejected"] is True
    assert metrics["edge_f1"] >= 0.55
    assert metrics["cf_mae"] <= 0.14
