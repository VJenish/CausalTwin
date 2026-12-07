"""Quantitative causal benchmark: DAG Edge F1, SHD, and Oracle Counterfactual MAE."""

from __future__ import annotations

import time
from typing import Dict, Set, Tuple
import numpy as np

from app.causal_discovery import CausalDiscoveryEngine
from app.scm_engine import SCMEngine
from app.simulator import CLOUD_VARIABLE_SPECS, GROUND_TRUTH_EDGES, CloudAIOpsSimulator


def run_benchmark(seed: int = 42, n_queries: int = 30) -> Dict[str, float | bool | int]:
    """Benchmark CausalDiscoveryEngine + vectorized SCMEngine against simulator ground truth."""
    sim = CloudAIOpsSimulator(seed=seed)
    sim.trigger_scenario("bad_deploy", steps=45)
    df = sim.get_dataframe()

    t0 = time.perf_counter()
    discovery = CausalDiscoveryEngine(alpha_sig=0.015, n_bootstrap=16, seed=7)
    dag, _, _, _, _, discovery_ms = discovery.discover(
        df, CLOUD_VARIABLE_SPECS, target_node="failure_probability"
    )
    t_scm0 = time.perf_counter()
    scm = SCMEngine(n_bootstrap=25, seed=101)
    scm.fit(df, dag, CLOUD_VARIABLE_SPECS)
    scm_fit_ms = (time.perf_counter() - t_scm0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    # 1. Directed Graph Recovery vs Ground Truth
    true_edges: Set[Tuple[str, str]] = set(GROUND_TRUTH_EDGES)
    pred_edges: Set[Tuple[str, str]] = set(dag.edges())
    tp = len(true_edges & pred_edges)
    fp = len(pred_edges - true_edges)
    fn = len(true_edges - pred_edges)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    edge_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Structural Hamming Distance (count reversed edges once instead of twice)
    reversed_pairs = sum(1 for (u, v) in (pred_edges - true_edges) if (v, u) in (true_edges - pred_edges))
    shd = fp + fn - reversed_pairs

    spurious_to_failure = (
        dag.has_edge("retry_storm_rate", "failure_probability")
        or dag.has_edge("cpu_utilization", "failure_probability")
    )

    # 2. Counterfactual MAE/RMSE against Ground-Truth Oracle across random interventions
    factual = {s.id: float(df.iloc[-1][s.id]) for s in CLOUD_VARIABLE_SPECS if s.id in df.columns}
    rng = np.random.default_rng(123)
    abs_errs = []
    sq_errs = []

    levers = [
        ("db_pool_capacity", (70.0, 195.0)),
        ("cache_ttl_sec", (40.0, 400.0)),
        ("rate_limit_cap", (420.0, 1400.0)),
        ("deploy_bad_release", (0.0, 1.0)),
    ]

    for i in range(n_queries):
        lever, (lo, hi) = levers[i % len(levers)]
        val = 0.0 if lever == "deploy_bad_release" else float(rng.uniform(lo, hi))
        sim_res = scm.simulate_intervention(
            factual_state=factual,
            raw_interventions={lever: val},
            mode="absolute",
            target_node="failure_probability",
            n_bootstrap=20,
        )
        oracle_res = CloudAIOpsSimulator.oracle_intervene(factual, {lever: val})
        err = abs(sim_res.counterfactual_target - oracle_res["failure_probability"])
        abs_errs.append(err)
        sq_errs.append(err ** 2)

    cf_mae = float(np.mean(abs_errs))
    cf_rmse = float(np.sqrt(np.mean(sq_errs)))

    return {
        "discovery_ms": round(discovery_ms, 2),
        "scm_fit_ms": round(scm_fit_ms, 2),
        "total_rebuild_ms": round(total_ms, 2),
        "true_edges": len(true_edges),
        "pred_edges": len(pred_edges),
        "edge_precision": round(precision, 3),
        "edge_recall": round(recall, 3),
        "edge_f1": round(edge_f1, 3),
        "shd": int(shd),
        "spurious_trap_rejected": not spurious_to_failure,
        "cf_mae": round(cf_mae, 4),
        "cf_rmse": round(cf_rmse, 4),
        "n_queries": n_queries,
    }


if __name__ == "__main__":
    metrics = run_benchmark()
    print("\n=== CausalTwin Quantitative Benchmark ===")
    for k, v in metrics.items():
        print(f"  {k:24s}: {v}")
