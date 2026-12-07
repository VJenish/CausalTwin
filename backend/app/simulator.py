"""Realistic Cloud Microservices AIOps simulator with heterogeneous signals.

This module acts as the live physical/cloud environment generating continuous
telemetry and discrete operational events. The causal discovery and SCM engines
never inspect the equations here; they learn strictly from observed streams.
`oracle_intervene` is exposed solely for automated evaluation tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .schemas import VariableSpec


CLOUD_VARIABLE_SPECS: List[VariableSpec] = [
    VariableSpec(
        id="traffic_rps",
        label="Ingress Traffic",
        unit="req/s",
        role="exogenous",
        actionable=False,
        min_bound=200.0,
        max_bound=1800.0,
        cost_per_pct_change=99.0,
        preferred_direction="either",
    ),
    VariableSpec(
        id="deploy_bad_release",
        label="Deploy v2.4 (N+1 Bug)",
        unit="flag",
        role="event",
        actionable=True,
        min_bound=0.0,
        max_bound=1.0,
        cost_per_pct_change=0.35,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="db_pool_capacity",
        label="DB Pool Capacity",
        unit="conns",
        role="lever",
        actionable=True,
        min_bound=40.0,
        max_bound=220.0,
        cost_per_pct_change=0.80,
        preferred_direction="increase",
    ),
    VariableSpec(
        id="cache_ttl_sec",
        label="Redis Cache TTL",
        unit="sec",
        role="lever",
        actionable=True,
        min_bound=20.0,
        max_bound=480.0,
        cost_per_pct_change=0.55,
        preferred_direction="increase",
    ),
    VariableSpec(
        id="rate_limit_cap",
        label="API Rate Limit Cap",
        unit="req/s",
        role="lever",
        actionable=True,
        min_bound=300.0,
        max_bound=1800.0,
        cost_per_pct_change=1.65,  # higher business cost (sheds user traffic)
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="cache_hit_rate",
        label="Cache Hit Rate",
        unit="%",
        role="mediator",
        actionable=False,
        min_bound=5.0,
        max_bound=99.0,
        cost_per_pct_change=99.0,
        preferred_direction="increase",
    ),
    VariableSpec(
        id="db_pool_saturation",
        label="DB Pool Saturation",
        unit="%",
        role="mediator",
        actionable=False,
        min_bound=2.0,
        max_bound=100.0,
        cost_per_pct_change=99.0,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="api_p99_latency_ms",
        label="API P99 Latency",
        unit="ms",
        role="mediator",
        actionable=False,
        min_bound=15.0,
        max_bound=3500.0,
        cost_per_pct_change=99.0,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="cpu_utilization",
        label="Frontend CPU Util",
        unit="%",
        role="symptom_trap",
        actionable=True,
        min_bound=10.0,
        max_bound=100.0,
        cost_per_pct_change=1.10,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="retry_storm_rate",
        label="Client Retry Rate",
        unit="%",
        role="symptom_trap",
        actionable=True,
        min_bound=0.0,
        max_bound=100.0,
        cost_per_pct_change=0.70,
        preferred_direction="decrease",
    ),
    VariableSpec(
        id="failure_probability",
        label="5xx Failure Risk",
        unit="prob",
        role="target",
        actionable=False,
        min_bound=0.0,
        max_bound=1.0,
        cost_per_pct_change=99.0,
        preferred_direction="decrease",
    ),
]


# Ground-truth causal edges (used ONLY by automated validation tests).
GROUND_TRUTH_EDGES: List[Tuple[str, str]] = [
    ("cache_ttl_sec", "cache_hit_rate"),
    ("deploy_bad_release", "cache_hit_rate"),
    ("traffic_rps", "db_pool_saturation"),
    ("rate_limit_cap", "db_pool_saturation"),
    ("cache_hit_rate", "db_pool_saturation"),
    ("db_pool_capacity", "db_pool_saturation"),
    ("deploy_bad_release", "db_pool_saturation"),
    ("db_pool_saturation", "api_p99_latency_ms"),
    ("traffic_rps", "cpu_utilization"),
    ("api_p99_latency_ms", "cpu_utilization"),
    ("api_p99_latency_ms", "retry_storm_rate"),
    ("traffic_rps", "retry_storm_rate"),
    ("db_pool_saturation", "failure_probability"),
    ("api_p99_latency_ms", "failure_probability"),
]


@dataclass
class ClusterControls:
    """Mutable cluster operational knobs and active fault regime."""

    regime: str = "healthy"
    deploy_bad_release: float = 0.0
    db_pool_capacity: float = 95.0
    cache_ttl_sec: float = 220.0
    rate_limit_cap: float = 1250.0
    traffic_base_rps: float = 680.0
    cache_flush_impulse: float = 0.0


class CloudAIOpsSimulator:
    """Simulates a cloud microservice topology with confounders & regime shifts."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.controls = ClusterControls()
        self.step_idx = 0
        self.records: List[Dict[str, float | int | str]] = []
        self.events: List[Dict[str, float | int | str]] = []
        self.bootstrap_initial_history()

    def bootstrap_initial_history(self) -> None:
        """Generate rich baseline telemetry with natural operational variance."""
        self.records.clear()
        self.events.clear()
        self.step_idx = 0
        self.controls = ClusterControls()

        # Phase 1: Healthy & canary operations with natural operational variance (170 steps)
        # Includes canary tuning & autoscaler sweeps under both normal and elevated load
        for i in range(170):
            if i == 70:
                self._record_event(i, "canary_tuning", "Auto-tuned DB pool & cache TTL")
            if 85 <= i < 115:
                if i == 85:
                    self._record_event(i, "canary_test", "Canary deploy v2.4 load & pool scaling test")
                self.controls.deploy_bad_release = 1.0
                self.controls.traffic_base_rps = 780.0
            elif i == 115:
                self.controls.deploy_bad_release = 0.0
                self.controls.traffic_base_rps = 680.0
                self._record_event(i, "rollback", "Canary rolled back to stable v2.3")
            self.step(explore_knobs=True)

        # Reset knobs to crisp healthy steady state for live monitoring
        self.controls.deploy_bad_release = 0.0
        self.controls.db_pool_capacity = 95.0
        self.controls.cache_ttl_sec = 220.0
        self.controls.rate_limit_cap = 1250.0
        self.controls.traffic_base_rps = 680.0
        self.controls.regime = "healthy"
        for _ in range(25):
            self.step(explore_knobs=False)

    def _record_event(self, step: int, event_type: str, description: str) -> None:
        self.events.append(
            {
                "step": step,
                "timestamp": f"T+{step:04d}m",
                "event_type": event_type,
                "description": description,
            }
        )

    @staticmethod
    def _sigmoid(x: float) -> float:
        return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))

    @staticmethod
    def evaluate_equations(
        traffic_rps: float,
        deploy_bad_release: float,
        db_pool_capacity: float,
        cache_ttl_sec: float,
        rate_limit_cap: float,
        cache_flush_impulse: float = 0.0,
        noise: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Pure structural equations of the microservice cluster."""
        n = noise or {}

        # Effective admitted traffic bounded by rate limiter
        admitted_rps = min(traffic_rps, rate_limit_cap)

        # Cache hit rate increases smoothly with log(TTL), drops sharply on bad deploy
        ttl_effect = 48.0 + 38.0 * (1.0 - np.exp(-cache_ttl_sec / 115.0))
        deploy_cache_penalty = 34.0 * deploy_bad_release
        flush_penalty = 28.0 * cache_flush_impulse
        cache_hit_rate = float(
            np.clip(
                ttl_effect - deploy_cache_penalty - flush_penalty + n.get("cache", 0.0),
                8.0,
                97.5,
            )
        )

        # DB query load: misses + N+1 query multiplier during bad release
        miss_fraction = 1.0 - (cache_hit_rate / 100.0)
        n_plus_one_mult = 1.0 + 0.58 * deploy_bad_release
        db_queries_per_sec = admitted_rps * (0.14 + 0.86 * miss_fraction) * n_plus_one_mult
        raw_sat = 100.0 * (db_queries_per_sec / max(25.0, db_pool_capacity * 8.5))
        db_pool_saturation = float(np.clip(raw_sat + n.get("db_sat", 0.0), 4.0, 99.0))

        # Queueing-style nonlinear latency knee when DB pool saturates past ~64%
        headroom = max(0.06, 1.0 - (db_pool_saturation / 105.0))
        queue_latency = 24.0 / headroom + 11.0 * np.maximum(0.0, db_pool_saturation - 64.0)
        api_p99_latency_ms = float(
            np.clip(
                30.0 + 0.022 * admitted_rps + queue_latency + n.get("latency", 0.0),
                20.0,
                3200.0,
            )
        )

        # Downstream Symptom Trap #1: CPU Util (driven by traffic confounder + waiting threads)
        cpu_utilization = float(
            np.clip(
                14.0 + 0.044 * admitted_rps + 0.032 * api_p99_latency_ms + n.get("cpu", 0.0),
                12.0,
                99.0,
            )
        )

        # Downstream Symptom Trap #2: Retry Storm (driven by latency & traffic confounder + client jitter)
        retry_logit = -3.1 + 0.0055 * (api_p99_latency_ms - 170.0) + 0.0014 * (admitted_rps - 600.0)
        retry_storm_rate = float(
            np.clip(
                100.0 * CloudAIOpsSimulator._sigmoid(retry_logit) + n.get("retry", 0.0),
                0.5,
                96.0,
            )
        )

        # True failure probability: driven by DB pool saturation & API latency SLA breach
        fail_logit = (
            -5.75
            + 0.078 * db_pool_saturation
            + 0.0028 * api_p99_latency_ms
            + n.get("failure", 0.0)
        )
        failure_probability = float(np.clip(CloudAIOpsSimulator._sigmoid(fail_logit), 0.005, 0.995))

        return {
            "traffic_rps": round(float(traffic_rps), 2),
            "deploy_bad_release": round(float(deploy_bad_release), 3),
            "db_pool_capacity": round(float(db_pool_capacity), 2),
            "cache_ttl_sec": round(float(cache_ttl_sec), 2),
            "rate_limit_cap": round(float(rate_limit_cap), 2),
            "cache_hit_rate": round(cache_hit_rate, 2),
            "db_pool_saturation": round(db_pool_saturation, 2),
            "api_p99_latency_ms": round(api_p99_latency_ms, 2),
            "cpu_utilization": round(cpu_utilization, 2),
            "retry_storm_rate": round(retry_storm_rate, 2),
            "failure_probability": round(failure_probability, 4),
        }

    def step(self, explore_knobs: bool = False) -> Dict[str, float | int | str]:
        """Advance simulation by one tick and append telemetry."""
        t = self.step_idx
        self.step_idx += 1

        # Diurnal + random walk traffic
        diurnal = 85.0 * np.sin(t / 14.0)
        traffic_rps = float(
            np.clip(
                self.controls.traffic_base_rps + diurnal + self.rng.normal(0.0, 55.0),
                260.0,
                1750.0,
            )
        )

        # Operational knob jitter during historical periods enables causal discovery
        if explore_knobs:
            db_pool = float(np.clip(self.controls.db_pool_capacity + self.rng.uniform(-35.0, 65.0), 52.0, 200.0))
            cache_ttl = float(np.clip(self.controls.cache_ttl_sec + self.rng.uniform(-175.0, 130.0), 30.0, 420.0))
            rate_cap = float(np.clip(self.controls.rate_limit_cap + self.rng.uniform(-800.0, 150.0), 420.0, 1600.0))
        else:
            db_pool = float(np.clip(self.controls.db_pool_capacity + self.rng.normal(0.0, 1.5), 40.0, 220.0))
            cache_ttl = float(np.clip(self.controls.cache_ttl_sec + self.rng.normal(0.0, 2.5), 20.0, 480.0))
            rate_cap = float(np.clip(self.controls.rate_limit_cap + self.rng.normal(0.0, 6.0), 300.0, 1800.0))

        self.controls.cache_flush_impulse *= 0.65

        noise = {
            "cache": float(self.rng.normal(0.0, 1.6)),
            "db_sat": float(self.rng.normal(0.0, 1.8)),
            "latency": float(self.rng.normal(0.0, 14.0)),
            "cpu": float(self.rng.normal(0.0, 4.2)),
            "retry": float(self.rng.normal(0.0, 5.2)),
            "failure": float(self.rng.normal(0.0, 0.12)),
        }

        values = self.evaluate_equations(
            traffic_rps=traffic_rps,
            deploy_bad_release=self.controls.deploy_bad_release,
            db_pool_capacity=db_pool,
            cache_ttl_sec=cache_ttl,
            rate_limit_cap=rate_cap,
            cache_flush_impulse=self.controls.cache_flush_impulse,
            noise=noise,
        )

        record: Dict[str, float | int | str] = {
            "step": t,
            "timestamp": f"T+{t:04d}m",
            "regime": self.controls.regime,
            **values,
        }
        self.records.append(record)
        return record

    def trigger_scenario(self, action: str, steps: int = 45) -> str:
        """Apply an operational incident, recovery, or live tick advance."""
        if action == "healthy_baseline":
            self.bootstrap_initial_history()
            return "Reset cluster to healthy baseline telemetry."

        if action == "bad_deploy":
            self.controls.regime = "incident_bad_deploy"
            self.controls.deploy_bad_release = 1.0
            self.controls.traffic_base_rps = 785.0
            self._record_event(
                self.step_idx,
                "deploy_bad_release",
                "Deployed service v2.4 (introduced cache key bug + N+1 DB queries)",
            )
            for _ in range(steps):
                self.step(explore_knobs=False)
            return "Injected bad deploy v2.4; telemetry reflects degraded cache & DB pool saturation."

        if action == "traffic_surge":
            self.controls.regime = "incident_traffic_surge"
            self.controls.traffic_base_rps = 1680.0
            self.controls.rate_limit_cap = 1680.0
            self.controls.cache_ttl_sec = 135.0
            self._record_event(
                self.step_idx,
                "traffic_surge",
                "Unthrottled flash traffic surge (+145% RPS) saturating DB & cache",
            )
            for _ in range(steps):
                self.step(explore_knobs=False)
            return "Injected external traffic surge; confounding CPU & DB load elevated."

        if action == "cache_stampede":
            self.controls.regime = "incident_cache_stampede"
            self.controls.cache_flush_impulse = 1.0
            self.controls.cache_ttl_sec = 45.0
            self.controls.traffic_base_rps = 900.0
            self._record_event(
                self.step_idx,
                "cache_flush",
                "Redis cluster cache flush + low TTL triggered stampede",
            )
            for _ in range(steps):
                self.step(explore_knobs=False)
            return "Triggered Redis cache stampede."

        if action == "step_tick":
            for _ in range(max(1, min(steps, 10))):
                self.step(explore_knobs=False)
            return f"Advanced cluster telemetry by {max(1, min(steps, 10))} tick(s)."

        raise ValueError(f"Unsupported scenario action: {action}")

    def apply_remediation(self, lever: str, target_value: float, steps: int = 30) -> str:
        """Apply a single production intervention on the simulated cluster."""
        return self.apply_remediations({lever: target_value}, steps=steps)

    def apply_remediations(self, actions: Dict[str, float], steps: int = 30) -> str:
        """Apply one or more simultaneous production interventions on the simulated cluster."""
        summary_parts: List[str] = []
        for lever, target_value in actions.items():
            if lever == "db_pool_capacity":
                self.controls.db_pool_capacity = float(np.clip(target_value, 40.0, 220.0))
            elif lever == "cache_ttl_sec":
                self.controls.cache_ttl_sec = float(np.clip(target_value, 20.0, 480.0))
            elif lever == "rate_limit_cap":
                self.controls.rate_limit_cap = float(np.clip(target_value, 300.0, 1800.0))
            elif lever == "deploy_bad_release":
                self.controls.deploy_bad_release = float(np.clip(target_value, 0.0, 1.0))
            summary_parts.append(f"{lever}={target_value:.2f}")
        # Note: applying interventions on symptom traps (cpu_utilization, retry_storm_rate)
        # intentionally does NOT cure the underlying DB/cache physics in reality.

        self.controls.regime = "remediated"
        joined = ", ".join(summary_parts)
        self._record_event(
            self.step_idx,
            "remediation_applied",
            f"Applied CausalTwin intervention: {joined}",
        )
        for _ in range(steps):
            self.step(explore_knobs=False)
        return f"Applied [{joined}] and observed {steps} post-remediation ticks."

    def get_dataframe(self, window: Optional[int] = None) -> pd.DataFrame:
        df = pd.DataFrame(self.records)
        if window is not None and len(df) > window:
            return df.iloc[-window:].reset_index(drop=True)
        return df

    @staticmethod
    def oracle_intervene(
        baseline_row: Dict[str, float], interventions: Dict[str, float]
    ) -> Dict[str, float]:
        """Ground-truth interventional outcome for automated verification tests."""
        params = {
            "traffic_rps": float(interventions.get("traffic_rps", baseline_row["traffic_rps"])),
            "deploy_bad_release": float(
                interventions.get("deploy_bad_release", baseline_row["deploy_bad_release"])
            ),
            "db_pool_capacity": float(
                interventions.get("db_pool_capacity", baseline_row["db_pool_capacity"])
            ),
            "cache_ttl_sec": float(
                interventions.get("cache_ttl_sec", baseline_row["cache_ttl_sec"])
            ),
            "rate_limit_cap": float(
                interventions.get("rate_limit_cap", baseline_row["rate_limit_cap"])
            ),
        }
        return CloudAIOpsSimulator.evaluate_equations(**params)
