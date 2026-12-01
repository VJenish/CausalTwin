"""Typed Pydantic contracts for the CausalTwin AIOps API."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


NodeRole = Literal[
    "exogenous",
    "event",
    "lever",
    "mediator",
    "symptom_trap",
    "target",
]

EdgeStatus = Literal["stable", "strengthened", "new_drift", "weakened"]


class VariableSpec(BaseModel):
    """Metadata and operational constraints for a system variable."""

    id: str
    label: str
    unit: str = ""
    role: NodeRole = "mediator"
    actionable: bool = False
    min_bound: float = 0.0
    max_bound: float = 100.0
    cost_per_pct_change: float = 1.0
    preferred_direction: Literal["increase", "decrease", "either"] = "either"


class CausalNode(BaseModel):
    """Node inside the discovered dynamic causal DAG."""

    id: str
    label: str
    unit: str
    role: NodeRole
    actionable: bool
    current_value: float
    baseline_value: float
    min_bound: float
    max_bound: float
    r2_score: float = Field(ge=-1.0, le=1.0)
    parents: List[str] = Field(default_factory=list)


class CausalEdge(BaseModel):
    """Directed causal link discovered from time-series + event data."""

    source: str
    target: str
    weight: float
    normalized_strength: float = Field(ge=0.0, le=1.0)
    lag: int = Field(ge=0, le=5)
    confidence: float = Field(ge=0.0, le=1.0)
    p_value: float = Field(ge=0.0, le=1.0)
    status: EdgeStatus = "stable"
    mechanism: str = ""


class ConfounderWarning(BaseModel):
    """Diagnostic flag when residual correlation suggests latent confounding."""

    var_a: str
    var_b: str
    residual_corr: float
    severity: Literal["low", "medium", "high"]
    message: str


class CausalGraphResponse(BaseModel):
    """Full discovered DAG, node diagnostics, and drift summary."""

    scenario_name: str
    window_size: int
    discovery_ms: float
    nodes: List[CausalNode]
    edges: List[CausalEdge]
    drift_detected: bool
    drift_summary: str
    confounder_warnings: List[ConfounderWarning] = Field(default_factory=list)


class TelemetryResponse(BaseModel):
    """Time-series telemetry and discrete event log."""

    scenario_name: str
    active_regime: str
    total_steps: int
    current_failure_prob: float
    current_latency_ms: float
    target_node: str
    variables: List[VariableSpec]
    records: List[Dict[str, float | int | str]]
    events: List[Dict[str, float | int | str]]


class InterventionRequest(BaseModel):
    """What-if do()-intervention query."""

    interventions: Dict[str, float] = Field(
        default_factory=dict,
        description="Mapping of node_id -> target absolute value or delta percentage.",
    )
    mode: Literal["absolute", "delta_pct"] = "delta_pct"
    target_node: str = "failure_probability"
    n_bootstrap: int = Field(default=25, ge=5, le=100)


class NodeImpact(BaseModel):
    """Predicted counterfactual shift for a single downstream or intervened node."""

    node: str
    label: str
    unit: str
    baseline_value: float
    counterfactual_value: float
    delta: float
    delta_pct: float
    ci_low: float
    ci_high: float
    intervened: bool = False


class SimulationResponse(BaseModel):
    """Result of a do()-calculus counterfactual simulation."""

    target_node: str
    baseline_target: float
    counterfactual_target: float
    target_delta: float
    target_reduction_pct_points: float
    ci_low: float
    ci_high: float
    node_impacts: List[NodeImpact]
    activated_paths: List[List[str]]
    explanation: str


class CorrelationVsCausalItem(BaseModel):
    """Side-by-side comparison of naive ML importance vs causal do() ATE."""

    variable: str
    label: str
    role: NodeRole
    actionable: bool
    pearson_corr: float
    rf_importance: float
    naive_rank: int
    causal_ate_10pct: float
    causal_rank: int
    is_spurious_trap: bool
    diagnosis: str


class BaselineComparisonResponse(BaseModel):
    """Proof separating correlation-based ML from intervention-based causality."""

    target_node: str
    rf_r2_score: float
    items: List[CorrelationVsCausalItem]
    headline_insight: str


class RecommendationCandidate(BaseModel):
    """A candidate minimal intervention evaluated by the optimizer."""

    lever: str
    label: str
    unit: str
    current_value: float
    recommended_value: float
    change_delta: float
    change_pct: float
    operational_cost: float
    predicted_failure_prob: float
    failure_reduction_pts: float
    ci_low: float
    ci_high: float
    feasible: bool
    confidence: float
    causal_path: List[str] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    """Smallest-intervention remediation plan with counter-example and trace."""

    current_failure_prob: float
    target_threshold: float
    status: Literal["healthy", "mitigatable", "partial_mitigation"]
    best_intervention: Optional[RecommendationCandidate] = None
    alternatives: List[RecommendationCandidate] = Field(default_factory=list)
    symptom_counterexample: Optional[RecommendationCandidate] = None
    causal_trace: List[str] = Field(default_factory=list)
    confidence_score: float
    confounder_risk: Literal["low", "medium", "high"]
    explanation: str


class ScenarioActionRequest(BaseModel):
    """Trigger a live operational regime shift, fault injection, or recovery."""

    action: Literal[
        "healthy_baseline",
        "bad_deploy",
        "traffic_surge",
        "cache_stampede",
        "apply_recommended_fix",
        "step_tick",
    ]
    steps: int = Field(default=60, ge=1, le=300)


class CustomConfigRequest(BaseModel):
    """Configure target & actionable levers after uploading custom CSV/JSON."""

    target_node: str
    actionable_levers: List[str]
    safe_threshold: float = Field(default=0.15, ge=0.01, le=0.95)


class CsvUploadRequest(BaseModel):
    """JSON payload carrying raw CSV text for custom causal discovery."""

    filename: str = "dataset.csv"
    csv_text: str
