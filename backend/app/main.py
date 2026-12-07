"""FastAPI service exposing CausalTwin AIOps discovery, simulation, and optimization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional
import json
import networkx as nx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .baseline_ml import BaselineMLComparator
from .causal_discovery import CausalDiscoveryEngine
from .ingestion import parse_custom_csv
from .optimizer import InterventionOptimizer
from .reporting import build_rca_markdown, build_rca_payload
from .presets import (
    ECOMMERCE_SPECS,
    MANUFACTURING_SPECS,
    EcommerceSimulator,
    SmartManufacturingSimulator,
)
from .schemas import (
    ApplyInterventionRequest,
    BaselineComparisonResponse,
    CausalEdge,
    CausalGraphResponse,
    CausalNode,
    ConfounderWarning,
    CsvUploadRequest,
    CustomConfigRequest,
    EarlyWarningSignal,
    InterventionRequest,
    PresetSwitchRequest,
    RecommendationResponse,
    RemediationVerificationRecord,
    ScenarioActionRequest,
    SimulationResponse,
    TelemetryResponse,
    VariableSpec,
    VerificationScorecardResponse,
)
from .scm_engine import SCMEngine
from .simulator import CLOUD_VARIABLE_SPECS, CloudAIOpsSimulator


class TwinState:
    """Stateful orchestrator holding active stream/dataset and fitted causal models."""

    def __init__(self) -> None:
        self.simulator: CloudAIOpsSimulator | SmartManufacturingSimulator | EcommerceSimulator = CloudAIOpsSimulator(seed=42)
        self.discovery = CausalDiscoveryEngine(alpha_sig=0.015, n_bootstrap=16, seed=7)
        self.scm = SCMEngine(n_bootstrap=25, seed=101)

        self.is_custom = False
        self.preset_id = "cloud_aiops"
        self.scenario_name = "Cloud Microservices AIOps"
        self.specs: List[VariableSpec] = list(CLOUD_VARIABLE_SPECS)
        self.target_node: str = "failure_probability"
        self.custom_df: Optional[pd.DataFrame] = None
        self.custom_events: List[Dict[str, float | int | str]] = []

        # Cached artifacts
        self.dag: nx.DiGraph = nx.DiGraph()
        self.edges: List[CausalEdge] = []
        self.drift_detected: bool = False
        self.drift_summary: str = ""
        self.confounder_warnings: List[ConfounderWarning] = []
        self.early_warnings: List[EarlyWarningSignal] = []
        self.discovery_ms: float = 0.0
        self.baseline_comparison: Optional[BaselineComparisonResponse] = None
        self.verification_history: List[RemediationVerificationRecord] = []

        self.rebuild()

    def switch_preset(self, preset_id: str) -> str:
        self.is_custom = False
        self.preset_id = preset_id
        self.target_node = "failure_probability"
        self.verification_history.clear()

        if preset_id == "smart_manufacturing":
            self.simulator = SmartManufacturingSimulator(seed=77)
            self.scenario_name = "Smart Manufacturing Line"
            self.specs = list(MANUFACTURING_SPECS)
        elif preset_id == "ecommerce_ops":
            self.simulator = EcommerceSimulator(seed=99)
            self.scenario_name = "E-Commerce Checkout Ops"
            self.specs = list(ECOMMERCE_SPECS)
        else:
            self.preset_id = "cloud_aiops"
            self.simulator = CloudAIOpsSimulator(seed=42)
            self.scenario_name = "Cloud Microservices AIOps"
            self.specs = list(CLOUD_VARIABLE_SPECS)

        self.rebuild()
        return f"Switched live digital twin to {self.scenario_name}."

    def active_df(self) -> pd.DataFrame:
        if self.is_custom and self.custom_df is not None:
            return self.custom_df
        return self.simulator.get_dataframe()

    def active_events(self) -> List[Dict[str, float | int | str]]:
        if self.is_custom:
            return self.custom_events
        return self.simulator.events

    def current_factual_state(self) -> Dict[str, float]:
        df = self.active_df()
        row = df.iloc[-1]
        return {
            s.id: float(row[s.id])
            for s in self.specs
            if s.id in df.columns
        }

    def rebuild(self, fast: bool = False) -> None:
        df = self.active_df()
        (
            self.dag,
            self.edges,
            self.drift_detected,
            self.drift_summary,
            self.confounder_warnings,
            self.discovery_ms,
        ) = self.discovery.discover(
            df,
            self.specs,
            target_node=self.target_node,
            n_bootstrap_override=6 if fast else None,
        )

        self.scm.fit(
            df,
            self.dag,
            self.specs,
            n_bootstrap_override=10 if fast else None,
        )
        self.early_warnings = self.discovery.compute_early_warnings(
            df, self.dag, self.specs, target_node=self.target_node
        )
        self.baseline_comparison = BaselineMLComparator.compare(
            df, self.specs, self.scm, target_node=self.target_node
        )

    def get_graph_response(self) -> CausalGraphResponse:
        df = self.active_df()
        factual = self.current_factual_state()
        base_idx = min(20, len(df) - 1)
        baseline_row = df.iloc[: base_idx + 1].mean(numeric_only=True)

        nodes: List[CausalNode] = []
        for s in self.specs:
            if s.id not in df.columns:
                continue
            eq = self.scm.main_equations.get(s.id)
            r2 = eq.r2 if eq is not None else 0.0
            parents = list(self.dag.predecessors(s.id)) if s.id in self.dag else []
            nodes.append(
                CausalNode(
                    id=s.id,
                    label=s.label,
                    unit=s.unit,
                    role=s.role,
                    actionable=s.actionable,
                    current_value=round(factual[s.id], 4),
                    baseline_value=round(float(baseline_row.get(s.id, factual[s.id])), 4),
                    min_bound=s.min_bound,
                    max_bound=s.max_bound,
                    r2_score=r2,
                    parents=parents,
                )
            )

        return CausalGraphResponse(
            scenario_name=self.scenario_name,
            window_size=min(180, len(df)),
            discovery_ms=self.discovery_ms,
            nodes=nodes,
            edges=self.edges,
            drift_detected=self.drift_detected,
            drift_summary=self.drift_summary,
            confounder_warnings=self.confounder_warnings,
            early_warnings=self.early_warnings,
        )

    def get_telemetry_response(self, limit: int = 120) -> TelemetryResponse:
        df = self.active_df()
        sliced = df.iloc[-limit:] if len(df) > limit else df
        records = sliced.to_dict(orient="records")
        latest = records[-1] if records else {}
        return TelemetryResponse(
            preset_id="custom" if self.is_custom else self.preset_id,
            scenario_name=self.scenario_name,
            active_regime=str(latest.get("regime", "custom")),
            total_steps=len(df),
            current_failure_prob=float(latest.get(self.target_node, 0.0)),
            current_latency_ms=float(latest.get("api_p99_latency_ms", 0.0)),
            target_node=self.target_node,
            variables=self.specs,
            records=records,
            events=self.active_events()[-25:],
        )

    def get_verification_scorecard(self) -> VerificationScorecardResponse:
        recs = self.verification_history
        if not recs:
            return VerificationScorecardResponse(
                total_verifications=0,
                mean_abs_error_pts=0.0,
                ci_calibration_rate=0.0,
                latest=None,
                records=[],
            )
        mae = sum(r.abs_error_pts for r in recs) / len(recs)
        cal = sum(1 for r in recs if r.within_ci) / len(recs)
        return VerificationScorecardResponse(
            total_verifications=len(recs),
            mean_abs_error_pts=round(mae, 2),
            ci_calibration_rate=round(cal, 2),
            latest=recs[-1],
            records=list(reversed(recs[-10:])),
        )


twin = TwinState()

app = FastAPI(
    title="CausalTwin AIOps API",
    description="Dynamic Causal Digital Twin for Root-Cause Discovery & Counterfactual Remediation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, str | bool | int]:
    return {
        "status": "ok",
        "scenario": twin.scenario_name,
        "is_custom": twin.is_custom,
        "total_steps": len(twin.active_df()),
    }


@app.get("/api/telemetry", response_model=TelemetryResponse)
def get_telemetry(limit: int = Query(default=120, ge=20, le=500)) -> TelemetryResponse:
    return twin.get_telemetry_response(limit=limit)


@app.get("/api/causal-graph", response_model=CausalGraphResponse)
def get_causal_graph() -> CausalGraphResponse:
    return twin.get_graph_response()


@app.get("/api/baseline-comparison", response_model=BaselineComparisonResponse)
def get_baseline_comparison() -> BaselineComparisonResponse:
    if twin.baseline_comparison is None:
        twin.rebuild()
    return twin.baseline_comparison  # type: ignore[return-value]


@app.get("/api/recommendations", response_model=RecommendationResponse)
def get_recommendations(
    safe_threshold: float = Query(default=0.15, ge=0.01, le=0.95),
) -> RecommendationResponse:
    return InterventionOptimizer.recommend(
        factual_state=twin.current_factual_state(),
        specs=twin.specs,
        scm=twin.scm,
        target_node=twin.target_node,
        safe_threshold=safe_threshold,
        confounder_warnings=twin.confounder_warnings,
    )


@app.get("/api/verification-scorecard", response_model=VerificationScorecardResponse)
def get_verification_scorecard() -> VerificationScorecardResponse:
    return twin.get_verification_scorecard()


@app.get("/api/export-rca")
def export_rca_report(
    format: Literal["markdown", "json"] = Query(default="markdown"),
) -> Response:
    telemetry = twin.get_telemetry_response(limit=120)
    graph = twin.get_graph_response()
    comparison = get_baseline_comparison()
    recommendation = get_recommendations(safe_threshold=0.15)
    verification = twin.get_verification_scorecard()

    slug = telemetry.preset_id or "custom"
    if format == "json":
        payload = build_rca_payload(telemetry, graph, comparison, recommendation, verification)
        return Response(
            content=json.dumps(payload, indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="causaltwin-rca-{slug}.json"'
            },
        )

    md = build_rca_markdown(telemetry, graph, comparison, recommendation, verification)
    return Response(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="causaltwin-rca-{slug}.md"'
        },
    )


@app.post("/api/simulate", response_model=SimulationResponse)
def simulate_what_if(req: InterventionRequest) -> SimulationResponse:
    target = req.target_node if req.target_node in twin.scm.specs_by_id else twin.target_node
    return twin.scm.simulate_intervention(
        factual_state=twin.current_factual_state(),
        raw_interventions=req.interventions,
        mode=req.mode,
        target_node=target,
        n_bootstrap=req.n_bootstrap,
    )


@app.post("/api/scenario")
def run_scenario(req: ScenarioActionRequest) -> Dict[str, object]:
    if twin.is_custom:
        twin.switch_preset(twin.preset_id)

    if req.action == "apply_recommended_fix":
        factual_before = twin.current_factual_state()
        pre_fail = float(factual_before.get(twin.target_node, 0.0))
        rec = InterventionOptimizer.recommend(
            factual_state=factual_before,
            specs=twin.specs,
            scm=twin.scm,
            target_node=twin.target_node,
            safe_threshold=0.15,
            confounder_warnings=twin.confounder_warnings,
        )
        if rec.best_intervention is None:
            msg = "Cluster already healthy; no remediation needed."
        else:
            best = rec.best_intervention
            action_map = (
                {a.lever: a.recommended_value for a in best.actions}
                if best.actions
                else {best.lever: best.recommended_value}
            )
            msg = twin.simulator.apply_remediations(action_map, steps=30)
            post_df = twin.simulator.get_dataframe()
            actual_post = float(post_df.iloc[-10:][twin.target_node].mean())
            abs_err_pts = abs(best.predicted_failure_prob - actual_post) * 100.0
            actual_red_pts = (pre_fail - actual_post) * 100.0
            within_ci = (best.ci_low - 0.03) <= actual_post <= (best.ci_high + 0.03)
            if abs_err_pts <= 8.0:
                verdict = "accurate"
            elif actual_post < best.predicted_failure_prob:
                verdict = "conservative"
            else:
                verdict = "underestimated"

            twin.verification_history.append(
                RemediationVerificationRecord(
                    id=len(twin.verification_history) + 1,
                    timestamp=str(post_df.iloc[-1]["timestamp"]),
                    lever=best.lever,
                    label=best.label,
                    unit=best.unit,
                    from_value=best.current_value,
                    to_value=best.recommended_value,
                    pre_failure_prob=round(pre_fail, 4),
                    predicted_post_failure_prob=best.predicted_failure_prob,
                    ci_low=best.ci_low,
                    ci_high=best.ci_high,
                    actual_post_failure_prob=round(actual_post, 4),
                    abs_error_pts=round(abs_err_pts, 2),
                    actual_reduction_pts=round(actual_red_pts, 2),
                    within_ci=within_ci,
                    verdict=verdict,
                )
            )
    else:
        msg = twin.simulator.trigger_scenario(req.action, steps=req.steps)

    twin.rebuild(fast=(req.action == "step_tick"))
    return {
        "message": msg,
        "telemetry": twin.get_telemetry_response(limit=120),
        "graph": twin.get_graph_response(),
        "comparison": twin.baseline_comparison,
        "recommendation": get_recommendations(safe_threshold=0.15),
        "verification": twin.get_verification_scorecard(),
    }


@app.post("/api/apply-intervention")
def apply_custom_intervention(req: ApplyInterventionRequest) -> Dict[str, object]:
    if twin.is_custom:
        raise HTTPException(status_code=400, detail="Live intervention execution requires simulator mode.")
    if not req.actions:
        raise HTTPException(status_code=400, detail="At least one lever action is required.")

    factual_before = twin.current_factual_state()
    pre_fail = float(factual_before.get(twin.target_node, 0.0))

    # Predict via SCM if caller didn't supply exact precomputed CI bounds
    sim = twin.scm.simulate_intervention(
        factual_state=factual_before,
        raw_interventions=req.actions,
        mode="absolute",
        target_node=twin.target_node,
        n_bootstrap=20,
    )
    pred_fail = req.predicted_failure_prob if req.predicted_failure_prob is not None else sim.counterfactual_target
    ci_lo = req.ci_low if req.ci_low is not None else sim.ci_low
    ci_hi = req.ci_high if req.ci_high is not None else sim.ci_high

    msg = twin.simulator.apply_remediations(req.actions, steps=30)
    post_df = twin.simulator.get_dataframe()
    actual_post = float(post_df.iloc[-10:][twin.target_node].mean())
    abs_err_pts = abs(pred_fail - actual_post) * 100.0
    actual_red_pts = (pre_fail - actual_post) * 100.0
    within_ci = (ci_lo - 0.03) <= actual_post <= (ci_hi + 0.03)
    verdict = "accurate" if abs_err_pts <= 8.0 else ("conservative" if actual_post < pred_fail else "underestimated")

    first_lever = next(iter(req.actions.keys()))
    first_val = req.actions[first_lever]
    spec = twin.scm.specs_by_id.get(first_lever)

    twin.verification_history.append(
        RemediationVerificationRecord(
            id=len(twin.verification_history) + 1,
            timestamp=str(post_df.iloc[-1]["timestamp"]),
            lever="+".join(req.actions.keys()),
            label=req.label,
            unit=spec.unit if spec and len(req.actions) == 1 else "joint",
            from_value=round(float(factual_before.get(first_lever, 0.0)), 3),
            to_value=round(float(first_val), 3),
            pre_failure_prob=round(pre_fail, 4),
            predicted_post_failure_prob=round(pred_fail, 4),
            ci_low=round(ci_lo, 4),
            ci_high=round(ci_hi, 4),
            actual_post_failure_prob=round(actual_post, 4),
            abs_error_pts=round(abs_err_pts, 2),
            actual_reduction_pts=round(actual_red_pts, 2),
            within_ci=within_ci,
            verdict=verdict,
        )
    )

    twin.rebuild()
    return {
        "message": msg,
        "telemetry": twin.get_telemetry_response(limit=120),
        "graph": twin.get_graph_response(),
        "comparison": twin.baseline_comparison,
        "recommendation": get_recommendations(safe_threshold=0.15),
        "verification": twin.get_verification_scorecard(),
    }


@app.post("/api/upload-csv")
def upload_custom_csv(req: CsvUploadRequest) -> Dict[str, object]:
    raw = req.csv_text.encode("utf-8")
    try:
        df, specs, events = parse_custom_csv(raw, filename=req.filename or "dataset.csv")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    twin.is_custom = True
    twin.scenario_name = f"Custom Dataset ({req.filename})"
    twin.custom_df = df
    twin.custom_events = events
    twin.specs = specs
    target_spec = next((s for s in specs if s.role == "target"), specs[-1])
    twin.target_node = target_spec.id
    twin.rebuild()

    return {
        "message": f"Ingested {len(df)} rows across {len(specs)} variables.",
        "telemetry": twin.get_telemetry_response(limit=150),
        "graph": twin.get_graph_response(),
        "comparison": twin.baseline_comparison,
        "recommendation": get_recommendations(safe_threshold=0.15),
        "verification": twin.get_verification_scorecard(),
    }


@app.post("/api/custom-config")
def configure_custom_dataset(req: CustomConfigRequest) -> Dict[str, object]:
    if not twin.is_custom or twin.custom_df is None:
        raise HTTPException(status_code=400, detail="No custom dataset currently loaded.")
    if req.target_node not in twin.custom_df.columns:
        raise HTTPException(status_code=400, detail=f"Unknown target column: {req.target_node}")

    twin.target_node = req.target_node
    lever_set = set(req.actionable_levers)
    updated_specs: List[VariableSpec] = []
    for s in twin.specs:
        if s.id == req.target_node:
            updated_specs.append(s.model_copy(update={"role": "target", "actionable": False}))
        else:
            role = "lever" if s.id in lever_set else ("event" if s.role == "event" else "mediator")
            updated_specs.append(s.model_copy(update={"role": role, "actionable": s.id in lever_set}))

    twin.specs = updated_specs
    twin.rebuild()
    return {
        "message": f"Re-fitted causal twin for target '{req.target_node}'.",
        "telemetry": twin.get_telemetry_response(limit=150),
        "graph": twin.get_graph_response(),
        "comparison": twin.baseline_comparison,
        "recommendation": get_recommendations(safe_threshold=req.safe_threshold),
        "verification": twin.get_verification_scorecard(),
    }


@app.post("/api/switch-preset")
def switch_preset_endpoint(req: PresetSwitchRequest) -> Dict[str, object]:
    msg = twin.switch_preset(req.preset)
    return {
        "message": msg,
        "telemetry": twin.get_telemetry_response(limit=120),
        "graph": twin.get_graph_response(),
        "comparison": twin.baseline_comparison,
        "recommendation": get_recommendations(safe_threshold=0.15),
        "verification": twin.get_verification_scorecard(),
    }


@app.post("/api/reset-cloud")
def reset_to_cloud() -> Dict[str, object]:
    msg = twin.switch_preset("cloud_aiops")
    return {
        "message": msg,
        "telemetry": twin.get_telemetry_response(limit=120),
        "graph": twin.get_graph_response(),
        "comparison": twin.baseline_comparison,
        "recommendation": get_recommendations(safe_threshold=0.15),
        "verification": twin.get_verification_scorecard(),
    }


_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
