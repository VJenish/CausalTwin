"""FastAPI service exposing CausalTwin AIOps discovery, simulation, and optimization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import networkx as nx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .baseline_ml import BaselineMLComparator
from .causal_discovery import CausalDiscoveryEngine
from .ingestion import parse_custom_csv
from .optimizer import InterventionOptimizer
from .schemas import (
    BaselineComparisonResponse,
    CausalEdge,
    CausalGraphResponse,
    CausalNode,
    ConfounderWarning,
    CsvUploadRequest,
    CustomConfigRequest,
    InterventionRequest,
    RecommendationResponse,
    ScenarioActionRequest,
    SimulationResponse,
    TelemetryResponse,
    VariableSpec,
)
from .scm_engine import SCMEngine
from .simulator import CLOUD_VARIABLE_SPECS, CloudAIOpsSimulator


class TwinState:
    """Stateful orchestrator holding active stream/dataset and fitted causal models."""

    def __init__(self) -> None:
        self.simulator = CloudAIOpsSimulator(seed=42)
        self.discovery = CausalDiscoveryEngine(alpha_sig=0.015, n_bootstrap=16, seed=7)
        self.scm = SCMEngine(n_bootstrap=25, seed=101)

        self.is_custom = False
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
        self.discovery_ms: float = 0.0
        self.baseline_comparison: Optional[BaselineComparisonResponse] = None

        self.rebuild()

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

    def rebuild(self) -> None:
        df = self.active_df()
        (
            self.dag,
            self.edges,
            self.drift_detected,
            self.drift_summary,
            self.confounder_warnings,
            self.discovery_ms,
        ) = self.discovery.discover(df, self.specs, target_node=self.target_node)

        self.scm.fit(df, self.dag, self.specs)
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
        )

    def get_telemetry_response(self, limit: int = 120) -> TelemetryResponse:
        df = self.active_df()
        sliced = df.iloc[-limit:] if len(df) > limit else df
        records = sliced.to_dict(orient="records")
        latest = records[-1] if records else {}
        return TelemetryResponse(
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
        twin.is_custom = False
        twin.scenario_name = "Cloud Microservices AIOps"
        twin.specs = list(CLOUD_VARIABLE_SPECS)
        twin.target_node = "failure_probability"

    if req.action == "apply_recommended_fix":
        rec = InterventionOptimizer.recommend(
            factual_state=twin.current_factual_state(),
            specs=twin.specs,
            scm=twin.scm,
            target_node=twin.target_node,
            safe_threshold=0.15,
            confounder_warnings=twin.confounder_warnings,
        )
        if rec.best_intervention is None:
            msg = "Cluster already healthy; no remediation needed."
        else:
            msg = twin.simulator.apply_remediation(
                lever=rec.best_intervention.lever,
                target_value=rec.best_intervention.recommended_value,
                steps=30,
            )
    else:
        msg = twin.simulator.trigger_scenario(req.action, steps=req.steps)

    twin.rebuild()
    return {
        "message": msg,
        "telemetry": twin.get_telemetry_response(limit=120),
        "graph": twin.get_graph_response(),
        "comparison": twin.baseline_comparison,
        "recommendation": get_recommendations(safe_threshold=0.15),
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
    }


@app.post("/api/reset-cloud")
def reset_to_cloud() -> Dict[str, object]:
    twin.is_custom = False
    twin.scenario_name = "Cloud Microservices AIOps"
    twin.specs = list(CLOUD_VARIABLE_SPECS)
    twin.target_node = "failure_probability"
    twin.simulator.bootstrap_initial_history()
    twin.rebuild()
    return {
        "message": "Restored Cloud Microservices AIOps digital twin.",
        "telemetry": twin.get_telemetry_response(limit=120),
        "graph": twin.get_graph_response(),
        "comparison": twin.baseline_comparison,
        "recommendation": get_recommendations(safe_threshold=0.15),
    }


_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
