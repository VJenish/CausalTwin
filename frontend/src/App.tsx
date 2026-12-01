import React, { useCallback, useEffect, useState } from "react";
import { RotateCcw, Upload } from "lucide-react";
import { api } from "./api";
import { CausalGraphView } from "./components/CausalGraphView";
import { CorrelationVsCausal } from "./components/CorrelationVsCausal";
import { CsvUploadModal } from "./components/CsvUploadModal";
import { RecommendationPanel } from "./components/RecommendationPanel";
import { TelemetryStream } from "./components/TelemetryStream";
import { WhatIfSimulator } from "./components/WhatIfSimulator";
import type {
  BaselineComparisonResponse,
  CausalGraphResponse,
  RecommendationResponse,
  ScenarioBundle,
  SimulationResponse,
  TelemetryResponse,
} from "./types";

type BottomTab = "proof" | "timeline" | "diagnostics";

export default function App() {
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [graph, setGraph] = useState<CausalGraphResponse | null>(null);
  const [comparison, setComparison] = useState<BaselineComparisonResponse | null>(null);
  const [recommendation, setRecommendation] = useState<RecommendationResponse | null>(null);
  const [simulation, setSimulation] = useState<SimulationResponse | null>(null);
  const [tab, setTab] = useState<BottomTab>("proof");
  const [busy, setBusy] = useState(false);
  const [simLoading, setSimLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [csvOpen, setCsvOpen] = useState(false);

  const loadAll = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const [t, g, c, r] = await Promise.all([
        api.fetchTelemetry(),
        api.fetchGraph(),
        api.fetchComparison(),
        api.fetchRecommendations(0.15),
      ]);
      setTelemetry(t);
      setGraph(g);
      setComparison(c);
      setRecommendation(r);
      setSimulation(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Cannot reach CausalTwin backend.");
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const applyBundle = (bundle: ScenarioBundle) => {
    setTelemetry(bundle.telemetry);
    setGraph(bundle.graph);
    setComparison(bundle.comparison);
    setRecommendation(bundle.recommendation);
    setSimulation(null);
  };

  const handleScenario = async (
    action:
      | "healthy_baseline"
      | "bad_deploy"
      | "traffic_surge"
      | "cache_stampede"
      | "apply_recommended_fix",
    steps = 45
  ) => {
    setBusy(true);
    setError(null);
    try {
      const bundle = await api.triggerScenario(action, steps);
      applyBundle(bundle);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Scenario update failed");
    } finally {
      setBusy(false);
    }
  };

  const handleSimulate = async (interventions: Record<string, number>) => {
    setSimLoading(true);
    try {
      const res = await api.simulateWhatIf(
        interventions,
        "absolute",
        telemetry?.target_node || "failure_probability"
      );
      setSimulation(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Simulation failed");
    } finally {
      setSimLoading(false);
    }
  };

  const latestRow = telemetry?.records[telemetry.records.length - 1] || {};
  const currentState: Record<string, number> = {};
  graph?.nodes.forEach((n) => {
    currentState[n.id] = n.current_value;
  });

  const failPct = (telemetry?.current_failure_prob ?? 0) * 100;
  const dbSat = Number(latestRow.db_pool_saturation ?? 0);
  const p99Ms = Number(latestRow.api_p99_latency_ms ?? 0);
  const isCustom = telemetry?.active_regime?.startsWith("custom:") ?? false;

  return (
    <div className="shell">
      {/* Minimal Header */}
      <header className="header">
        <div>
          <div className="brand-title">
            CausalTwin
            <span className={`pill ${failPct > 40 ? "pill-red" : failPct > 15 ? "pill-warn" : "pill-green"}`}>
              {failPct > 40 ? "Outage Risk" : failPct > 15 ? "Degraded" : "Healthy"}
            </span>
          </div>
          <div className="brand-sub">
            Finds why a system is failing—and the smallest fix that actually works.
          </div>
        </div>

        <div className="actions">
          <button className="btn btn-danger" disabled={busy} onClick={() => handleScenario("bad_deploy", 45)}>
            Simulate Bad Update
          </button>
          <button className="btn" disabled={busy} onClick={() => handleScenario("traffic_surge", 40)}>
            Traffic Spike
          </button>
          <button className="btn" disabled={busy} onClick={() => handleScenario("healthy_baseline")}>
            <RotateCcw size={13} /> Reset Healthy
          </button>
          <button className="btn" disabled={busy} onClick={() => setCsvOpen(true)}>
            <Upload size={13} /> Upload CSV
          </button>
        </div>
      </header>

      {error && (
        <div
          style={{
            marginBottom: 16,
            padding: "12px 16px",
            borderRadius: 10,
            background: "var(--danger-soft)",
            border: "1px solid #fecaca",
            color: "var(--danger)",
            fontSize: "0.84rem",
          }}
        >
          {error}
        </div>
      )}

      {/* Plain-English Hero Diagnosis */}
      {recommendation && (
        <RecommendationPanel
          recommendation={recommendation}
          onApplyFix={() => handleScenario("apply_recommended_fix", 30)}
          busy={busy}
        />
      )}

      {/* 3 Calm Summary Numbers */}
      {telemetry && (
        <section className="metrics-row">
          <div className="metric-tile">
            <div className="metric-label">User Crash Risk</div>
            <div
              className="metric-value mono"
              style={{ color: failPct > 40 ? "var(--danger)" : failPct > 15 ? "var(--warn)" : "var(--success)" }}
            >
              {isCustom ? Number(telemetry.current_failure_prob).toFixed(2) : `${failPct.toFixed(0)}%`}
            </div>
            <div className="metric-hint">Goal: keep below 15%</div>
          </div>

          <div className="metric-tile">
            <div className="metric-label">Average Slowest Wait Time</div>
            <div className="metric-value mono">{isCustom ? "—" : `${Math.round(p99Ms)} ms`}</div>
            <div className="metric-hint">Under 250 ms feels instant to users</div>
          </div>

          <div className="metric-tile">
            <div className="metric-label">Database Workload</div>
            <div className="metric-value mono">{isCustom ? "—" : `${dbSat.toFixed(0)}%`}</div>
            <div className="metric-hint">Slowdowns accelerate above ~65% full</div>
          </div>
        </section>
      )}

      {/* Primary Workspace: Map + What-If Simulator */}
      {graph && telemetry && (
        <section className="workspace-grid">
          <CausalGraphView
            graph={graph}
            highlightedPath={simulation?.activated_paths?.[0] || []}
          />
          <WhatIfSimulator
            variables={telemetry.variables}
            currentState={currentState}
            simulation={simulation}
            onSimulate={handleSimulate}
            simLoading={simLoading}
          />
        </section>
      )}

      {/* Clean Progressive-Disclosure Tabs */}
      {comparison && telemetry && (
        <section>
          <div className="tabs-bar">
            <button
              className={`tab-btn ${tab === "proof" ? "active" : ""}`}
              onClick={() => setTab("proof")}
            >
              Why Normal AI Gets Fooled
            </button>
            <button
              className={`tab-btn ${tab === "timeline" ? "active" : ""}`}
              onClick={() => setTab("timeline")}
            >
              Live Timeline
            </button>
            <button
              className={`tab-btn ${tab === "diagnostics" ? "active" : ""}`}
              onClick={() => setTab("diagnostics")}
            >
              Technical Diagnostics (Engineers)
            </button>
          </div>

          {tab === "proof" && <CorrelationVsCausal comparison={comparison} technicalMode={false} />}
          {tab === "timeline" && <TelemetryStream telemetry={telemetry} />}
          {tab === "diagnostics" && <CorrelationVsCausal comparison={comparison} technicalMode={true} />}
        </section>
      )}

      {telemetry && (
        <CsvUploadModal
          open={csvOpen}
          onClose={() => setCsvOpen(false)}
          onUpload={async (fname, text) => {
            const b = await api.uploadCsv(fname, text);
            applyBundle(b);
          }}
          isCustom={isCustom}
          variables={telemetry.variables}
          targetNode={telemetry.target_node}
          onConfigureCustom={async (target, levers) => {
            const b = await api.configureCustom(target, levers, 0.15);
            applyBundle(b);
          }}
          onResetCloud={async () => {
            const b = await api.resetCloud();
            applyBundle(b);
          }}
        />
      )}
    </div>
  );
}
