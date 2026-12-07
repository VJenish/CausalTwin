import React, { useCallback, useEffect, useRef, useState } from "react";
import { Download, Pause, Play, RotateCcw, Upload } from "lucide-react";
import { api } from "./api";
import { CausalGraphView } from "./components/CausalGraphView";
import { CorrelationVsCausal } from "./components/CorrelationVsCausal";
import { CostRiskChart } from "./components/CostRiskChart";
import { CsvUploadModal } from "./components/CsvUploadModal";
import { RecommendationPanel } from "./components/RecommendationPanel";
import { TelemetryStream } from "./components/TelemetryStream";
import { VerificationScorecard } from "./components/VerificationScorecard";
import { WhatIfSimulator } from "./components/WhatIfSimulator";
import type {
  BaselineComparisonResponse,
  CausalGraphResponse,
  RecommendationCandidate,
  RecommendationResponse,
  ScenarioBundle,
  SimulationResponse,
  TelemetryResponse,
  VerificationScorecardResponse,
} from "./types";

type BottomTab = "proof" | "options" | "timeline" | "diagnostics";
type PresetId = "cloud_aiops" | "smart_manufacturing" | "ecommerce_ops";

const PRESET_META: Record<
  PresetId,
  { label: string; fault1: string; fault2: string }
> = {
  cloud_aiops: {
    label: "Cloud App",
    fault1: "Simulate Bad Update",
    fault2: "Traffic Spike",
  },
  smart_manufacturing: {
    label: "Factory Line",
    fault1: "Simulate Coolant Drop",
    fault2: "Heavy Batch + Heat",
  },
  ecommerce_ops: {
    label: "E-Commerce",
    fault1: "Simulate Promo Bug",
    fault2: "Flash Sale Surge",
  },
};

export default function App() {
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [graph, setGraph] = useState<CausalGraphResponse | null>(null);
  const [comparison, setComparison] = useState<BaselineComparisonResponse | null>(null);
  const [recommendation, setRecommendation] = useState<RecommendationResponse | null>(null);
  const [verification, setVerification] = useState<VerificationScorecardResponse | null>(null);
  const [simulation, setSimulation] = useState<SimulationResponse | null>(null);
  const [tab, setTab] = useState<BottomTab>("proof");
  const [isStreaming, setIsStreaming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [simLoading, setSimLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [csvOpen, setCsvOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const tickInFlight = useRef(false);

  const loadAll = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const [t, g, c, r, v] = await Promise.all([
        api.fetchTelemetry(),
        api.fetchGraph(),
        api.fetchComparison(),
        api.fetchRecommendations(0.15),
        api.fetchVerificationScorecard(),
      ]);
      setTelemetry(t);
      setGraph(g);
      setComparison(c);
      setRecommendation(r);
      setVerification(v);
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
    if (bundle.verification) {
      setVerification(bundle.verification);
    }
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

  const handleSwitchPreset = async (preset: PresetId) => {
    setIsStreaming(false);
    setBusy(true);
    setError(null);
    try {
      const bundle = await api.switchPreset(preset);
      applyBundle(bundle);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to switch industry preset");
    } finally {
      setBusy(false);
    }
  };

  const handleApplyCandidate = async (candidate: RecommendationCandidate) => {
    setBusy(true);
    setError(null);
    try {
      const actions: Record<string, number> = {};
      if (candidate.actions && candidate.actions.length > 0) {
        candidate.actions.forEach((a) => {
          actions[a.lever] = a.recommended_value;
        });
      } else {
        actions[candidate.lever] = candidate.recommended_value;
      }
      const bundle = await api.applyIntervention(
        actions,
        candidate.label,
        candidate.predicted_failure_prob,
        candidate.ci_low,
        candidate.ci_high
      );
      applyBundle(bundle);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to apply intervention");
    } finally {
      setBusy(false);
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
  const activePreset = (
    telemetry?.preset_id === "smart_manufacturing" || telemetry?.preset_id === "ecommerce_ops"
      ? telemetry.preset_id
      : "cloud_aiops"
  ) as PresetId;
  const presetUi = PRESET_META[activePreset];

  // Live Auto-Streaming loop (steps 3 ticks every 2.5s when active)
  useEffect(() => {
    if (!isStreaming || isCustom) return;
    const timer = window.setInterval(async () => {
      if (tickInFlight.current) return;
      tickInFlight.current = true;
      try {
        const bundle = await api.triggerScenario("step_tick", 3);
        applyBundle(bundle);
      } catch {
        // Pause smoothly if backend becomes unreachable
        setIsStreaming(false);
      } finally {
        tickInFlight.current = false;
      }
    }, 2500);
    return () => window.clearInterval(timer);
  }, [isStreaming, isCustom]);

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
          <div
            style={{
              display: "inline-flex",
              padding: 3,
              borderRadius: 9,
              background: "var(--bg-subtle)",
              border: "1px solid var(--border)",
              gap: 2,
            }}
          >
            {(Object.keys(PRESET_META) as PresetId[]).map((pid) => {
              const selected = !isCustom && activePreset === pid;
              return (
                <button
                  key={pid}
                  disabled={busy}
                  onClick={() => handleSwitchPreset(pid)}
                  style={{
                    border: "none",
                    borderRadius: 6,
                    padding: "5px 10px",
                    fontSize: "0.77rem",
                    fontWeight: selected ? 600 : 500,
                    cursor: "pointer",
                    background: selected ? "#ffffff" : "transparent",
                    color: selected ? "var(--text)" : "var(--text-muted)",
                    boxShadow: selected ? "0 1px 2px rgba(15,23,42,0.06)" : "none",
                  }}
                >
                  {PRESET_META[pid].label}
                </button>
              );
            })}
          </div>

          {!isCustom && (
            <button
              className={`btn ${isStreaming ? "btn-primary" : ""}`}
              disabled={busy}
              onClick={() => setIsStreaming((v) => !v)}
            >
              {isStreaming ? (
                <>
                  <Pause size={13} /> Pause Stream
                </>
              ) : (
                <>
                  <Play size={13} /> Live Stream
                </>
              )}
            </button>
          )}
          <button className="btn btn-danger" disabled={busy} onClick={() => handleScenario("bad_deploy", 45)}>
            {presetUi.fault1}
          </button>
          <button className="btn" disabled={busy} onClick={() => handleScenario("traffic_surge", 40)}>
            {presetUi.fault2}
          </button>
          <button className="btn" disabled={busy} onClick={() => handleScenario("healthy_baseline")}>
            <RotateCcw size={13} /> Reset Healthy
          </button>
          <button className="btn" disabled={busy} onClick={() => setCsvOpen(true)}>
            <Upload size={13} /> Upload CSV
          </button>

          <div style={{ position: "relative" }}>
            <button
              className="btn"
              disabled={busy}
              onClick={() => setExportOpen((v) => !v)}
            >
              <Download size={13} /> Export RCA
            </button>
            {exportOpen && (
              <div
                style={{
                  position: "absolute",
                  right: 0,
                  top: "calc(100% + 6px)",
                  background: "var(--bg-card)",
                  border: "1px solid var(--border-strong)",
                  borderRadius: 10,
                  boxShadow: "0 10px 25px rgba(15, 23, 42, 0.12)",
                  padding: 6,
                  minWidth: 185,
                  zIndex: 30,
                  display: "flex",
                  flexDirection: "column",
                  gap: 3,
                }}
              >
                <a
                  href="/api/export-rca?format=markdown"
                  download
                  onClick={() => setExportOpen(false)}
                  style={{
                    padding: "7px 10px",
                    borderRadius: 6,
                    fontSize: "0.8rem",
                    color: "var(--text)",
                    textDecoration: "none",
                  }}
                >
                  Markdown Report (.md)
                </a>
                <a
                  href="/api/export-rca?format=json"
                  download
                  onClick={() => setExportOpen(false)}
                  style={{
                    padding: "7px 10px",
                    borderRadius: 6,
                    fontSize: "0.8rem",
                    color: "var(--text)",
                    textDecoration: "none",
                  }}
                >
                  Structured JSON (.json)
                </a>
              </div>
            )}
          </div>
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
          earlyWarnings={graph?.early_warnings || []}
          onApplyFix={() => handleScenario("apply_recommended_fix", 30)}
          busy={busy}
        />
      )}

      {/* Closed-Loop Fix Verification Scorecard */}
      {verification && <VerificationScorecard scorecard={verification} />}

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
            <div className="metric-label">
              {isCustom
                ? "Loaded Dataset Rows"
                : activePreset === "smart_manufacturing"
                  ? "Machine Temperature"
                  : activePreset === "ecommerce_ops"
                    ? "Checkout Wait Time"
                    : "Average Slowest Wait Time"}
            </div>
            <div className="metric-value mono">
              {isCustom
                ? telemetry.total_steps
                : activePreset === "smart_manufacturing"
                  ? `${Number(latestRow.machine_temp_c ?? 0).toFixed(1)}°C`
                  : activePreset === "ecommerce_ops"
                    ? `${Math.round(Number(latestRow.checkout_latency_ms ?? 0))} ms`
                    : `${Math.round(p99Ms)} ms`}
            </div>
            <div className="metric-hint">
              {isCustom
                ? telemetry.scenario_name
                : activePreset === "smart_manufacturing"
                  ? "Overheating accelerates above 75°C"
                  : "Under 250 ms feels instant to users"}
            </div>
          </div>

          <div className="metric-tile">
            <div className="metric-label">
              {isCustom
                ? "Discovered Causal Links"
                : activePreset === "smart_manufacturing"
                  ? "Coolant Pressure"
                  : activePreset === "ecommerce_ops"
                    ? "Checkout DB Servers"
                    : "Database Workload"}
            </div>
            <div className="metric-value mono">
              {isCustom
                ? `${graph?.edges.length ?? 0} edges`
                : activePreset === "smart_manufacturing"
                  ? `${Number(latestRow.coolant_pressure_bar ?? 0).toFixed(0)} bar`
                  : activePreset === "ecommerce_ops"
                    ? `${Number(latestRow.db_read_replicas ?? 0).toFixed(1)} nodes`
                    : `${dbSat.toFixed(0)}%`}
            </div>
            <div className="metric-hint">
              {isCustom
                ? "Auto-discovered from uploaded CSV"
                : activePreset === "smart_manufacturing"
                  ? "Healthy cooling pressure: ~75–95 bar"
                  : activePreset === "ecommerce_ops"
                    ? "Active read replicas serving checkout"
                    : "Slowdowns accelerate above ~65% full"}
            </div>
          </div>
        </section>
      )}

      {/* Primary Workspace: Map + What-If Simulator */}
      {graph && telemetry && (
        <section className="workspace-grid">
          <CausalGraphView
            graph={graph}
            highlightedPath={simulation?.activated_paths?.[0] || []}
            isStreaming={isStreaming && !isCustom}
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
      {comparison && telemetry && recommendation && (
        <section>
          <div className="tabs-bar">
            <button
              className={`tab-btn ${tab === "proof" ? "active" : ""}`}
              onClick={() => setTab("proof")}
            >
              Why Normal AI Gets Fooled
            </button>
            <button
              className={`tab-btn ${tab === "options" ? "active" : ""}`}
              onClick={() => setTab("options")}
            >
              Cost vs. Risk Options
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
          {tab === "options" && (
            <CostRiskChart
              recommendation={recommendation}
              onApplyOption={handleApplyCandidate}
              isCustom={isCustom}
              busy={busy}
            />
          )}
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
