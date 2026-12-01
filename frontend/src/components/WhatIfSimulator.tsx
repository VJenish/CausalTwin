import React, { useEffect, useState } from "react";
import { RotateCcw } from "lucide-react";
import type { SimulationResponse, VariableSpec } from "../types";
import { formatMetric, friendlyMeaning, friendlyName } from "../plainLabels";

interface Props {
  variables: VariableSpec[];
  currentState: Record<string, number>;
  simulation: SimulationResponse | null;
  onSimulate: (interventions: Record<string, number>) => void;
  simLoading: boolean;
}

export const WhatIfSimulator: React.FC<Props> = ({
  variables,
  currentState,
  simulation,
  onSimulate,
  simLoading,
}) => {
  const actionableVars = variables.filter((v) => v.actionable);
  const [sliderValues, setSliderValues] = useState<Record<string, number>>({});

  useEffect(() => {
    const next: Record<string, number> = {};
    actionableVars.forEach((v) => {
      next[v.id] = Number(currentState[v.id] ?? v.min_bound);
    });
    setSliderValues(next);
  }, [JSON.stringify(currentState), variables]);

  const handleSliderChange = (id: string, val: number) => {
    const next = { ...sliderValues, [id]: val };
    setSliderValues(next);

    const overrides: Record<string, number> = {};
    actionableVars.forEach((v) => {
      const cur = Number(currentState[v.id] ?? v.min_bound);
      const vVal = next[v.id] ?? cur;
      if (Math.abs(vVal - cur) > Math.max(0.05, Math.abs(cur) * 0.01)) {
        overrides[v.id] = vVal;
      }
    });
    onSimulate(overrides);
  };

  const handleReset = () => {
    const next: Record<string, number> = {};
    actionableVars.forEach((v) => {
      next[v.id] = Number(currentState[v.id] ?? v.min_bound);
    });
    setSliderValues(next);
    onSimulate({});
  };

  const baseFail = (simulation?.baseline_target ?? Number(currentState.failure_probability ?? 0)) * 100;
  const cfFail = (simulation?.counterfactual_target ?? Number(currentState.failure_probability ?? 0)) * 100;
  const deltaPts = simulation?.target_reduction_pct_points ?? 0;

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10, marginBottom: 14 }}>
        <div>
          <h2 className="card-title">Test a &ldquo;What-If&rdquo; Change</h2>
          <div className="card-desc">
            Move any control below to preview what happens before touching the real system.
          </div>
        </div>
        <button className="btn" onClick={handleReset} style={{ padding: "5px 10px", fontSize: "0.76rem" }}>
          <RotateCcw size={13} /> Reset
        </button>
      </div>

      {/* Clear Outcome Strip */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "12px 14px",
          borderRadius: 10,
          background: "var(--bg-subtle)",
          marginBottom: 14,
        }}
      >
        <div>
          <div style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>Current Crash Risk</div>
          <div className="mono" style={{ fontSize: "1.3rem", fontWeight: 700 }}>
            {baseFail.toFixed(0)}%
          </div>
        </div>

        <div style={{ textAlign: "center" }}>
          <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
            {simLoading ? "Calculating…" : "Effect"}
          </div>
          <div
            className="mono"
            style={{
              fontSize: "0.84rem",
              fontWeight: 700,
              color: deltaPts > 4 ? "var(--success)" : deltaPts < -2 ? "var(--danger)" : "var(--text-muted)",
            }}
          >
            {deltaPts > 0.5 ? `${deltaPts.toFixed(0)} pts safer` : deltaPts < -0.5 ? `${Math.abs(deltaPts).toFixed(0)} pts worse` : "No change"}
          </div>
        </div>

        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>Predicted Risk</div>
          <div
            className="mono"
            style={{
              fontSize: "1.3rem",
              fontWeight: 700,
              color: cfFail <= 15 ? "var(--success)" : cfFail <= 40 ? "var(--warn)" : "var(--danger)",
            }}
          >
            {cfFail.toFixed(0)}%
          </div>
        </div>
      </div>

      {/* Clean Vertical List of Sliders */}
      <div style={{ display: "flex", flexDirection: "column", gap: 10, maxHeight: 380, overflowY: "auto" }}>
        {actionableVars.map((v) => {
          const cur = Number(currentState[v.id] ?? v.min_bound);
          const val = sliderValues[v.id] ?? cur;
          const isTrap = v.role === "symptom_trap";
          const isBinary = v.min_bound === 0 && v.max_bound === 1 && v.role === "event";
          const step = isBinary ? 1 : Number(((v.max_bound - v.min_bound) / 40).toFixed(2));
          const title = friendlyName(v.id, v.label);

          return (
            <div key={v.id} className={`slider-item ${isTrap ? "trap" : ""}`}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontWeight: 600, fontSize: "0.83rem" }}>{title}</span>
                {isTrap ? (
                  <span className="pill pill-warn">Side-Effect Only</span>
                ) : (
                  <span className="pill pill-blue">Real Control</span>
                )}
              </div>
              <div style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: 2 }}>
                {friendlyMeaning(v.id)}
              </div>

              <input
                type="range"
                min={v.min_bound}
                max={v.max_bound}
                step={step}
                value={val}
                onChange={(e) => handleSliderChange(v.id, parseFloat(e.target.value))}
              />

              <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.74rem", color: "var(--text-secondary)" }}>
                <span>Now: <strong className="mono">{formatMetric(cur, v.unit)}</strong></span>
                <span>Testing: <strong className="mono" style={{ color: "var(--accent)" }}>{formatMetric(val, v.unit)}</strong></span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
