import React from "react";
import type { BaselineComparisonResponse } from "../types";
import { friendlyMeaning, friendlyName } from "../plainLabels";

interface Props {
  comparison: BaselineComparisonResponse;
  technicalMode?: boolean;
}

export const CorrelationVsCausal: React.FC<Props> = ({
  comparison,
  technicalMode = false,
}) => {
  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12, marginBottom: 14, flexWrap: "wrap" }}>
        <div>
          <h2 className="card-title">
            {technicalMode
              ? "Statistical Diagnostics: Predictive ML vs. Causal do()-Calculus"
              : "Why Normal AI Gets Fooled vs. What CausalTwin Proves"}
          </h2>
          <div className="card-desc">
            {technicalMode
              ? `Random Forest baseline R² = ${comparison.rf_r2_score.toFixed(2)} contrasted against Average Treatment Effect (ATE) of a 15% do()-shift.`
              : "Standard AI blames whatever spikes alongside a crash. CausalTwin tests which changes actually prevent the crash."}
          </div>
        </div>
      </div>

      {!technicalMode ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {comparison.items.slice(0, 7).map((item) => {
            const naivePct = Math.min(100, Math.round(Math.abs(item.pearson_corr) * 100));
            const causalPts = Math.max(0, Math.round(item.causal_ate_10pct * 100));

            return (
              <div
                key={item.variable}
                style={{
                  padding: "12px 14px",
                  borderRadius: 10,
                  border: "1px solid var(--border)",
                  background: item.is_spurious_trap ? "#fffdf7" : "#ffffff",
                  display: "grid",
                  gridTemplateColumns: "1.3fr 1fr 1fr auto",
                  gap: 14,
                  alignItems: "center",
                }}
              >
                <div>
                  <div style={{ fontWeight: 600, fontSize: "0.86rem" }}>
                    {friendlyName(item.variable, item.label)}
                  </div>
                  <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                    {friendlyMeaning(item.variable)}
                  </div>
                </div>

                <div>
                  <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginBottom: 4 }}>
                    Normal AI Alarm Level: <strong className="mono">{naivePct}%</strong>
                  </div>
                  <div style={{ height: 6, borderRadius: 99, background: "var(--bg-subtle)", overflow: "hidden" }}>
                    <div
                      style={{
                        width: `${naivePct}%`,
                        height: "100%",
                        background: item.is_spurious_trap ? "#d97706" : "#64748b",
                      }}
                    />
                  </div>
                </div>

                <div>
                  <div style={{ fontSize: "0.72rem", color: "var(--text-muted)", marginBottom: 4 }}>
                    Real Fix Power: <strong className="mono">{causalPts} pts</strong>
                  </div>
                  <div style={{ height: 6, borderRadius: 99, background: "var(--bg-subtle)", overflow: "hidden" }}>
                    <div
                      style={{
                        width: `${Math.min(100, causalPts * 2.2)}%`,
                        height: "100%",
                        background: causalPts >= 3 ? "#059669" : "#cbd5e1",
                      }}
                    />
                  </div>
                </div>

                <div>
                  {item.is_spurious_trap ? (
                    <span className="pill pill-warn">False Alarm</span>
                  ) : causalPts >= 3 ? (
                    <span className="pill pill-green">Real Lever</span>
                  ) : item.role === "exogenous" ? (
                    <span className="pill pill-neutral">Outside Traffic</span>
                  ) : (
                    <span className="pill pill-neutral">Minor Effect</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div style={{ overflowX: "auto" }}>
          <table className="clean-table">
            <thead>
              <tr>
                <th>Variable</th>
                <th>Naive Rank</th>
                <th>Pearson r</th>
                <th>RF Imp.</th>
                <th>do() ATE (15% shift)</th>
                <th>Causal Rank</th>
                <th>Diagnosis</th>
              </tr>
            </thead>
            <tbody>
              {comparison.items.map((item) => {
                const atePts = item.causal_ate_10pct * 100;
                return (
                  <tr key={item.variable}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{friendlyName(item.variable, item.label)}</div>
                      <div className="mono" style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}>
                        {item.variable}
                      </div>
                    </td>
                    <td className="mono">#{item.naive_rank}</td>
                    <td className="mono">{item.pearson_corr.toFixed(3)}</td>
                    <td className="mono">{(item.rf_importance * 100).toFixed(1)}%</td>
                    <td className="mono" style={{ fontWeight: 600, color: atePts >= 2.5 ? "var(--success)" : "var(--text-muted)" }}>
                      {atePts >= 0 ? `-${atePts.toFixed(1)} pts` : `+${Math.abs(atePts).toFixed(1)} pts`}
                    </td>
                    <td className="mono">#{item.causal_rank}</td>
                    <td style={{ fontSize: "0.76rem", color: "var(--text-secondary)" }}>{item.diagnosis}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
