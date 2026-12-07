import React from "react";
import { CheckCircle2, Target } from "lucide-react";
import type { VerificationScorecardResponse } from "../types";
import { formatMetric, friendlyName } from "../plainLabels";

interface Props {
  scorecard: VerificationScorecardResponse;
}

export const VerificationScorecard: React.FC<Props> = ({ scorecard }) => {
  if (scorecard.total_verifications === 0 || !scorecard.latest) {
    return null;
  }

  const latest = scorecard.latest;
  const prePct = latest.pre_failure_prob * 100;
  const predPct = latest.predicted_post_failure_prob * 100;
  const actualPct = latest.actual_post_failure_prob * 100;

  return (
    <section
      className="card"
      style={{
        marginBottom: 20,
        borderLeft: "4px solid var(--accent)",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
          gap: 14,
          flexWrap: "wrap",
          marginBottom: 14,
        }}
      >
        <div>
          <h2 className="card-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Target size={16} color="#2563eb" />
            Closed-Loop Proof: Predicted vs. Actual Outcome
          </h2>
          <div className="card-desc">
            After applying{" "}
            <strong>
              {friendlyName(latest.lever, latest.label)} (
              {formatMetric(latest.from_value, latest.unit)} →{" "}
              {formatMetric(latest.to_value, latest.unit)})
            </strong>
            , CausalTwin measured the real post-fix recovery.
          </div>
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <span className="pill pill-blue mono">
            Session MAE: {scorecard.mean_abs_error_pts.toFixed(1)} pts
          </span>
          <span className="pill pill-green mono">
            CI Calibration: {Math.round(scorecard.ci_calibration_rate * 100)}%
          </span>
        </div>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))",
          gap: 12,
        }}
      >
        <div style={{ padding: "12px 14px", borderRadius: 10, background: "var(--bg-canvas)", border: "1px solid var(--border)" }}>
          <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>Before Fix</div>
          <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700, color: "var(--danger)", marginTop: 2 }}>
            {prePct.toFixed(1)}%
          </div>
          <div style={{ fontSize: "0.73rem", color: "var(--text-secondary)" }}>Observed risk</div>
        </div>

        <div style={{ padding: "12px 14px", borderRadius: 10, background: "var(--bg-canvas)", border: "1px solid var(--border)" }}>
          <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>CausalTwin Predicted</div>
          <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700, color: "var(--accent)", marginTop: 2 }}>
            {predPct.toFixed(1)}%
          </div>
          <div className="mono" style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>
            90% CI [{(latest.ci_low * 100).toFixed(1)}%, {(latest.ci_high * 100).toFixed(1)}%]
          </div>
        </div>

        <div style={{ padding: "12px 14px", borderRadius: 10, background: "var(--bg-canvas)", border: "1px solid var(--border)" }}>
          <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>Actual Measured</div>
          <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700, color: "var(--success)", marginTop: 2 }}>
            {actualPct.toFixed(1)}%
          </div>
          <div style={{ fontSize: "0.73rem", color: "var(--text-secondary)" }}>
            Real drop: -{latest.actual_reduction_pts.toFixed(1)} pts
          </div>
        </div>

        <div style={{ padding: "12px 14px", borderRadius: 10, background: "var(--bg-canvas)", border: "1px solid var(--border)" }}>
          <div style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>Prediction Error</div>
          <div className="mono" style={{ fontSize: "1.35rem", fontWeight: 700, marginTop: 2 }}>
            {latest.abs_error_pts.toFixed(1)} pts
          </div>
          <div style={{ fontSize: "0.73rem", color: latest.within_ci ? "var(--success)" : "var(--warn)", display: "flex", alignItems: "center", gap: 4 }}>
            <CheckCircle2 size={12} />
            {latest.within_ci ? "Within 90% CI" : `Verdict: ${latest.verdict}`}
          </div>
        </div>
      </div>

      {scorecard.records.length > 1 && (
        <div style={{ marginTop: 12, overflowX: "auto" }}>
          <table className="clean-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Action Applied</th>
                <th>Before</th>
                <th>Predicted</th>
                <th>Actual</th>
                <th>Error</th>
              </tr>
            </thead>
            <tbody>
              {scorecard.records.slice(0, 5).map((r) => (
                <tr key={r.id}>
                  <td className="mono">#{r.id}</td>
                  <td>
                    {friendlyName(r.lever, r.label)} ({formatMetric(r.from_value, r.unit)} →{" "}
                    {formatMetric(r.to_value, r.unit)})
                  </td>
                  <td className="mono">{(r.pre_failure_prob * 100).toFixed(1)}%</td>
                  <td className="mono">{(r.predicted_post_failure_prob * 100).toFixed(1)}%</td>
                  <td className="mono" style={{ color: "var(--success)", fontWeight: 600 }}>
                    {(r.actual_post_failure_prob * 100).toFixed(1)}%
                  </td>
                  <td className="mono">{r.abs_error_pts.toFixed(1)} pts</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
