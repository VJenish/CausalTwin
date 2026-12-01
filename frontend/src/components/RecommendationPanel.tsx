import React from "react";
import { CheckCircle2, AlertTriangle, ArrowRight } from "lucide-react";
import type { RecommendationResponse } from "../types";
import { formatMetric, friendlyName } from "../plainLabels";

interface Props {
  recommendation: RecommendationResponse;
  onApplyFix: () => void;
  busy: boolean;
}

export const RecommendationPanel: React.FC<Props> = ({
  recommendation,
  onApplyFix,
  busy,
}) => {
  const isHealthy = recommendation.status === "healthy";
  const best = recommendation.best_intervention;
  const ce = recommendation.symptom_counterexample;
  const riskNow = recommendation.current_failure_prob * 100;

  return (
    <section className={`hero-card ${isHealthy ? "" : "alert"}`}>
      <div style={{ flex: "1 1 520px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6, flexWrap: "wrap" }}>
          {isHealthy ? (
            <CheckCircle2 size={18} color="#059669" />
          ) : (
            <AlertTriangle size={18} color="#dc2626" />
          )}
          <span style={{ fontWeight: 700, fontSize: "1.02rem" }}>
            {isHealthy
              ? "System is healthy — no action needed"
              : `Problem detected — ${riskNow.toFixed(0)}% chance of user failures`}
          </span>
          <span className="pill pill-neutral mono">
            {Math.round(recommendation.confidence_score * 100)}% confident
          </span>
        </div>

        {isHealthy ? (
          <p style={{ margin: 0, fontSize: "0.86rem", color: "var(--text-secondary)", lineHeight: 1.5 }}>
            Everything is running smoothly below the 15% safety threshold. Use the buttons above to simulate a bad app update or traffic spike and watch CausalTwin find the root cause.
          </p>
        ) : best ? (
          <div style={{ fontSize: "0.87rem", color: "var(--text-secondary)", lineHeight: 1.55 }}>
            <div>
              <strong style={{ color: "var(--text)" }}>Smallest recommended fix:</strong>{" "}
              {best.lever === "deploy_bad_release"
                ? `Turn off ${friendlyName(best.lever, best.label)} (roll back the buggy update)`
                : `Change ${friendlyName(best.lever, best.label)} from ${formatMetric(best.current_value, best.unit)} to ${formatMetric(best.recommended_value, best.unit)}`}
              . That cuts crash risk from{" "}
              <strong style={{ color: "var(--danger)" }}>{riskNow.toFixed(0)}%</strong> down to{" "}
              <strong style={{ color: "var(--success)" }}>
                {(best.predicted_failure_prob * 100).toFixed(0)}%
              </strong>.
            </div>
            {ce && (
              <div style={{ marginTop: 4, color: "var(--warn)", fontSize: "0.81rem" }}>
                <strong>Why not fix {friendlyName(ce.lever, ce.label)}?</strong> It only looks correlated because it reacts when things slow down—changing it cuts crash risk by just{" "}
                <span className="mono">{Math.abs(ce.failure_reduction_pts).toFixed(0)}%</span>.
              </div>
            )}
          </div>
        ) : null}
      </div>

      {!isHealthy && best && (
        <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap" }}>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>Predicted Result</div>
            <div className="mono" style={{ fontSize: "1.05rem", fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ color: "var(--danger)" }}>{riskNow.toFixed(0)}%</span>
              <ArrowRight size={14} color="#64748b" />
              <span style={{ color: "var(--success)" }}>{(best.predicted_failure_prob * 100).toFixed(0)}%</span>
            </div>
          </div>

          <button
            className="btn btn-success"
            onClick={onApplyFix}
            disabled={busy}
            style={{ padding: "10px 16px", fontSize: "0.85rem", fontWeight: 600 }}
          >
            Apply Recommended Fix
          </button>
        </div>
      )}
    </section>
  );
};
