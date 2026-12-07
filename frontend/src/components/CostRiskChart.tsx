import React from "react";
import { Check, Layers } from "lucide-react";
import type { RecommendationCandidate, RecommendationResponse } from "../types";
import { formatMetric, friendlyName } from "../plainLabels";

interface Props {
  recommendation: RecommendationResponse;
  onApplyOption: (candidate: RecommendationCandidate) => void;
  isCustom: boolean;
  busy: boolean;
}

export const CostRiskChart: React.FC<Props> = ({
  recommendation,
  onApplyOption,
  isCustom,
  busy,
}) => {
  const options = recommendation.pareto_options || [];
  if (recommendation.status === "healthy" || options.length === 0) {
    return (
      <div className="card">
        <h2 className="card-title">Cost vs. Crash Risk Options</h2>
        <div className="card-desc">
          System is already healthy below the {(recommendation.target_threshold * 100).toFixed(0)}% threshold. Trigger an incident (like <strong>Simulate Bad Update</strong> or <strong>Traffic Spike</strong>) to compare single and combined fixes.
        </div>
      </div>
    );
  }

  const w = 780;
  const h = 250;
  const padL = 54;
  const padR = 26;
  const padT = 22;
  const padB = 38;

  const maxCost = Math.max(40, ...options.map((o) => o.operational_cost)) * 1.12;
  const maxRisk = Math.max(
    recommendation.current_failure_prob * 100,
    ...options.map((o) => o.predicted_failure_prob * 100),
    30
  ) * 1.08;

  const mapX = (cost: number) => padL + (cost / maxCost) * (w - padL - padR);
  const mapY = (riskPct: number) => h - padB - (riskPct / maxRisk) * (h - padT - padB);
  const safeY = mapY(recommendation.target_threshold * 100);

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12, marginBottom: 14, flexWrap: "wrap" }}>
        <div>
          <h2 className="card-title" style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Layers size={16} color="#2563eb" />
            Single &amp; Combined Fixes — Cost vs. Risk Trade-Off
          </h2>
          <div className="card-desc">
            Bottom-left options give the lowest crash risk for the smallest operational change.
          </div>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <span className="pill pill-green">Single Fix</span>
          <span className="pill pill-blue">Combined 2-Knob Fix</span>
          <span className="pill pill-warn">Ineffective Trap</span>
        </div>
      </div>

      {/* SVG Trade-off Chart */}
      <div style={{ background: "#fafbfc", border: "1px solid var(--border)", borderRadius: 10, padding: "8px 6px", marginBottom: 16 }}>
        <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }}>
          {/* Safe SLA line */}
          <line x1={padL} x2={w - padR} y1={safeY} y2={safeY} stroke="#059669" strokeWidth="1.2" strokeDasharray="5 4" />
          <text x={w - padR - 115} y={safeY - 5} fill="#059669" fontSize="9.5" fontWeight="600">
            Safe Goal (&le; {(recommendation.target_threshold * 100).toFixed(0)}%)
          </text>

          {/* Axes */}
          <line x1={padL} x2={padL} y1={padT} y2={h - padB} stroke="#cbd5e1" />
          <line x1={padL} x2={w - padR} y1={h - padB} y2={h - padB} stroke="#cbd5e1" />

          <text x={padL} y={h - 10} fill="#64748b" fontSize="10">
            Lower Effort / Cost &rarr; Higher Operational Cost
          </text>
          <text x={10} y={padT + 10} fill="#64748b" fontSize="10">
            Risk %
          </text>

          {options.map((opt, idx) => {
            const cx = mapX(opt.operational_cost);
            const cy = mapY(opt.predicted_failure_prob * 100);
            const isTrap = !opt.feasible && opt.failure_reduction_pts < 4;
            const fill = isTrap ? "#d97706" : opt.is_joint ? "#2563eb" : "#059669";
            const isBest = recommendation.best_intervention?.lever === opt.lever;
            const shortName = opt.is_joint
              ? opt.actions.map((a) => friendlyName(a.lever, a.label)).join(" + ")
              : friendlyName(opt.lever, opt.label);

            return (
              <g key={`${opt.lever}-${idx}`}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={isBest ? 8 : 6.5}
                  fill={fill}
                  fillOpacity={0.9}
                  stroke={isBest ? "#0f172a" : "#ffffff"}
                  strokeWidth={isBest ? 2 : 1.5}
                />
                <text
                  x={cx + 10}
                  y={cy + (idx % 2 === 0 ? -4 : 11)}
                  fill="#0f172a"
                  fontSize="9.5"
                  fontWeight={isBest ? "700" : "500"}
                >
                  {shortName.length > 26 ? `${shortName.slice(0, 25)}…` : shortName} (
                  {(opt.predicted_failure_prob * 100).toFixed(0)}%)
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Options Table */}
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        {options.map((opt) => {
          const isBest = recommendation.best_intervention?.lever === opt.lever;
          const isTrap = !opt.feasible && opt.failure_reduction_pts < 4;
          const actionSummary =
            opt.actions && opt.actions.length > 0
              ? opt.actions
                  .map(
                    (a) =>
                      `${friendlyName(a.lever, a.label)}: ${formatMetric(a.current_value, a.unit)} → ${formatMetric(a.recommended_value, a.unit)}`
                  )
                  .join("  +  ")
              : `${friendlyName(opt.lever, opt.label)}: ${formatMetric(opt.current_value, opt.unit)} → ${formatMetric(opt.recommended_value, opt.unit)}`;

          return (
            <div
              key={opt.lever}
              style={{
                padding: "11px 14px",
                borderRadius: 10,
                border: isBest ? "1.5px solid var(--success)" : "1px solid var(--border)",
                background: isBest ? "#f0fdf4" : "#ffffff",
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 12,
              }}
            >
              <div>
                <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                  <strong style={{ fontSize: "0.85rem" }}>{actionSummary}</strong>
                  {isBest && <span className="pill pill-green">Smallest Safe Fix</span>}
                  {opt.is_joint && <span className="pill pill-blue">Combined Fix</span>}
                  {isTrap && <span className="pill pill-warn">Ineffective Trap</span>}
                </div>
                <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: 2 }}>
                  Predicted Crash Risk:{" "}
                  <strong className="mono">{(opt.predicted_failure_prob * 100).toFixed(1)}%</strong>{" "}
                  ({opt.failure_reduction_pts >= 0 ? `-${opt.failure_reduction_pts.toFixed(1)}` : `+${Math.abs(opt.failure_reduction_pts).toFixed(1)}`} pts) · Operational Cost:{" "}
                  <strong className="mono">{opt.operational_cost.toFixed(1)}</strong>
                </div>
              </div>

              {!isCustom && !isTrap && (
                <button
                  className={`btn ${isBest ? "btn-success" : ""}`}
                  disabled={busy}
                  onClick={() => onApplyOption(opt)}
                  style={{ padding: "6px 12px", fontSize: "0.78rem" }}
                >
                  <Check size={13} /> Apply Option
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
