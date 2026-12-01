import React, { useMemo, useState } from "react";
import type { TelemetryResponse } from "../types";
import { friendlyName } from "../plainLabels";

interface Props {
  telemetry: TelemetryResponse;
}

const DEFAULT_CHANNELS = [
  "failure_probability",
  "db_pool_saturation",
  "cache_hit_rate",
  "retry_storm_rate",
];

const COLORS = ["#dc2626", "#2563eb", "#059669", "#d97706"];

export const TelemetryStream: React.FC<Props> = ({ telemetry }) => {
  const availableVars = telemetry.variables.filter((v) => v.id !== "deploy_bad_release");
  const initialSelected = useMemo(() => {
    const ids = availableVars.map((v) => v.id);
    const matches = DEFAULT_CHANNELS.filter((c) => ids.includes(c));
    return matches.length >= 2 ? matches : ids.slice(0, 3);
  }, [telemetry.scenario_name]);

  const [selected, setSelected] = useState<string[]>(initialSelected);
  const activeChannels = selected.filter((s) => availableVars.some((v) => v.id === s));
  const channelsToPlot = activeChannels.length > 0 ? activeChannels : availableVars.slice(0, 3).map((v) => v.id);

  const toggleChannel = (id: string) => {
    setSelected((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((x) => x !== id)
          : prev
        : [...prev.slice(-3), id]
    );
  };

  const rows = telemetry.records.slice(-80);
  const w = 880;
  const h = 230;
  const padL = 24;
  const padR = 16;
  const padT = 20;
  const padB = 26;

  const seriesPaths = useMemo(() => {
    if (rows.length < 2) return [];
    return channelsToPlot.map((col, idx) => {
      const vals = rows.map((r) => Number(r[col] ?? 0));
      const minV = Math.min(...vals);
      const maxV = Math.max(...vals);
      const span = Math.max(maxV - minV, 1e-6);

      const pts = vals
        .map((v, i) => {
          const x = padL + (i / (rows.length - 1)) * (w - padL - padR);
          const norm = (v - minV) / span;
          const y = h - padB - norm * (h - padT - padB);
          return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
        })
        .join(" ");

      const spec = telemetry.variables.find((v) => v.id === col);
      return {
        id: col,
        label: friendlyName(col, spec?.label || col),
        color: COLORS[idx % COLORS.length],
        path: pts,
      };
    });
  }, [rows, channelsToPlot, telemetry.variables]);

  const minStep = Number(rows[0]?.step ?? 0);
  const maxStep = Number(rows[rows.length - 1]?.step ?? 1);
  const visibleEvents = telemetry.events.filter(
    (e) => e.step >= minStep && e.step <= maxStep
  );

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 10, marginBottom: 12, flexWrap: "wrap" }}>
        <div>
          <h2 className="card-title">Live System Timeline</h2>
          <div className="card-desc">
            Watch metrics change before and after updates, traffic spikes, and fixes.
          </div>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {availableVars.slice(0, 7).map((v) => {
            const idx = channelsToPlot.indexOf(v.id);
            const active = idx >= 0;
            const color = active ? COLORS[idx % COLORS.length] : "#94a3b8";
            return (
              <button
                key={v.id}
                onClick={() => toggleChannel(v.id)}
                className="btn"
                style={{
                  padding: "4px 10px",
                  fontSize: "0.75rem",
                  borderColor: active ? color : "var(--border)",
                  background: active ? "#ffffff" : "var(--bg-canvas)",
                }}
              >
                <span style={{ width: 7, height: 7, borderRadius: "50%", background: color }} />
                {friendlyName(v.id, v.label)}
              </button>
            );
          })}
        </div>
      </div>

      <div style={{ background: "#fafbfc", border: "1px solid var(--border)", borderRadius: 10, padding: "8px 6px" }}>
        <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }}>
          {[0.25, 0.5, 0.75].map((g) => {
            const y = padT + g * (h - padT - padB);
            return (
              <line key={g} x1={padL} x2={w - padR} y1={y} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
            );
          })}

          {visibleEvents.map((ev, i) => {
            const frac = (ev.step - minStep) / Math.max(1, maxStep - minStep);
            const x = padL + frac * (w - padL - padR);
            const isFix = ev.event_type === "remediation_applied" || ev.event_type === "rollback";
            const col = isFix ? "#059669" : "#d97706";
            return (
              <g key={`${ev.step}-${i}`}>
                <line x1={x} x2={x} y1={padT} y2={h - padB} stroke={col} strokeWidth="1.4" strokeDasharray="4 3" />
                <text x={x + 4} y={padT + 9} fill={col} fontSize="9.5" fontWeight="600">
                  {ev.event_type.replace(/_/g, " ")}
                </text>
              </g>
            );
          })}

          {seriesPaths.map((s) => (
            <path key={s.id} d={s.path} fill="none" stroke={s.color} strokeWidth="2.2" strokeLinejoin="round" />
          ))}

          <text x={padL} y={h - 6} fill="#64748b" fontSize="9.5" fontFamily="monospace">
            {String(rows[0]?.timestamp || "Start")}
          </text>
          <text x={w - padR - 46} y={h - 6} fill="#64748b" fontSize="9.5" fontFamily="monospace">
            {String(rows[rows.length - 1]?.timestamp || "Now")}
          </text>
        </svg>
      </div>

      {telemetry.events.length > 0 && (
        <div style={{ marginTop: 12, display: "flex", flexWrap: "wrap", gap: 8 }}>
          {telemetry.events.slice(-3).reverse().map((ev, i) => (
            <div
              key={`${ev.step}-${i}`}
              style={{
                padding: "6px 10px",
                borderRadius: 8,
                background: "var(--bg-subtle)",
                fontSize: "0.76rem",
                color: "var(--text-secondary)",
              }}
            >
              <strong className="mono" style={{ color: "var(--text)" }}>{ev.timestamp}</strong> — {ev.description}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
