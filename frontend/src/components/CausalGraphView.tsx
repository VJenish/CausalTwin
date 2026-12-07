import React, { useMemo, useState } from "react";
import type { CausalEdge, CausalGraphResponse, CausalNode } from "../types";
import { formatMetric, friendlyMeaning, friendlyName } from "../plainLabels";

interface Props {
  graph: CausalGraphResponse;
  highlightedPath?: string[];
  isStreaming?: boolean;
}

const ROLE_STYLE: Record<
  string,
  { stroke: string; fill: string; badge: string; label: string }
> = {
  exogenous: { stroke: "#94a3b8", fill: "#f8fafc", badge: "#64748b", label: "External" },
  event: { stroke: "#d97706", fill: "#fffbeb", badge: "#b45309", label: "Change / Event" },
  lever: { stroke: "#2563eb", fill: "#eff6ff", badge: "#1d4ed8", label: "Fixable Control" },
  mediator: { stroke: "#64748b", fill: "#ffffff", badge: "#475569", label: "System Step" },
  symptom_trap: { stroke: "#d97706", fill: "#fffbeb", badge: "#b45309", label: "Side-Effect Only" },
  target: { stroke: "#dc2626", fill: "#fef2f2", badge: "#b91c1c", label: "Outcome" },
};

export const CausalGraphView: React.FC<Props> = ({
  graph,
  highlightedPath = [],
  isStreaming = false,
}) => {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<CausalEdge | null>(null);

  const layout = useMemo(() => {
    const nodes = graph.nodes;
    const edges = graph.edges;
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const depth = new Map<string, number>();

    const incoming = new Map<string, string[]>();
    nodes.forEach((n) => incoming.set(n.id, []));
    edges.forEach((e) => {
      if (incoming.has(e.target)) incoming.get(e.target)!.push(e.source);
    });

    const getDepth = (id: string, visiting = new Set<string>()): number => {
      if (depth.has(id)) return depth.get(id)!;
      if (visiting.has(id)) return 0;
      visiting.add(id);
      const parents = incoming.get(id) || [];
      const n = byId.get(id);
      let d = 0;
      if (parents.length > 0) {
        d = 1 + Math.max(...parents.map((p) => getDepth(p, new Set(visiting))));
      } else if (n?.role === "target") {
        d = 3;
      } else if (n?.role === "symptom_trap") {
        d = 2;
      }
      depth.set(id, d);
      return d;
    };

    nodes.forEach((n) => getDepth(n.id));
    const maxDepth = Math.max(1, ...Array.from(depth.values()));
    nodes.forEach((n) => {
      if (n.role === "target") depth.set(n.id, maxDepth);
    });

    const columns = new Map<number, CausalNode[]>();
    nodes.forEach((n) => {
      const d = depth.get(n.id) ?? 0;
      if (!columns.has(d)) columns.set(d, []);
      columns.get(d)!.push(n);
    });

    const width = 880;
    const height = 430;
    const padX = 105;
    const colCount = Math.max(2, maxDepth + 1);
    const positions = new Map<string, { x: number; y: number }>();

    Array.from(columns.entries()).forEach(([colIdx, colNodes]) => {
      const x = padX + (colIdx / Math.max(1, colCount - 1)) * (width - padX * 2);
      const count = colNodes.length;
      colNodes.forEach((node, idx) => {
        const y = ((idx + 1) / (count + 1)) * (height - 24) + 12;
        positions.set(node.id, { x, y });
      });
    });

    return { positions, width, height };
  }, [graph]);

  const selectedNode = useMemo(
    () => graph.nodes.find((n) => n.id === selectedNodeId) || null,
    [graph.nodes, selectedNodeId]
  );

  const highlightPairs = useMemo(() => {
    const set = new Set<string>();
    for (let i = 0; i < highlightedPath.length - 1; i++) {
      set.add(`${highlightedPath[i]}->${highlightedPath[i + 1]}`);
    }
    return set;
  }, [highlightedPath]);

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12, marginBottom: 14, flexWrap: "wrap" }}>
        <div>
          <h2 className="card-title" style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            Cause &amp; Effect Map
            {isStreaming && (
              <span className="pill pill-green" style={{ fontSize: "0.7rem" }}>
                <span className="live-dot" /> Updating Live
              </span>
            )}
            {graph.drift_detected && (
              <span className="pill pill-red" style={{ fontSize: "0.7rem" }}>
                New Causal Drift
              </span>
            )}
          </h2>
          <div className="card-desc">
            Arrows show what actually drives what (left to right). Red dashed arrows indicate newly activated or strengthened links.
          </div>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <span className="pill pill-blue">Fixable Control</span>
          <span className="pill pill-warn">Side-Effect Only</span>
          <span className="pill pill-red">Outcome</span>
        </div>
      </div>

      <div
        style={{
          background: "#fafbfc",
          border: "1px solid var(--border)",
          borderRadius: 10,
          overflow: "hidden",
        }}
      >
        <svg
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          style={{ width: "100%", height: "auto", display: "block", minHeight: 330 }}
        >
          <defs>
            <marker id="arr-neutral" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
            </marker>
            <marker id="arr-good" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" />
            </marker>
            <marker id="arr-alert" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626" />
            </marker>
          </defs>

          {graph.edges.map((edge) => {
            const p1 = layout.positions.get(edge.source);
            const p2 = layout.positions.get(edge.target);
            if (!p1 || !p2) return null;

            const dx = p2.x - p1.x;
            const x1 = p1.x + 70;
            const x2 = p2.x - 74;
            const cx1 = x1 + (x2 - x1) * 0.45;
            const cx2 = x2 - (x2 - x1) * 0.45;
            const pathD =
              dx > 35
                ? `M ${x1} ${p1.y} C ${cx1} ${p1.y}, ${cx2} ${p2.y}, ${x2} ${p2.y}`
                : `M ${p1.x} ${p1.y + 24} Q ${(p1.x + p2.x) / 2} ${Math.max(p1.y, p2.y) + 48}, ${p2.x} ${p2.y + 24}`;

            const isDrift = edge.status === "new_drift" || edge.status === "strengthened";
            const isHighlighted = highlightPairs.has(`${edge.source}->${edge.target}`);
            const stroke = isDrift ? "#dc2626" : edge.weight < 0 ? "#059669" : "#94a3b8";
            const marker = isDrift
              ? "url(#arr-alert)"
              : edge.weight < 0
                ? "url(#arr-good)"
                : "url(#arr-neutral)";
            const isSelected =
              selectedEdge?.source === edge.source && selectedEdge?.target === edge.target;

            return (
              <g
                key={`${edge.source}->${edge.target}`}
                style={{ cursor: "pointer" }}
                onClick={() => {
                  setSelectedEdge(edge);
                  setSelectedNodeId(null);
                }}
              >
                <path
                  d={pathD}
                  fill="none"
                  className={isDrift ? "drift-edge" : undefined}
                  stroke={isHighlighted ? "#2563eb" : stroke}
                  strokeOpacity={isSelected || isHighlighted || isDrift ? 1 : 0.65}
                  strokeWidth={isSelected || isHighlighted ? 3 : isDrift ? 2.4 : 1.3 + edge.normalized_strength * 1.6}
                  strokeDasharray={isDrift ? "5 4" : undefined}
                  markerEnd={marker}
                />
              </g>
            );
          })}

          {graph.nodes.map((node) => {
            const pos = layout.positions.get(node.id);
            if (!pos) return null;
            const st = ROLE_STYLE[node.role] || ROLE_STYLE.mediator;
            const isSel = selectedNodeId === node.id;
            const inPath = highlightedPath.includes(node.id);
            const title = friendlyName(node.id, node.label);

            return (
              <g
                key={node.id}
                transform={`translate(${pos.x - 70}, ${pos.y - 25})`}
                style={{ cursor: "pointer" }}
                onClick={() => {
                  setSelectedNodeId(node.id);
                  setSelectedEdge(null);
                }}
              >
                <rect
                  width="140"
                  height="50"
                  rx="9"
                  fill={st.fill}
                  stroke={isSel || inPath ? "#0f172a" : st.stroke}
                  strokeWidth={isSel || inPath ? 2.2 : 1.2}
                />
                <text x="10" y="14" fill={st.badge} fontSize="8" fontWeight="700" letterSpacing="0.04em">
                  {st.label.toUpperCase()}
                </text>
                <text x="10" y="29" fill="#0f172a" fontSize="11.2" fontWeight="600">
                  {title.length > 18 ? `${title.slice(0, 17)}…` : title}
                </text>
                <text x="10" y="43" fill="#475569" fontSize="10" fontFamily="monospace">
                  {formatMetric(node.current_value, node.unit)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Early-Warning Lead Signals */}
      {graph.early_warnings && graph.early_warnings.length > 0 && (
        <div
          style={{
            marginTop: 10,
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: 6,
            fontSize: "0.75rem",
          }}
        >
          <span style={{ color: "var(--text-muted)", fontWeight: 600 }}>Early-Warning Lead:</span>
          {graph.early_warnings.map((ew) => (
            <span key={ew.variable} className="pill pill-blue">
              {friendlyName(ew.variable, ew.label)} ·{" "}
              {ew.lead_steps > 0
                ? `~${ew.lead_steps} step${ew.lead_steps > 1 ? "s" : ""} early`
                : `${ew.path_hops} hop${ew.path_hops > 1 ? "s" : ""} upstream`}
            </span>
          ))}
        </div>
      )}

      {/* Drift Alert + Simple 1-line Inspector */}
      {graph.drift_detected && (
        <div
          style={{
            marginTop: 10,
            padding: "8px 12px",
            borderRadius: 8,
            background: "var(--danger-soft)",
            border: "1px solid #fecaca",
            fontSize: "0.78rem",
            color: "var(--danger)",
          }}
        >
          <strong>Live Drift Detected:</strong>{" "}
          {graph.edges
            .filter((e) => e.status === "new_drift" || e.status === "strengthened")
            .slice(0, 3)
            .map(
              (e) =>
                `${friendlyName(e.source, e.source)} → ${friendlyName(e.target, e.target)} (${e.status === "new_drift" ? "new link" : "strengthened"})`
            )
            .join(" · ") || graph.drift_summary}
        </div>
      )}

      <div
        style={{
          marginTop: 10,
          padding: "10px 12px",
          borderRadius: 8,
          background: "var(--bg-subtle)",
          fontSize: "0.79rem",
          color: "var(--text-secondary)",
        }}
      >
        {selectedEdge ? (
          <div>
            <strong style={{ color: "var(--text)" }}>
              {friendlyName(selectedEdge.source, selectedEdge.source)} →{" "}
              {friendlyName(selectedEdge.target, selectedEdge.target)}:
            </strong>{" "}
            {selectedEdge.weight > 0
              ? "When the first increases, the second increases."
              : "When the first increases, the second decreases."}{" "}
            <span className="mono" style={{ color: "var(--text-muted)" }}>
              (confidence {Math.round(selectedEdge.confidence * 100)}%)
            </span>
          </div>
        ) : selectedNode ? (
          <div>
            <strong style={{ color: "var(--text)" }}>
              {friendlyName(selectedNode.id, selectedNode.label)}:
            </strong>{" "}
            {friendlyMeaning(selectedNode.id)}{" "}
            <span className="mono" style={{ color: "var(--text-muted)" }}>
              Current: {formatMetric(selectedNode.current_value, selectedNode.unit)}
            </span>
          </div>
        ) : (
          <span>Click any box or arrow above to see what it means in plain English.</span>
        )}
      </div>
    </div>
  );
};
