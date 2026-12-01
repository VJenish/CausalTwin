import React, { useState } from "react";
import { Upload, X } from "lucide-react";
import type { VariableSpec } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  onUpload: (filename: string, csvText: string) => Promise<void>;
  isCustom: boolean;
  variables: VariableSpec[];
  targetNode: string;
  onConfigureCustom: (target: string, levers: string[]) => Promise<void>;
  onResetCloud: () => Promise<void>;
}

const SAMPLE_CSV = `step,ambient_temp,coolant_pressure,maintenance_skipped,bearing_friction,machine_temp,vibration_alert,failure_prob
1,24.1,92.0,0,18.2,52.0,0.08,0.04
2,25.0,91.2,0,18.9,53.4,0.09,0.04
3,26.2,89.8,0,19.4,54.8,0.11,0.05
4,27.0,88.5,0,20.2,56.1,0.12,0.06
5,28.1,85.0,0,22.0,59.0,0.16,0.08
6,26.4,93.0,0,17.8,51.8,0.07,0.03
7,25.5,78.0,1,31.5,71.2,0.48,0.34
8,26.8,70.5,1,42.8,83.6,0.74,0.68
9,27.9,66.0,1,49.5,91.4,0.88,0.84
10,28.3,64.2,1,52.1,94.0,0.91,0.89`;

export const CsvUploadModal: React.FC<Props> = ({
  open,
  onClose,
  onUpload,
  isCustom,
  variables,
  targetNode,
  onConfigureCustom,
  onResetCloud,
}) => {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedTarget, setSelectedTarget] = useState(targetNode);
  const [selectedLevers, setSelectedLevers] = useState<string[]>(
    variables.filter((v) => v.actionable).map((v) => v.id)
  );

  if (!open) return null;

  const handleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const text = await file.text();
      await onUpload(file.name, text);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  };

  const handleLoadSample = async () => {
    setBusy(true);
    setError(null);
    try {
      const lines = SAMPLE_CSV.trim().split("\n");
      const header = lines[0];
      const body = lines.slice(1);
      const expanded = [header];
      for (let cycle = 0; cycle < 4; cycle++) {
        body.forEach((line, idx) => {
          const parts = line.split(",");
          parts[0] = String(cycle * body.length + idx + 1);
          expanded.push(parts.join(","));
        });
      }
      await onUpload("factory_sample.csv", expanded.join("\n"));
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sample load failed");
    } finally {
      setBusy(false);
    }
  };

  const toggleLever = (id: string) => {
    setSelectedLevers((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
          <div style={{ fontWeight: 700, fontSize: "1.02rem", display: "flex", alignItems: "center", gap: 8 }}>
            <Upload size={17} color="#2563eb" /> Analyze Your Own CSV Data
          </div>
          <button className="btn" onClick={onClose} style={{ padding: "5px 8px" }}>
            <X size={15} />
          </button>
        </div>

        <p style={{ fontSize: "0.83rem", color: "var(--text-secondary)", marginTop: 0 }}>
          Upload any spreadsheet (`.csv`) with at least 25 time-ordered rows. CausalTwin will map what causes failures and recommend what to adjust.
        </p>

        <div
          style={{
            border: "1px dashed var(--border-strong)",
            borderRadius: 10,
            padding: 18,
            textAlign: "center",
            background: "var(--bg-canvas)",
            marginBottom: 14,
          }}
        >
          <input type="file" accept=".csv,text/csv" onChange={handleFile} disabled={busy} />
          <div style={{ marginTop: 12 }}>
            <button className="btn btn-primary" onClick={handleLoadSample} disabled={busy}>
              Try Sample Factory Machine Data (40 rows)
            </button>
          </div>
        </div>

        {isCustom && (
          <div style={{ padding: 14, borderRadius: 10, background: "var(--bg-subtle)", marginBottom: 12 }}>
            <div style={{ fontWeight: 600, fontSize: "0.84rem", marginBottom: 8 }}>
              Choose Failure Column &amp; Controllable Knobs
            </div>
            <label style={{ display: "block", fontSize: "0.78rem", marginBottom: 8 }}>
              Outcome to prevent:
              <select
                value={selectedTarget}
                onChange={(e) => setSelectedTarget(e.target.value)}
                style={{
                  marginLeft: 8,
                  padding: "4px 8px",
                  borderRadius: 6,
                  border: "1px solid var(--border-strong)",
                  background: "#ffffff",
                }}
              >
                {variables.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.label}
                  </option>
                ))}
              </select>
            </label>

            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 12 }}>
              {variables
                .filter((v) => v.id !== selectedTarget)
                .map((v) => {
                  const checked = selectedLevers.includes(v.id);
                  return (
                    <button
                      key={v.id}
                      onClick={() => toggleLever(v.id)}
                      className={`btn ${checked ? "btn-primary" : ""}`}
                      style={{ padding: "4px 10px", fontSize: "0.75rem" }}
                    >
                      {checked ? "✓ " : ""}
                      {v.label}
                    </button>
                  );
                })}
            </div>

            <div style={{ display: "flex", gap: 8 }}>
              <button
                className="btn btn-success"
                disabled={busy}
                onClick={async () => {
                  setBusy(true);
                  await onConfigureCustom(selectedTarget, selectedLevers);
                  setBusy(false);
                  onClose();
                }}
              >
                Update Analysis
              </button>
              <button
                className="btn"
                disabled={busy}
                onClick={async () => {
                  setBusy(true);
                  await onResetCloud();
                  setBusy(false);
                  onClose();
                }}
              >
                Switch Back to Live App Demo
              </button>
            </div>
          </div>
        )}

        {error && <div style={{ color: "var(--danger)", fontSize: "0.8rem" }}>{error}</div>}
      </div>
    </div>
  );
};
