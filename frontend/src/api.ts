import type {
  BaselineComparisonResponse,
  CausalGraphResponse,
  RecommendationResponse,
  ScenarioBundle,
  SimulationResponse,
  TelemetryResponse,
  VerificationScorecardResponse,
} from "./types";

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options?.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  fetchTelemetry: () => request<TelemetryResponse>("/api/telemetry?limit=120"),
  fetchGraph: () => request<CausalGraphResponse>("/api/causal-graph"),
  fetchComparison: () => request<BaselineComparisonResponse>("/api/baseline-comparison"),
  fetchRecommendations: (threshold = 0.15) =>
    request<RecommendationResponse>(`/api/recommendations?safe_threshold=${threshold}`),
  fetchVerificationScorecard: () =>
    request<VerificationScorecardResponse>("/api/verification-scorecard"),
  triggerScenario: (
    action:
      | "healthy_baseline"
      | "bad_deploy"
      | "traffic_surge"
      | "cache_stampede"
      | "apply_recommended_fix"
      | "step_tick",
    steps = 45
  ) =>
    request<ScenarioBundle>("/api/scenario", {
      method: "POST",
      body: JSON.stringify({ action, steps }),
    }),
  simulateWhatIf: (
    interventions: Record<string, number>,
    mode: "absolute" | "delta_pct" = "absolute",
    targetNode = "failure_probability"
  ) =>
    request<SimulationResponse>("/api/simulate", {
      method: "POST",
      body: JSON.stringify({
        interventions,
        mode,
        target_node: targetNode,
        n_bootstrap: 25,
      }),
    }),
  uploadCsv: (filename: string, csvText: string) =>
    request<ScenarioBundle>("/api/upload-csv", {
      method: "POST",
      body: JSON.stringify({ filename, csv_text: csvText }),
    }),
  configureCustom: (
    targetNode: string,
    actionableLevers: string[],
    safeThreshold = 0.15
  ) =>
    request<ScenarioBundle>("/api/custom-config", {
      method: "POST",
      body: JSON.stringify({
        target_node: targetNode,
        actionable_levers: actionableLevers,
        safe_threshold: safeThreshold,
      }),
    }),
  resetCloud: () =>
    request<ScenarioBundle>("/api/reset-cloud", { method: "POST" }),
  switchPreset: (preset: "cloud_aiops" | "smart_manufacturing" | "ecommerce_ops") =>
    request<ScenarioBundle>("/api/switch-preset", {
      method: "POST",
      body: JSON.stringify({ preset }),
    }),
  applyIntervention: (
    actions: Record<string, number>,
    label: string,
    predictedFailureProb?: number,
    ciLow?: number,
    ciHigh?: number
  ) =>
    request<ScenarioBundle>("/api/apply-intervention", {
      method: "POST",
      body: JSON.stringify({
        actions,
        label,
        predicted_failure_prob: predictedFailureProb,
        ci_low: ciLow,
        ci_high: ciHigh,
      }),
    }),
};
