export type NodeRole =
  | "exogenous"
  | "event"
  | "lever"
  | "mediator"
  | "symptom_trap"
  | "target";

export type EdgeStatus = "stable" | "strengthened" | "new_drift" | "weakened";

export interface VariableSpec {
  id: string;
  label: string;
  unit: string;
  role: NodeRole;
  actionable: boolean;
  min_bound: number;
  max_bound: number;
  cost_per_pct_change: number;
  preferred_direction: "increase" | "decrease" | "either";
}

export interface CausalNode {
  id: string;
  label: string;
  unit: string;
  role: NodeRole;
  actionable: boolean;
  current_value: number;
  baseline_value: number;
  min_bound: number;
  max_bound: number;
  r2_score: number;
  parents: string[];
}

export interface CausalEdge {
  source: string;
  target: string;
  weight: number;
  normalized_strength: number;
  lag: number;
  confidence: number;
  p_value: number;
  status: EdgeStatus;
  mechanism: string;
}

export interface ConfounderWarning {
  var_a: string;
  var_b: string;
  residual_corr: number;
  severity: "low" | "medium" | "high";
  message: string;
}

export interface EarlyWarningSignal {
  variable: string;
  label: string;
  lead_steps: number;
  lead_corr: number;
  path_hops: number;
  summary: string;
}

export interface CausalGraphResponse {
  scenario_name: string;
  window_size: number;
  discovery_ms: number;
  nodes: CausalNode[];
  edges: CausalEdge[];
  drift_detected: boolean;
  drift_summary: string;
  confounder_warnings: ConfounderWarning[];
  early_warnings?: EarlyWarningSignal[];
}

export interface TelemetryResponse {
  preset_id?: string;
  scenario_name: string;
  active_regime: string;
  total_steps: number;
  current_failure_prob: number;
  current_latency_ms: number;
  target_node: string;
  variables: VariableSpec[];
  records: Array<Record<string, number | string>>;
  events: Array<{
    step: number;
    timestamp: string;
    event_type: string;
    description: string;
  }>;
}

export interface NodeImpact {
  node: string;
  label: string;
  unit: string;
  baseline_value: number;
  counterfactual_value: number;
  delta: number;
  delta_pct: number;
  ci_low: number;
  ci_high: number;
  intervened: boolean;
}

export interface SimulationResponse {
  target_node: string;
  baseline_target: number;
  counterfactual_target: number;
  target_delta: number;
  target_reduction_pct_points: number;
  ci_low: number;
  ci_high: number;
  node_impacts: NodeImpact[];
  activated_paths: string[][];
  explanation: string;
}

export interface CorrelationVsCausalItem {
  variable: string;
  label: string;
  role: NodeRole;
  actionable: boolean;
  pearson_corr: number;
  rf_importance: number;
  naive_rank: number;
  causal_ate_10pct: number;
  causal_rank: number;
  is_spurious_trap: boolean;
  diagnosis: string;
}

export interface ValidationDiagnostics {
  split_strategy: string;
  train_rows: number;
  test_rows: number;
  scm_holdout_r2: number;
  scm_holdout_rmse: number;
  scm_brier_score: number;
  rf_holdout_r2: number;
  rf_holdout_rmse: number;
  holdout_target_std: number;
}

export interface PlaceboRefutationResult {
  passed: boolean;
  placebo_noise_partial_r: number;
  placebo_noise_ate_pts: number;
  placebo_edge_rejected: boolean;
  permuted_lever_name: string;
  permuted_lever_ate_pts: number;
  summary: string;
}

export interface BaselineComparisonResponse {
  target_node: string;
  rf_r2_score: number;
  items: CorrelationVsCausalItem[];
  headline_insight: string;
  validation?: ValidationDiagnostics | null;
  placebo_refutation?: PlaceboRefutationResult | null;
}

export interface LeverAction {
  lever: string;
  label: string;
  unit: string;
  current_value: number;
  recommended_value: number;
  change_delta: number;
  change_pct: number;
}

export interface RecommendationCandidate {
  lever: string;
  label: string;
  unit: string;
  current_value: number;
  recommended_value: number;
  change_delta: number;
  change_pct: number;
  operational_cost: number;
  predicted_failure_prob: number;
  failure_reduction_pts: number;
  ci_low: number;
  ci_high: number;
  feasible: boolean;
  confidence: number;
  causal_path: string[];
  is_joint: boolean;
  actions: LeverAction[];
}

export interface RecommendationResponse {
  current_failure_prob: number;
  target_threshold: number;
  status: "healthy" | "mitigatable" | "partial_mitigation";
  best_intervention: RecommendationCandidate | null;
  alternatives: RecommendationCandidate[];
  pareto_options: RecommendationCandidate[];
  symptom_counterexample: RecommendationCandidate | null;
  causal_trace: string[];
  confidence_score: number;
  confounder_risk: "low" | "medium" | "high";
  explanation: string;
}

export interface RemediationVerificationRecord {
  id: number;
  timestamp: string;
  lever: string;
  label: string;
  unit: string;
  from_value: number;
  to_value: number;
  pre_failure_prob: number;
  predicted_post_failure_prob: number;
  ci_low: number;
  ci_high: number;
  actual_post_failure_prob: number;
  abs_error_pts: number;
  actual_reduction_pts: number;
  within_ci: boolean;
  verdict: "accurate" | "conservative" | "underestimated";
}

export interface VerificationScorecardResponse {
  total_verifications: number;
  mean_abs_error_pts: number;
  ci_calibration_rate: number;
  latest: RemediationVerificationRecord | null;
  records: RemediationVerificationRecord[];
}

export interface ScenarioBundle {
  message: string;
  telemetry: TelemetryResponse;
  graph: CausalGraphResponse;
  comparison: BaselineComparisonResponse;
  recommendation: RecommendationResponse;
  verification?: VerificationScorecardResponse;
}
