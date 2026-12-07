"""Incident Root-Cause Analysis (RCA) report builder in Markdown and JSON."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

from .schemas import (
    BaselineComparisonResponse,
    CausalGraphResponse,
    RecommendationResponse,
    TelemetryResponse,
    VerificationScorecardResponse,
)


def build_rca_payload(
    telemetry: TelemetryResponse,
    graph: CausalGraphResponse,
    comparison: BaselineComparisonResponse,
    recommendation: RecommendationResponse,
    verification: VerificationScorecardResponse,
) -> Dict[str, object]:
    """Build structured machine-readable RCA report payload."""
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scenario_name": telemetry.scenario_name,
        "preset_id": telemetry.preset_id,
        "active_regime": telemetry.active_regime,
        "total_steps_analyzed": telemetry.total_steps,
        "current_failure_risk": telemetry.current_failure_prob,
        "safe_sla_threshold": recommendation.target_threshold,
        "status": recommendation.status,
        "drift_detected": graph.drift_detected,
        "drift_summary": graph.drift_summary,
        "recommendation": recommendation.model_dump(),
        "correlation_vs_causality": comparison.model_dump(),
        "discovered_edges": [e.model_dump() for e in graph.edges],
        "confounder_warnings": [w.model_dump() for w in graph.confounder_warnings],
        "closed_loop_verification": verification.model_dump(),
    }


def build_rca_markdown(
    telemetry: TelemetryResponse,
    graph: CausalGraphResponse,
    comparison: BaselineComparisonResponse,
    recommendation: RecommendationResponse,
    verification: VerificationScorecardResponse,
) -> str:
    """Render an executive + engineering Markdown RCA post-mortem report."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        f"# CausalTwin Incident Root-Cause Analysis (RCA)",
        "",
        f"- **Generated:** {now_str}",
        f"- **System / Domain:** {telemetry.scenario_name} (`{telemetry.preset_id}`)",
        f"- **Active Regime:** `{telemetry.active_regime}`",
        f"- **Current Failure Risk:** **{telemetry.current_failure_prob * 100:.1f}%** (Safe SLA Goal: <= {recommendation.target_threshold * 100:.0f}%)",
        f"- **Causal Discovery Window:** {graph.window_size} ticks (`{graph.discovery_ms} ms`)",
        f"- **Graph Drift Status:** {graph.drift_summary}",
        "",
        "---",
        "",
        "## 1. Executive Summary & Recommended Remediation",
        "",
        recommendation.explanation,
        "",
    ]

    if recommendation.causal_trace:
        lines.append(f"- **Active Causal Path:** `{' -> '.join(recommendation.causal_trace)}`")
    lines.append(f"- **Recommendation Confidence:** {round(recommendation.confidence_score * 100)}%")
    lines.append(f"- **Unmeasured Confounder Risk:** `{recommendation.confounder_risk}`")
    lines.append("")

    if recommendation.best_intervention:
        b = recommendation.best_intervention
        lines.extend(
            [
                "### Recommended Action",
                f"- **Control:** {b.label} (`{b.lever}`)",
                f"- **Predicted Failure Risk After Fix:** **{b.predicted_failure_prob * 100:.1f}%** (90% CI: [{b.ci_low * 100:.1f}%, {b.ci_high * 100:.1f}%])",
                f"- **Operational Cost Score:** `{b.operational_cost:.2f}`",
                "",
            ]
        )

    if recommendation.symptom_counterexample:
        ce = recommendation.symptom_counterexample
        lines.extend(
            [
                "### Why Correlated Symptoms Were Rejected",
                f"- Intervening on **{ce.label}** (`{ce.lever}`) yields negligible reduction (`{ce.failure_reduction_pts:+.1f} pts`).",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "",
            "## 2. Correlation (Naive ML) vs. Intervention Causality",
            "",
            f"> {comparison.headline_insight} (Random Forest $R^2$ = `{comparison.rf_r2_score:.2f}`)",
            "",
            "| Variable | Naive Rank | Pearson r | RF Importance | do() ATE (15% shift) | Causal Rank | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for item in comparison.items:
        verdict = (
            "Spurious Trap"
            if item.is_spurious_trap
            else ("True Causal Lever" if item.causal_ate_10pct * 100 >= 2.5 else item.role)
        )
        lines.append(
            f"| {item.label} (`{item.variable}`) | #{item.naive_rank} | {item.pearson_corr:+.3f} | "
            f"{item.rf_importance * 100:.1f}% | {-item.causal_ate_10pct * 100:+.1f} pts | "
            f"#{item.causal_rank} | {verdict} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Discovered Causal Graph Edges",
            "",
            "| Source | Target | Weight | Lag | Bootstrap Confidence | Status |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |",
        ]
    )
    for e in graph.edges:
        lines.append(
            f"| `{e.source}` | `{e.target}` | {e.weight:+.3f} | {e.lag} | "
            f"{round(e.confidence * 100)}% | `{e.status}` |"
        )

    if graph.confounder_warnings:
        lines.extend(["", "### Residual Confounder Diagnostics"])
        for w in graph.confounder_warnings:
            lines.append(f"- **[{w.severity.upper()}]** {w.message}")

    if comparison.validation or comparison.placebo_refutation:
        lines.extend(["", "---", "", "## 3B. Walk-Forward Validation & Placebo Refutation"])
        if comparison.validation:
            v = comparison.validation
            lines.extend(
                [
                    f"- **Split:** {v.split_strategy} (`{v.train_rows}` train / `{v.test_rows}` test)",
                    f"- **CausalTwin SCM Holdout:** $R^2$ = `{v.scm_holdout_r2:.3f}`, RMSE = `{v.scm_holdout_rmse:.4f}`, Brier = `{v.scm_brier_score:.4f}`",
                    f"- **Random Forest Holdout:** $R^2$ = `{v.rf_holdout_r2:.3f}`, RMSE = `{v.rf_holdout_rmse:.4f}`",
                ]
            )
        if comparison.placebo_refutation:
            p = comparison.placebo_refutation
            lines.append(f"- **Placebo Refutation:** {p.summary}")

    if verification.total_verifications > 0:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. Closed-Loop Verification Scorecard",
                "",
                f"- **Applied Fixes Verified:** {verification.total_verifications}",
                f"- **Mean Absolute Prediction Error:** {verification.mean_abs_error_pts:.2f} pts",
                f"- **90% CI Calibration Rate:** {round(verification.ci_calibration_rate * 100)}%",
                "",
                "| # | Action | Pre-Fix | Predicted | Actual | Abs Error |",
                "| :---: | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in verification.records:
            lines.append(
                f"| #{r.id} | {r.label} ({r.from_value} -> {r.to_value}) | "
                f"{r.pre_failure_prob * 100:.1f}% | {r.predicted_post_failure_prob * 100:.1f}% | "
                f"{r.actual_post_failure_prob * 100:.1f}% | {r.abs_error_pts:.1f} pts |"
            )

    lines.append("")
    return "\n".join(lines)
