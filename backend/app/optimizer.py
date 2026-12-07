"""Constrained minimal-intervention optimizer (single & joint levers) and explainer."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence
import numpy as np

from .schemas import (
    ConfounderWarning,
    LeverAction,
    RecommendationCandidate,
    RecommendationResponse,
    VariableSpec,
)
from .scm_engine import SCMEngine


def _build_lever_grid(spec: VariableSpec, base_v: float, steps: int = 26) -> List[float]:
    """Generate candidate target values along operational bounds and preferred direction."""
    is_binary = spec.min_bound == 0.0 and spec.max_bound == 1.0 and spec.role == "event"
    if is_binary:
        return [0.0] if base_v >= 0.5 else []

    if spec.preferred_direction == "increase":
        if base_v >= spec.max_bound - 1e-6:
            return []
        return list(np.linspace(base_v, spec.max_bound, steps)[1:])
    if spec.preferred_direction == "decrease":
        if base_v <= spec.min_bound + 1e-6:
            return []
        return list(np.linspace(base_v, spec.min_bound, steps)[1:])

    half = max(4, steps // 2)
    up = np.linspace(base_v, spec.max_bound, half)[1:]
    dn = np.linspace(base_v, spec.min_bound, half)[1:]
    return list(np.concatenate([up, dn]))


def _make_action(spec: VariableSpec, base_v: float, target_v: float) -> tuple[LeverAction, float]:
    """Construct LeverAction and compute its operational cost."""
    is_binary = spec.min_bound == 0.0 and spec.max_bound == 1.0 and spec.role == "event"
    delta = float(target_v) - base_v
    if is_binary:
        change_pct = -100.0
        op_cost = 12.0 * spec.cost_per_pct_change
    else:
        change_pct = (delta / max(abs(base_v), 1e-6)) * 100.0
        op_cost = abs(change_pct) * spec.cost_per_pct_change

    return (
        LeverAction(
            lever=spec.id,
            label=spec.label,
            unit=spec.unit,
            current_value=round(base_v, 3),
            recommended_value=round(float(target_v), 3),
            change_delta=round(delta, 3),
            change_pct=round(change_pct, 1),
        ),
        round(op_cost, 2),
    )


class InterventionOptimizer:
    """Finds the smallest single or joint intervention keeping failure below SLA threshold."""

    @staticmethod
    def recommend(
        factual_state: Dict[str, float],
        specs: Sequence[VariableSpec],
        scm: SCMEngine,
        target_node: str = "failure_probability",
        safe_threshold: float = 0.15,
        confounder_warnings: Optional[List[ConfounderWarning]] = None,
    ) -> RecommendationResponse:
        specs_by_id = {s.id: s for s in specs}
        current_fail = float(factual_state.get(target_node, 0.0))

        if current_fail <= safe_threshold:
            return RecommendationResponse(
                current_failure_prob=round(current_fail, 4),
                target_threshold=safe_threshold,
                status="healthy",
                best_intervention=None,
                alternatives=[],
                pareto_options=[],
                symptom_counterexample=None,
                causal_trace=[],
                confidence_score=0.95,
                confounder_risk="low",
                explanation=(
                    f"{specs_by_id[target_node].label} is currently {current_fail * 100:.1f}%, "
                    f"already within the safe SLA threshold (<= {safe_threshold * 100:.0f}%). "
                    f"No intervention required."
                ),
            )

        actionable_specs = [
            s for s in specs
            if s.actionable and s.id != target_node and s.id in factual_state
        ]

        single_candidates: List[RecommendationCandidate] = []
        symptom_traps: List[RecommendationCandidate] = []

        # 1. Single-lever optimization
        for spec in actionable_specs:
            base_v = float(factual_state[spec.id])
            grid = _build_lever_grid(spec, base_v, steps=26)
            if not grid:
                continue

            best_for_lever: Optional[RecommendationCandidate] = None
            best_feasible: Optional[RecommendationCandidate] = None

            for val in grid:
                sim = scm.simulate_intervention(
                    factual_state=factual_state,
                    raw_interventions={spec.id: float(val)},
                    mode="absolute",
                    target_node=target_node,
                    n_bootstrap=16,
                )
                act, op_cost = _make_action(spec, base_v, float(val))
                ci_width = max(0.0, sim.ci_high - sim.ci_low)
                confidence = float(np.clip(1.0 - 1.35 * ci_width, 0.35, 0.98))
                path_labels = [specs_by_id[n].label for n in sim.activated_paths[0]] if sim.activated_paths else []

                cand = RecommendationCandidate(
                    lever=spec.id,
                    label=spec.label,
                    unit=spec.unit,
                    current_value=act.current_value,
                    recommended_value=act.recommended_value,
                    change_delta=act.change_delta,
                    change_pct=act.change_pct,
                    operational_cost=op_cost,
                    predicted_failure_prob=round(sim.counterfactual_target, 4),
                    failure_reduction_pts=round(sim.target_reduction_pct_points, 2),
                    ci_low=round(sim.ci_low, 4),
                    ci_high=round(sim.ci_high, 4),
                    feasible=(sim.counterfactual_target <= safe_threshold),
                    confidence=round(confidence, 2),
                    causal_path=path_labels,
                    is_joint=False,
                    actions=[act],
                )

                if cand.feasible:
                    if best_feasible is None or cand.operational_cost < best_feasible.operational_cost:
                        best_feasible = cand
                    break
                if best_for_lever is None or cand.predicted_failure_prob < best_for_lever.predicted_failure_prob:
                    best_for_lever = cand

            chosen = best_feasible or best_for_lever
            if chosen is None:
                continue

            if spec.role == "symptom_trap" or (chosen.failure_reduction_pts < 4.0 and not chosen.feasible):
                symptom_traps.append(chosen)
            else:
                single_candidates.append(chosen)

        # 2. Joint 2-lever optimization across top continuous causal levers
        joint_candidates: List[RecommendationCandidate] = []
        joint_eligible = [
            specs_by_id[c.lever]
            for c in sorted(single_candidates, key=lambda x: -x.failure_reduction_pts)
            if specs_by_id[c.lever].role != "event"
        ][:3]

        for spec_a, spec_b in combinations(joint_eligible, 2):
            base_a = float(factual_state[spec_a.id])
            base_b = float(factual_state[spec_b.id])
            grid_a = _build_lever_grid(spec_a, base_a, steps=6)[:5]
            grid_b = _build_lever_grid(spec_b, base_b, steps=6)[:5]
            if not grid_a or not grid_b:
                continue

            best_joint_feasible: Optional[RecommendationCandidate] = None
            best_joint_any: Optional[RecommendationCandidate] = None

            for va in grid_a:
                for vb in grid_b:
                    sim = scm.simulate_intervention(
                        factual_state=factual_state,
                        raw_interventions={spec_a.id: float(va), spec_b.id: float(vb)},
                        mode="absolute",
                        target_node=target_node,
                        n_bootstrap=10,
                    )
                    act_a, cost_a = _make_action(spec_a, base_a, float(va))
                    act_b, cost_b = _make_action(spec_b, base_b, float(vb))
                    total_cost = round(cost_a + cost_b, 2)
                    ci_width = max(0.0, sim.ci_high - sim.ci_low)
                    confidence = float(np.clip(1.0 - 1.35 * ci_width, 0.35, 0.98))
                    path_labels = (
                        [specs_by_id[n].label for n in sim.activated_paths[0]]
                        if sim.activated_paths
                        else []
                    )

                    cand = RecommendationCandidate(
                        lever=f"{spec_a.id}+{spec_b.id}",
                        label=f"{spec_a.label} + {spec_b.label}",
                        unit="joint",
                        current_value=act_a.current_value,
                        recommended_value=act_a.recommended_value,
                        change_delta=round((abs(act_a.change_pct) + abs(act_b.change_pct)) / 2.0, 1),
                        change_pct=round((abs(act_a.change_pct) + abs(act_b.change_pct)) / 2.0, 1),
                        operational_cost=total_cost,
                        predicted_failure_prob=round(sim.counterfactual_target, 4),
                        failure_reduction_pts=round(sim.target_reduction_pct_points, 2),
                        ci_low=round(sim.ci_low, 4),
                        ci_high=round(sim.ci_high, 4),
                        feasible=(sim.counterfactual_target <= safe_threshold),
                        confidence=round(confidence, 2),
                        causal_path=path_labels,
                        is_joint=True,
                        actions=[act_a, act_b],
                    )

                    if cand.feasible:
                        if best_joint_feasible is None or cand.operational_cost < best_joint_feasible.operational_cost:
                            best_joint_feasible = cand
                    if best_joint_any is None or cand.predicted_failure_prob < best_joint_any.predicted_failure_prob:
                        best_joint_any = cand

            chosen_j = best_joint_feasible or best_joint_any
            if chosen_j is not None:
                joint_candidates.append(chosen_j)

        all_candidates = single_candidates + joint_candidates
        feasible_cands = [c for c in all_candidates if c.feasible]
        if feasible_cands:
            feasible_cands.sort(key=lambda c: (c.operational_cost, int(c.is_joint), -c.failure_reduction_pts))
            best = feasible_cands[0]
            others = [c for c in all_candidates if c.lever != best.lever]
            others.sort(key=lambda c: (-int(c.feasible), c.operational_cost, -c.failure_reduction_pts))
            status = "mitigatable"
        elif all_candidates:
            all_candidates.sort(key=lambda c: (-c.failure_reduction_pts, c.operational_cost))
            best = all_candidates[0]
            others = all_candidates[1:]
            status = "partial_mitigation"
        else:
            best = None
            others = []
            status = "partial_mitigation"

        symptom_ce = None
        if symptom_traps:
            symptom_traps.sort(
                key=lambda c: (
                    0 if specs_by_id[c.lever].role == "symptom_trap" else 1,
                    abs(c.failure_reduction_pts),
                )
            )
            symptom_ce = symptom_traps[0]

        # Build Pareto / Cost-vs-Risk options list (top single + joint + counterexample)
        pareto_options: List[RecommendationCandidate] = []
        if best is not None:
            pareto_options.append(best)
        for c in others:
            if len(pareto_options) >= 6:
                break
            pareto_options.append(c)
        if symptom_ce is not None:
            pareto_options.append(symptom_ce)

        warnings = confounder_warnings or []
        conf_risk = "high" if any(w.severity == "high" for w in warnings) else (
            "medium" if warnings else "low"
        )

        trace = best.causal_path if best and best.causal_path else []
        if best is not None:
            if best.is_joint and len(best.actions) >= 2:
                parts = [
                    f"{a.label} ({a.change_pct:+.1f}% -> {a.recommended_value:.1f} {a.unit})"
                    for a in best.actions
                ]
                action_phrase = "Combined fix: " + " + ".join(parts)
            elif best.lever in specs_by_id and specs_by_id[best.lever].role == "event":
                action_phrase = f"Roll back {best.label} (1 -> 0)"
            else:
                action_phrase = (
                    f"Adjust {best.label} by {best.change_pct:+.1f}% "
                    f"({best.current_value:.1f} -> {best.recommended_value:.1f} {best.unit})"
                )
            ce_clause = ""
            if symptom_ce is not None:
                ce_clause = (
                    f" By contrast, intervening on correlated symptom {symptom_ce.label} "
                    f"produces negligible improvement ({symptom_ce.failure_reduction_pts:+.1f} pts)."
                )
            explanation = (
                f"Smallest effective intervention: {action_phrase}. "
                f"Predicted to reduce {specs_by_id[target_node].label} from {current_fail * 100:.1f}% "
                f"to {best.predicted_failure_prob * 100:.1f}% ({best.failure_reduction_pts:+.1f} pts, "
                f"90% CI: [{best.ci_low * 100:.1f}%, {best.ci_high * 100:.1f}%]).{ce_clause}"
            )
            conf_score = best.confidence
        else:
            explanation = "No actionable causal lever found with measurable impact on target failure."
            conf_score = 0.4

        return RecommendationResponse(
            current_failure_prob=round(current_fail, 4),
            target_threshold=safe_threshold,
            status=status,
            best_intervention=best,
            alternatives=others[:4],
            pareto_options=pareto_options,
            symptom_counterexample=symptom_ce,
            causal_trace=trace,
            confidence_score=round(conf_score, 2),
            confounder_risk=conf_risk,
            explanation=explanation,
        )
