"""Constrained minimal-intervention optimizer and grounded explanation layer."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import networkx as nx
import numpy as np

from .schemas import (
    ConfounderWarning,
    RecommendationCandidate,
    RecommendationResponse,
    VariableSpec,
)
from .scm_engine import SCMEngine


class InterventionOptimizer:
    """Finds the smallest, lowest-cost intervention that brings failure below SLA threshold."""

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

        candidates: List[RecommendationCandidate] = []
        symptom_traps: List[RecommendationCandidate] = []

        for spec in actionable_specs:
            base_v = float(factual_state[spec.id])
            is_binary_event = spec.min_bound == 0.0 and spec.max_bound == 1.0 and spec.role == "event"

            if is_binary_event:
                # Only meaningful if currently active (~1.0) and can be rolled back to 0.0
                if base_v < 0.5:
                    continue
                grid = [0.0]
            else:
                # Generate candidate target values respecting bounds & preferred direction
                if spec.preferred_direction == "increase":
                    if base_v >= spec.max_bound - 1e-6:
                        continue
                    grid = np.linspace(base_v, spec.max_bound, 26)[1:]
                elif spec.preferred_direction == "decrease":
                    if base_v <= spec.min_bound + 1e-6:
                        continue
                    grid = np.linspace(base_v, spec.min_bound, 26)[1:]
                else:
                    up = np.linspace(base_v, spec.max_bound, 14)[1:]
                    dn = np.linspace(base_v, spec.min_bound, 14)[1:]
                    grid = np.concatenate([up, dn])

            # Search smallest change reaching safe_threshold; otherwise pick maximum safe improvement
            best_for_lever: Optional[RecommendationCandidate] = None
            best_feasible_for_lever: Optional[RecommendationCandidate] = None

            for val in grid:
                sim = scm.simulate_intervention(
                    factual_state=factual_state,
                    raw_interventions={spec.id: float(val)},
                    mode="absolute",
                    target_node=target_node,
                    n_bootstrap=16,
                )
                delta = float(val) - base_v
                if is_binary_event:
                    change_pct = -100.0
                    op_cost = 12.0 * spec.cost_per_pct_change
                else:
                    change_pct = (delta / max(abs(base_v), 1e-6)) * 100.0
                    op_cost = abs(change_pct) * spec.cost_per_pct_change

                # Penalize wide uncertainty intervals
                ci_width = max(0.0, sim.ci_high - sim.ci_low)
                confidence = float(np.clip(1.0 - 1.35 * ci_width, 0.35, 0.98))

                paths = sim.activated_paths
                path_labels = [specs_by_id[n].label for n in paths[0]] if paths else []

                cand = RecommendationCandidate(
                    lever=spec.id,
                    label=spec.label,
                    unit=spec.unit,
                    current_value=round(base_v, 3),
                    recommended_value=round(float(val), 3),
                    change_delta=round(delta, 3),
                    change_pct=round(change_pct, 1),
                    operational_cost=round(op_cost, 2),
                    predicted_failure_prob=round(sim.counterfactual_target, 4),
                    failure_reduction_pts=round(sim.target_reduction_pct_points, 2),
                    ci_low=round(sim.ci_low, 4),
                    ci_high=round(sim.ci_high, 4),
                    feasible=(sim.counterfactual_target <= safe_threshold),
                    confidence=round(confidence, 2),
                    causal_path=path_labels,
                )

                if cand.feasible:
                    if best_feasible_for_lever is None or cand.operational_cost < best_feasible_for_lever.operational_cost:
                        best_feasible_for_lever = cand
                    break  # grid moves outward from current value -> first feasible is smallest change!
                if best_for_lever is None or cand.predicted_failure_prob < best_for_lever.predicted_failure_prob:
                    best_for_lever = cand

            chosen = best_feasible_for_lever or best_for_lever
            if chosen is None:
                continue

            if spec.role == "symptom_trap" or (chosen.failure_reduction_pts < 4.0 and not chosen.feasible):
                symptom_traps.append(chosen)
            else:
                candidates.append(chosen)

        # Rank feasible minimal-cost interventions first, then highest failure reduction
        feasible_cands = [c for c in candidates if c.feasible]
        if feasible_cands:
            feasible_cands.sort(key=lambda c: (c.operational_cost, -c.failure_reduction_pts))
            best = feasible_cands[0]
            others = [c for c in candidates if c.lever != best.lever]
            others.sort(key=lambda c: (-int(c.feasible), c.operational_cost, -c.failure_reduction_pts))
            status = "mitigatable"
        elif candidates:
            candidates.sort(key=lambda c: (-c.failure_reduction_pts, c.operational_cost))
            best = candidates[0]
            others = candidates[1:]
            status = "partial_mitigation"
        else:
            best = None
            others = []
            status = "partial_mitigation"

        # Pick most illustrative symptom counter-example (prefer explicit symptom_trap variables)
        symptom_ce = None
        if symptom_traps:
            symptom_traps.sort(
                key=lambda c: (
                    0 if specs_by_id[c.lever].role == "symptom_trap" else 1,
                    abs(c.failure_reduction_pts),
                )
            )
            symptom_ce = symptom_traps[0]

        warnings = confounder_warnings or []
        conf_risk = "high" if any(w.severity == "high" for w in warnings) else (
            "medium" if warnings else "low"
        )

        # Build human-readable causal trace & executive recommendation explanation
        trace = best.causal_path if best and best.causal_path else []
        if best is not None:
            action_phrase = (
                f"Roll back {best.label} (1 -> 0)"
                if specs_by_id[best.lever].role == "event"
                else f"Adjust {best.label} by {best.change_pct:+.1f}% ({best.current_value:.1f} -> {best.recommended_value:.1f} {best.unit})"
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
            symptom_counterexample=symptom_ce,
            causal_trace=trace,
            confidence_score=round(conf_score, 2),
            confounder_risk=conf_risk,
            explanation=explanation,
        )
