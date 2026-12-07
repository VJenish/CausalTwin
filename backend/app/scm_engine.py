"""Nonlinear Structural Causal Model (SCM) & do()-calculus counterfactual engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from .schemas import NodeImpact, SimulationResponse, VariableSpec


def _build_scm_features(X: np.ndarray) -> np.ndarray:
    """Nonlinear basis (linear + quadratic + standardized hinge knots) for saturation knees."""
    if X.shape[1] == 0:
        return X
    feats = [X, X ** 2]
    for knot in (-0.5, 0.25, 1.0):
        feats.append(np.maximum(0.0, X - knot))
    # Pairwise multiplicative interactions when parent count is modest
    p = X.shape[1]
    if 2 <= p <= 6:
        for i in range(p):
            for j in range(i + 1, p):
                feats.append((X[:, i] * X[:, j])[:, None])
    return np.hstack(feats)


@dataclass
class StructuralEquation:
    """Learned structural equation X_i = f_i(Parents(X_i)) + eps_i."""

    node: str
    parents: List[str]
    scaler: Optional[StandardScaler]
    model: Optional[Ridge]
    is_probability: bool
    constant_mean: float
    r2: float


class SCMEngine:
    """Fits nonlinear structural equations over a DAG and runs bootstrap do()-interventions."""

    def __init__(self, n_bootstrap: int = 25, seed: int = 101) -> None:
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(seed)
        self.dag: nx.DiGraph = nx.DiGraph()
        self.topo_order: List[str] = []
        self.specs_by_id: Dict[str, VariableSpec] = {}
        self.main_equations: Dict[str, StructuralEquation] = {}
        self.bootstrap_equations: List[Dict[str, StructuralEquation]] = []
        self.df: Optional[pd.DataFrame] = None

    @staticmethod
    def _is_prob_node(spec: VariableSpec) -> bool:
        return spec.unit == "prob" or (spec.min_bound == 0.0 and spec.max_bound == 1.0 and spec.role == "target")

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        clipped = np.clip(p, 0.002, 0.998)
        return np.log(clipped / (1.0 - clipped))

    @staticmethod
    def _from_logit(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -18.0, 18.0)))

    def _fit_single_scm(
        self,
        df: pd.DataFrame,
        dag: nx.DiGraph,
        topo_order: List[str],
        specs_by_id: Dict[str, VariableSpec],
    ) -> Dict[str, StructuralEquation]:
        eqs: Dict[str, StructuralEquation] = {}
        for node in topo_order:
            spec = specs_by_id[node]
            is_prob = self._is_prob_node(spec)
            y_raw = df[node].astype(float).values
            y_fit = self._to_logit(y_raw) if is_prob else y_raw
            parents = [p for p in dag.predecessors(node) if p in df.columns and df[p].std() > 1e-8]

            if not parents or np.std(y_raw) < 1e-8:
                eqs[node] = StructuralEquation(
                    node=node,
                    parents=[],
                    scaler=None,
                    model=None,
                    is_probability=is_prob,
                    constant_mean=float(np.mean(y_raw)),
                    r2=0.0,
                )
                continue

            X_raw = df[parents].astype(float).values
            scaler = StandardScaler()
            X_std = scaler.fit_transform(X_raw)
            Phi = _build_scm_features(X_std)
            model = Ridge(alpha=5.0, fit_intercept=True)
            model.fit(Phi, y_fit)
            y_hat_fit = model.predict(Phi)
            y_hat = self._from_logit(y_hat_fit) if is_prob else y_hat_fit
            score = float(r2_score(y_raw, y_hat)) if np.std(y_raw) > 1e-8 else 0.0

            eqs[node] = StructuralEquation(
                node=node,
                parents=parents,
                scaler=scaler,
                model=model,
                is_probability=is_prob,
                constant_mean=float(np.mean(y_raw)),
                r2=round(max(-1.0, min(1.0, score)), 3),
            )
        return eqs

    def fit(
        self,
        df: pd.DataFrame,
        dag: nx.DiGraph,
        specs: Sequence[VariableSpec],
        n_bootstrap_override: Optional[int] = None,
    ) -> None:
        """Fit primary SCM and bootstrap ensemble for uncertainty intervals."""
        self.df = df.reset_index(drop=True)
        self.dag = dag
        self.specs_by_id = {s.id: s for s in specs}
        self.topo_order = [n for n in nx.topological_sort(dag) if n in df.columns]

        self.main_equations = self._fit_single_scm(self.df, dag, self.topo_order, self.specs_by_id)
        self.bootstrap_equations = []

        n = len(self.df)
        n_boot = n_bootstrap_override if n_bootstrap_override is not None else self.n_bootstrap
        for _ in range(n_boot):
            idx = self.rng.integers(0, n, size=n)
            boot_df = self.df.iloc[idx].reset_index(drop=True)
            self.bootstrap_equations.append(
                self._fit_single_scm(boot_df, dag, self.topo_order, self.specs_by_id)
            )

    @staticmethod
    def _predict_node(eq: StructuralEquation, parent_vals: Dict[str, float]) -> float:
        if eq.model is None or eq.scaler is None or not eq.parents:
            return eq.constant_mean
        x_row = np.array([[parent_vals[p] for p in eq.parents]], dtype=float)
        x_std = eq.scaler.transform(x_row)
        phi = _build_scm_features(x_std)
        pred_fit = float(eq.model.predict(phi)[0])
        return float(SCMEngine._from_logit(np.array([pred_fit]))[0]) if eq.is_probability else pred_fit

    def _counterfactual_single(
        self,
        eqs: Dict[str, StructuralEquation],
        factual_state: Dict[str, float],
        interventions: Dict[str, float],
    ) -> Dict[str, float]:
        """Pearl's Abduction-Action-Prediction counterfactual under do(interventions)."""
        cf_state: Dict[str, float] = {}

        for node in self.topo_order:
            spec = self.specs_by_id[node]
            if node in interventions:
                # Action: Graph mutilation — clamp node value regardless of parents
                cf_state[node] = float(
                    np.clip(interventions[node], spec.min_bound, spec.max_bound)
                )
                continue

            eq = eqs[node]
            if eq.model is None or not eq.parents:
                cf_state[node] = float(factual_state[node])
                continue

            # Abduction + Prediction in latent/logit space for bounded probabilities
            if eq.is_probability:
                obs_logit = float(self._to_logit(np.array([factual_state[node]]))[0])
                x_obs = np.array([[factual_state[p] for p in eq.parents]], dtype=float)
                pred_obs_logit = float(eq.model.predict(_build_scm_features(eq.scaler.transform(x_obs)))[0])
                eps = obs_logit - pred_obs_logit

                x_cf = np.array([[cf_state[p] for p in eq.parents]], dtype=float)
                pred_cf_logit = float(eq.model.predict(_build_scm_features(eq.scaler.transform(x_cf)))[0])
                val = float(self._from_logit(np.array([pred_cf_logit + eps]))[0])
            else:
                pred_obs = self._predict_node(eq, factual_state)
                eps = float(factual_state[node]) - pred_obs
                pred_cf = self._predict_node(eq, cf_state)
                val = pred_cf + eps

            cf_state[node] = float(np.clip(val, spec.min_bound, spec.max_bound))

        return cf_state

    def resolve_interventions(
        self,
        factual_state: Dict[str, float],
        raw_interventions: Dict[str, float],
        mode: str = "delta_pct",
    ) -> Dict[str, float]:
        """Convert delta_pct or absolute slider inputs into clamped target values."""
        resolved: Dict[str, float] = {}
        for node, val in raw_interventions.items():
            if node not in self.specs_by_id:
                continue
            spec = self.specs_by_id[node]
            base = float(factual_state.get(node, 0.0))
            if mode == "delta_pct":
                if abs(base) < 1e-6:
                    target_val = val / 100.0
                else:
                    target_val = base * (1.0 + val / 100.0)
            else:
                target_val = float(val)
            resolved[node] = float(np.clip(target_val, spec.min_bound, spec.max_bound))
        return resolved

    def simulate_intervention(
        self,
        factual_state: Dict[str, float],
        raw_interventions: Dict[str, float],
        mode: str = "delta_pct",
        target_node: str = "failure_probability",
        n_bootstrap: int = 25,
    ) -> SimulationResponse:
        """Run counterfactual do()-simulation with bootstrap confidence intervals."""
        interventions = self.resolve_interventions(factual_state, raw_interventions, mode=mode)
        main_cf = self._counterfactual_single(self.main_equations, factual_state, interventions)

        boot_models = self.bootstrap_equations[: min(n_bootstrap, len(self.bootstrap_equations))]
        boot_states = [
            self._counterfactual_single(eqs, factual_state, interventions)
            for eqs in boot_models
        ]
        if not boot_states:
            boot_states = [main_cf]

        impacts: List[NodeImpact] = []
        for node in self.topo_order:
            spec = self.specs_by_id[node]
            base_v = float(factual_state[node])
            cf_v = float(main_cf[node])
            samples = np.array([bs[node] for bs in boot_states], dtype=float)
            ci_lo = float(np.percentile(samples, 5))
            ci_hi = float(np.percentile(samples, 95))
            delta = cf_v - base_v
            delta_pct = (delta / abs(base_v) * 100.0) if abs(base_v) > 1e-6 else delta * 100.0

            impacts.append(
                NodeImpact(
                    node=node,
                    label=spec.label,
                    unit=spec.unit,
                    baseline_value=round(base_v, 4),
                    counterfactual_value=round(cf_v, 4),
                    delta=round(delta, 4),
                    delta_pct=round(delta_pct, 2),
                    ci_low=round(min(ci_lo, cf_v), 4),
                    ci_high=round(max(ci_hi, cf_v), 4),
                    intervened=(node in interventions),
                )
            )

        base_t = float(factual_state[target_node])
        cf_t = float(main_cf[target_node])
        t_samples = np.array([bs[target_node] for bs in boot_states], dtype=float)
        t_lo = float(np.percentile(t_samples, 5))
        t_hi = float(np.percentile(t_samples, 95))

        # Trace active directed causal pathways from intervened nodes to target
        activated_paths: List[List[str]] = []
        for src in interventions:
            if src in self.dag and target_node in self.dag:
                for path in nx.all_simple_paths(self.dag, source=src, target=target_node, cutoff=5):
                    activated_paths.append(path)
        activated_paths = activated_paths[:5]

        reduction_pts = (base_t - cf_t) * 100.0 if self._is_prob_node(self.specs_by_id[target_node]) else (base_t - cf_t)

        if not interventions:
            explanation = "No interventions applied; counterfactual matches current observed baseline."
        elif not activated_paths:
            names = ", ".join(self.specs_by_id[k].label for k in interventions)
            explanation = (
                f"Intervening on {names} has no directed causal path to {self.specs_by_id[target_node].label}; "
                f"predicted downstream improvement is negligible ({reduction_pts:+.1f} pts)."
            )
        else:
            path_str = " -> ".join(self.specs_by_id[n].label for n in activated_paths[0])
            explanation = (
                f"Propagating do-intervention along [{path_str}] shifts {self.specs_by_id[target_node].label} "
                f"from {base_t * 100:.1f}% to {cf_t * 100:.1f}% ({reduction_pts:+.1f} pts reduction, "
                f"90% CI: [{t_lo * 100:.1f}%, {t_hi * 100:.1f}%])."
            )

        return SimulationResponse(
            target_node=target_node,
            baseline_target=round(base_t, 4),
            counterfactual_target=round(cf_t, 4),
            target_delta=round(cf_t - base_t, 4),
            target_reduction_pct_points=round(reduction_pts, 2),
            ci_low=round(min(t_lo, cf_t), 4),
            ci_high=round(max(t_hi, cf_t), 4),
            node_impacts=impacts,
            activated_paths=activated_paths,
            explanation=explanation,
        )

    def estimate_ate_10pct(
        self,
        df: pd.DataFrame,
        node: str,
        target_node: str,
        preferred_direction: str = "either",
    ) -> float:
        """Estimate Average Treatment Effect (ATE) of a realistic beneficial shift on `node`."""
        if node == target_node or node not in self.specs_by_id:
            return 0.0
        if target_node not in self.dag or node not in self.dag:
            return 0.0
        if not nx.has_path(self.dag, node, target_node):
            return 0.0

        spec = self.specs_by_id[node]
        recent = df.iloc[-min(30, len(df)):].to_dict(orient="records")
        if not recent:
            return 0.0

        # Evaluate beneficial 15% shift (or flip flag 1 -> 0 for binary events)
        is_binary = spec.min_bound == 0.0 and spec.max_bound == 1.0 and spec.role == "event"

        deltas: List[float] = []
        for row in recent:
            factual = {k: float(row[k]) for k in self.topo_order if k in row}
            base_val = factual[node]
            if is_binary:
                new_val = 0.0 if base_val > 0.5 else 1.0
            elif preferred_direction == "increase":
                new_val = min(spec.max_bound, base_val * 1.15)
            elif preferred_direction == "decrease":
                new_val = max(spec.min_bound, base_val * 0.85)
            else:
                # Pick whichever 15% direction lowers target more
                up = min(spec.max_bound, base_val * 1.15)
                dn = max(spec.min_bound, base_val * 0.85)
                cf_up = self._counterfactual_single(self.main_equations, factual, {node: up})[target_node]
                cf_dn = self._counterfactual_single(self.main_equations, factual, {node: dn})[target_node]
                deltas.append(factual[target_node] - min(cf_up, cf_dn))
                continue

            cf = self._counterfactual_single(self.main_equations, factual, {node: new_val})[target_node]
            deltas.append(factual[target_node] - cf)

        return float(np.mean(deltas)) if deltas else 0.0
