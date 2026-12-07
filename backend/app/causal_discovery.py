"""Dynamic causal DAG discovery with nonlinear conditional-independence pruning."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge

from .schemas import CausalEdge, ConfounderWarning, EarlyWarningSignal, EdgeStatus, VariableSpec


def _nonlinear_basis(X: np.ndarray) -> np.ndarray:
    """Build smooth piecewise-hinge + quadratic basis for nonlinear conditioning."""
    if X.shape[1] == 0:
        return X
    parts = [X, X ** 2, np.maximum(0.0, X), np.maximum(0.0, X - 0.75)]
    return np.hstack(parts)


def _residualize(y: np.ndarray, Z: np.ndarray, alpha: float = 4.0) -> np.ndarray:
    """Fast closed-form Ridge residualization on nonlinear basis of Z."""
    if Z.shape[1] == 0:
        return y - np.mean(y)
    Phi = _nonlinear_basis(Z)
    Phi_c = Phi - np.mean(Phi, axis=0)
    y_c = y - np.mean(y)
    k = Phi_c.shape[1]
    gram = Phi_c.T @ Phi_c + alpha * np.eye(k)
    beta = np.linalg.solve(gram, Phi_c.T @ y_c)
    return y_c - Phi_c @ beta


def _partial_corr_test(
    x: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray,
    alpha_reg: float = 4.0,
) -> Tuple[float, float]:
    """Nonlinear residual partial correlation + two-sided Fisher-z p-value."""
    rx = _residualize(x, Z, alpha=alpha_reg)
    ry = _residualize(y, Z, alpha=alpha_reg)
    if np.std(rx) < 1e-8 or np.std(ry) < 1e-8:
        return 0.0, 1.0
    r = float(np.corrcoef(rx, ry)[0, 1])
    r = float(np.clip(r, -0.9999, 0.9999))
    n = len(x)
    dof = max(3, n - Z.shape[1] - 3)
    z_stat = 0.5 * np.log((1.0 + r) / (1.0 - r)) * np.sqrt(dof)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    return r, p_val


class CausalDiscoveryEngine:
    """Discovers a time-aware, pruned causal DAG and tracks structural drift."""

    def __init__(self, alpha_sig: float = 0.015, n_bootstrap: int = 16, seed: int = 7) -> None:
        self.alpha_sig = alpha_sig
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _is_tier_allowed(src_spec: VariableSpec, dst_spec: VariableSpec) -> bool:
        """Respect basic physical causal boundaries when role metadata exists."""
        if src_spec.role == "target":
            return False  # Outcome/failure does not retroactively cause infra inputs
        if dst_spec.role in ("exogenous", "event", "lever"):
            # Exogenous traffic, discrete deploy events, and manual knobs are roots
            return False
        return True

    def _compute_causal_order(
        self,
        active_cols: List[str],
        Z_mat: Dict[str, np.ndarray],
        specs_by_id: Dict[str, VariableSpec],
    ) -> List[str]:
        """Establish a topological causal ordering: roots -> mediators (LiNGAM) -> traps -> target."""
        tier0 = [c for c in active_cols if specs_by_id[c].role in ("exogenous", "event", "lever")]
        mediators = [c for c in active_cols if specs_by_id[c].role == "mediator"]
        traps = [c for c in active_cols if specs_by_id[c].role == "symptom_trap"]
        targets = [c for c in active_cols if specs_by_id[c].role == "target"]

        # Order mediators via pairwise LiNGAM + lag orientation tournament
        if len(mediators) > 1:
            wins: Dict[str, float] = {m: 0.0 for m in mediators}
            for i in range(len(mediators)):
                for j in range(i + 1, len(mediators)):
                    u, v = mediators[i], mediators[j]
                    s_uv = self._orientation_score(Z_mat[u], Z_mat[v])
                    s_vu = self._orientation_score(Z_mat[v], Z_mat[u])
                    if s_uv >= s_vu:
                        wins[u] += 1.0 + abs(s_uv - s_vu)
                    else:
                        wins[v] += 1.0 + abs(s_vu - s_uv)
            mediators.sort(key=lambda m: wins[m], reverse=True)

        return tier0 + mediators + traps + targets

    def _fit_dag_single(
        self,
        df: pd.DataFrame,
        specs_by_id: Dict[str, VariableSpec],
        target_node: str,
    ) -> Tuple[nx.DiGraph, Dict[Tuple[str, str], Dict[str, float]]]:
        """Discover a single DAG via causal-ordered Markov-blanket pruning."""
        cols = [c for c in specs_by_id.keys() if c in df.columns]
        raw = df[cols].astype(float).copy()

        active_cols = [c for c in cols if raw[c].std() > 1e-7]
        if len(active_cols) < 2:
            return nx.DiGraph(), {}

        Z_mat = {}
        for c in active_cols:
            arr = raw[c].values
            Z_mat[c] = (arr - np.mean(arr)) / (np.std(arr) + 1e-8)

        causal_order = self._compute_causal_order(active_cols, Z_mat, specs_by_id)
        order_idx = {c: i for i, c in enumerate(causal_order)}

        n = len(df)
        g = nx.DiGraph()
        for c in cols:
            g.add_node(c)

        edge_candidates: Dict[Tuple[str, str], Dict[str, float]] = {}

        # Step 1: For each node, consider ONLY earlier nodes in causal order (never condition on descendants!)
        for dst in causal_order:
            y = Z_mat[dst]
            dst_spec = specs_by_id[dst]
            if dst_spec.role in ("exogenous", "event", "lever"):
                continue

            cand_parents = [
                src
                for src in causal_order
                if order_idx[src] < order_idx[dst] and self._is_tier_allowed(specs_by_id[src], dst_spec)
            ]
            if not cand_parents:
                continue

            # Screen with bivariate OR conditional partial correlation against already-strong parents
            # (keeps true smaller levers like db_pool_capacity even when deploy_bad_release dominates variance!)
            surviving: List[str] = []
            for src in cand_parents:
                r0, p0 = _partial_corr_test(Z_mat[src], y, np.empty((n, 0)))
                if abs(r0) >= 0.08 and p0 < 0.05:
                    surviving.append(src)

            if not surviving:
                continue

            # Conditional independence pruning across predecessors (Markov-blanket reduction)
            for src in surviving:
                others = [o for o in surviving if o != src]
                cond_others = [
                    o for o in others
                    if not (specs_by_id[o].role == "symptom_trap" and specs_by_id[src].role != "symptom_trap")
                ]

                independent = False
                best_r = 1.0
                worst_p = 0.0

                if cond_others:
                    Z_full = np.column_stack([Z_mat[o] for o in cond_others])
                    r_full, p_full = _partial_corr_test(Z_mat[src], y, Z_full, alpha_reg=3.0)
                    best_r, worst_p = r_full, p_full
                    if p_full > self.alpha_sig or abs(r_full) < 0.07:
                        independent = True

                if not independent and cond_others:
                    ranked_others = sorted(
                        cond_others,
                        key=lambda o: abs(np.corrcoef(Z_mat[o], y)[0, 1]),
                        reverse=True,
                    )[:4]
                    for o in ranked_others:
                        r_s, p_s = _partial_corr_test(Z_mat[src], y, Z_mat[o][:, None], alpha_reg=3.0)
                        if p_s > self.alpha_sig or abs(r_s) < 0.065:
                            independent = True
                            best_r, worst_p = r_s, p_s
                            break

                if not independent:
                    edge_candidates[(src, dst)] = {
                        "partial_r": best_r,
                        "p_value": worst_p,
                    }
                    g.add_edge(src, dst, **edge_candidates[(src, dst)])

        # Step 2: Estimate final standardized structural weights & best temporal lag per edge
        final_meta: Dict[Tuple[str, str], Dict[str, float]] = {}
        for dst in g.nodes():
            preds = list(g.predecessors(dst))
            if not preds or dst not in Z_mat:
                continue
            X_p = np.column_stack([Z_mat[p] for p in preds])
            y = Z_mat[dst]
            reg = Ridge(alpha=2.0).fit(X_p, y)
            for idx, src in enumerate(preds):
                w = float(reg.coef_[idx])
                if abs(w) < 0.05:
                    g.remove_edge(src, dst)
                    continue
                lag = self._estimate_dominant_lag(Z_mat[src], Z_mat[dst])
                final_meta[(src, dst)] = {
                    "weight": w,
                    "partial_r": float(g[src][dst].get("partial_r", w)),
                    "p_value": float(g[src][dst].get("p_value", 0.001)),
                    "lag": float(lag),
                }

        return g, final_meta

    @staticmethod
    def _orientation_score(u: np.ndarray, v: np.ndarray) -> float:
        """Combined temporal-lag asymmetry + DirectLiNGAM nonlinear independence score for u -> v."""
        # 1. Temporal precedence: u_{t-1} -> v_t vs v_{t-1} -> u_t
        if len(u) > 10:
            lag_uv = abs(float(np.corrcoef(u[:-1], v[1:])[0, 1]))
            lag_vu = abs(float(np.corrcoef(v[:-1], u[1:])[0, 1]))
            temporal_adv = lag_uv - lag_vu
        else:
            temporal_adv = 0.0

        # 2. Nonlinear independence of residual v - f(u) from u (lower dependence => better u -> v)
        res_uv = _residualize(v, u[:, None], alpha=3.0)
        res_vu = _residualize(u, v[:, None], alpha=3.0)
        dep_uv = abs(float(np.corrcoef(u ** 2, res_uv ** 2)[0, 1])) if np.std(res_uv) > 1e-8 else 1.0
        dep_vu = abs(float(np.corrcoef(v ** 2, res_vu ** 2)[0, 1])) if np.std(res_vu) > 1e-8 else 1.0
        lingam_adv = dep_vu - dep_uv

        return 1.2 * temporal_adv + lingam_adv

    @staticmethod
    def _estimate_dominant_lag(src: np.ndarray, dst: np.ndarray) -> int:
        best_lag = 0
        best_corr = abs(float(np.corrcoef(src, dst)[0, 1]))
        for lag in (1, 2):
            if len(src) > lag + 5:
                c = abs(float(np.corrcoef(src[:-lag], dst[lag:])[0, 1]))
                if c > best_corr + 0.03:
                    best_corr = c
                    best_lag = lag
        return best_lag

    def discover(
        self,
        df: pd.DataFrame,
        specs: Sequence[VariableSpec],
        target_node: str,
        recent_window: int = 240,
        n_bootstrap_override: Optional[int] = None,
    ) -> Tuple[nx.DiGraph, List[CausalEdge], bool, str, List[ConfounderWarning], float]:
        """Discover causal DAG with bootstrap edge stability and drift comparison."""
        t0 = time.perf_counter()
        specs_by_id = {s.id: s for s in specs}

        work_df = df.iloc[-recent_window:].reset_index(drop=True) if len(df) > recent_window else df.reset_index(drop=True)
        main_dag, main_meta = self._fit_dag_single(work_df, specs_by_id, target_node)

        # Bootstrap stability estimation across resampled blocks
        n_boot = n_bootstrap_override if n_bootstrap_override is not None else self.n_bootstrap
        edge_counts: Dict[Tuple[str, str], int] = {e: 0 for e in main_meta}
        n = len(work_df)
        for _ in range(n_boot):
            idx = self.rng.integers(0, n, size=n)
            boot_df = work_df.iloc[idx].reset_index(drop=True)
            _, boot_meta = self._fit_dag_single(boot_df, specs_by_id, target_node)
            for e in edge_counts:
                if e in boot_meta:
                    edge_counts[e] += 1

        # Drift comparison against earlier historical baseline slice if enough history exists
        baseline_meta: Dict[Tuple[str, str], Dict[str, float]] = {}
        if len(df) >= 130:
            split_idx = max(65, len(df) - 55)
            base_slice = df.iloc[:split_idx].reset_index(drop=True)
            _, baseline_meta = self._fit_dag_single(base_slice, specs_by_id, target_node)

        edges: List[CausalEdge] = []
        max_abs_w = max((abs(m["weight"]) for m in main_meta.values()), default=1.0)
        new_edges_desc: List[str] = []
        strengthened_desc: List[str] = []

        for (src, dst), meta in main_meta.items():
            conf = max(0.35, min(0.99, edge_counts[(src, dst)] / max(1, n_boot)))
            w = meta["weight"]
            norm_s = min(1.0, abs(w) / max(1e-6, max_abs_w))

            status: EdgeStatus = "stable"
            if baseline_meta:
                if (src, dst) not in baseline_meta:
                    status = "new_drift"
                    new_edges_desc.append(f"{src} -> {dst}")
                else:
                    prev_w = abs(baseline_meta[(src, dst)]["weight"])
                    if abs(w) > prev_w + 0.14:
                        status = "strengthened"
                        strengthened_desc.append(f"{src} -> {dst}")
                    elif abs(w) < prev_w - 0.18:
                        status = "weakened"

            direction_word = "amplifies" if w > 0 else "reduces"
            mech = f"{specs_by_id[src].label} {direction_word} {specs_by_id[dst].label} (beta={w:+.2f})"

            edges.append(
                CausalEdge(
                    source=src,
                    target=dst,
                    weight=round(w, 3),
                    normalized_strength=round(norm_s, 3),
                    lag=int(meta["lag"]),
                    confidence=round(conf, 2),
                    p_value=round(meta["p_value"], 5),
                    status=status,
                    mechanism=mech,
                )
            )

        # Sort edges by strength descending
        edges.sort(key=lambda e: abs(e.weight), reverse=True)

        # Residual confounding diagnostics across non-adjacent variables
        warnings = self._detect_residual_confounding(work_df, main_dag, specs_by_id)

        drift_detected = bool(new_edges_desc or strengthened_desc)
        if new_edges_desc:
            drift_summary = (
                f"Regime shift detected: newly activated causal link(s) {', '.join(new_edges_desc[:3])}."
            )
        elif strengthened_desc:
            drift_summary = (
                f"Causal amplification detected on {', '.join(strengthened_desc[:3])}."
            )
        else:
            drift_summary = "Causal graph topology is structurally consistent with historical baseline."

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return main_dag, edges, drift_detected, drift_summary, warnings, elapsed_ms

    @staticmethod
    def _detect_residual_confounding(
        df: pd.DataFrame,
        dag: nx.DiGraph,
        specs_by_id: Dict[str, VariableSpec],
    ) -> List[ConfounderWarning]:
        """Flag pairs whose structural residuals remain correlated (possible hidden confounder)."""
        warnings: List[ConfounderWarning] = []
        residuals: Dict[str, np.ndarray] = {}

        for node in dag.nodes():
            if node not in df.columns or df[node].std() < 1e-7:
                continue
            y = df[node].astype(float).values
            y = (y - np.mean(y)) / (np.std(y) + 1e-8)
            preds = [p for p in dag.predecessors(node) if p in df.columns and df[p].std() > 1e-7]
            if preds:
                X_p = np.column_stack(
                    [(df[p].astype(float).values - df[p].mean()) / (df[p].std() + 1e-8) for p in preds]
                )
                residuals[node] = _residualize(y, X_p, alpha=3.0)
            else:
                residuals[node] = y

        nodes = list(residuals.keys())
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                a, b = nodes[i], nodes[j]
                if dag.has_edge(a, b) or dag.has_edge(b, a):
                    continue
                if specs_by_id[a].role in ("exogenous", "event", "lever") and specs_by_id[b].role in (
                    "exogenous",
                    "event",
                    "lever",
                ):
                    continue
                rc = float(np.corrcoef(residuals[a], residuals[b])[0, 1])
                if abs(rc) > 0.28:
                    sev = "high" if abs(rc) > 0.48 else "medium"
                    warnings.append(
                        ConfounderWarning(
                            var_a=a,
                            var_b=b,
                            residual_corr=round(rc, 3),
                            severity=sev,
                            message=(
                                f"Residuals of {specs_by_id[a].label} and {specs_by_id[b].label} "
                                f"correlate ({rc:+.2f}); monitor for unmeasured shared driver."
                            ),
                        )
                    )
        return warnings[:4]

    @staticmethod
    def compute_early_warnings(
        df: pd.DataFrame,
        dag: nx.DiGraph,
        specs: Sequence[VariableSpec],
        target_node: str,
    ) -> List[EarlyWarningSignal]:
        """Compute lead-time early-warning metrics for causal ancestors of target_node."""
        if target_node not in dag or target_node not in df.columns or len(df) < 20:
            return []

        specs_by_id = {s.id: s for s in specs}
        y = df[target_node].astype(float).values
        if np.std(y) < 1e-8:
            return []

        signals: List[EarlyWarningSignal] = []
        for src in nx.ancestors(dag, target_node):
            if src not in df.columns or df[src].std() < 1e-8:
                continue
            spec = specs_by_id.get(src)
            if spec is None or spec.role == "symptom_trap":
                continue

            x = df[src].astype(float).values
            r0 = abs(float(np.corrcoef(x, y)[0, 1]))
            best_k = 0
            best_r = r0
            best_signed_r = float(np.corrcoef(x, y)[0, 1])

            for k in (1, 2, 3):
                if len(x) <= k + 8:
                    continue
                rk_signed = float(np.corrcoef(x[:-k], y[k:])[0, 1])
                rk = abs(rk_signed)
                if rk >= 0.22 and (rk > best_r - 0.04 or best_k == 0):
                    if rk >= best_r or best_k == 0:
                        best_r = rk
                        best_signed_r = rk_signed
                        best_k = k

            hops = int(nx.shortest_path_length(dag, source=src, target=target_node))
            lead_steps = best_k if best_k > 0 else (hops - 1 if hops >= 2 else 0)
            if lead_steps == 0 and hops < 2 and best_r < 0.25:
                continue

            lead_phrase = (
                f"leads {specs_by_id[target_node].label} by ~{lead_steps} step(s)"
                if lead_steps > 0
                else "direct real-time driver"
            )
            signals.append(
                EarlyWarningSignal(
                    variable=src,
                    label=spec.label,
                    lead_steps=lead_steps,
                    lead_corr=round(best_signed_r, 3),
                    path_hops=hops,
                    summary=f"{spec.label} ({hops} hop{'s' if hops > 1 else ''} upstream · {lead_phrase})",
                )
            )

        signals.sort(
            key=lambda s: (s.lead_steps > 0, s.path_hops >= 2, abs(s.lead_corr)),
            reverse=True,
        )
        return signals[:3]
