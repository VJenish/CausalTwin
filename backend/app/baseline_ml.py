"""Naive ML comparator proving correlation != intervention-based causality."""

from __future__ import annotations

from typing import List, Sequence
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

from .schemas import BaselineComparisonResponse, CorrelationVsCausalItem, VariableSpec
from .scm_engine import SCMEngine


class BaselineMLComparator:
    """Fits a standard predictive Random Forest & contrasts it with causal ATE."""

    @staticmethod
    def compare(
        df: pd.DataFrame,
        specs: Sequence[VariableSpec],
        scm: SCMEngine,
        target_node: str,
    ) -> BaselineComparisonResponse:
        feature_specs = [
            s for s in specs
            if s.id != target_node and s.id in df.columns and df[s.id].std() > 1e-8
        ]
        feature_cols = [s.id for s in feature_specs]
        if not feature_cols or target_node not in df.columns:
            return BaselineComparisonResponse(
                target_node=target_node,
                rf_r2_score=0.0,
                items=[],
                headline_insight="Insufficient variance to compare predictive ML and causal inference.",
            )

        X = df[feature_cols].astype(float).values
        y = df[target_node].astype(float).values

        rf = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42)
        rf.fit(X, y)
        rf_r2 = float(r2_score(y, rf.predict(X))) if np.std(y) > 1e-8 else 0.0
        importances = rf.feature_importances_

        raw_items = []
        for idx, spec in enumerate(feature_specs):
            col = spec.id
            corr = float(np.corrcoef(df[col].astype(float).values, y)[0, 1])
            if np.isnan(corr):
                corr = 0.0
            rf_imp = float(importances[idx])
            ate = scm.estimate_ate_10pct(
                df,
                node=col,
                target_node=target_node,
                preferred_direction=spec.preferred_direction,
            )
            raw_items.append(
                {
                    "spec": spec,
                    "pearson_corr": corr,
                    "rf_importance": rf_imp,
                    "naive_score": 0.5 * abs(corr) + 0.5 * rf_imp * 2.5,
                    "causal_ate": ate,
                }
            )

        # Rank by naive predictive score and by true causal ATE
        by_naive = sorted(raw_items, key=lambda r: r["naive_score"], reverse=True)
        naive_ranks = {r["spec"].id: i + 1 for i, r in enumerate(by_naive)}

        by_causal = sorted(raw_items, key=lambda r: abs(r["causal_ate"]), reverse=True)
        causal_ranks = {r["spec"].id: i + 1 for i, r in enumerate(by_causal)}

        items: List[CorrelationVsCausalItem] = []
        traps: List[str] = []
        top_causal_label = by_causal[0]["spec"].label if by_causal else ""

        for r in by_naive:
            spec = r["spec"]
            n_rank = naive_ranks[spec.id]
            c_rank = causal_ranks[spec.id]
            ate = r["causal_ate"]
            is_trap = (abs(r["pearson_corr"]) >= 0.45 or n_rank <= 3) and abs(ate) < 0.015

            if is_trap:
                traps.append(spec.label)
                diag = (
                    f"Spurious / downstream symptom: high predictive signal (r={r['pearson_corr']:+.2f}), "
                    f"but do()-intervention yields negligible failure reduction ({ate * 100:+.1f} pts)."
                )
            elif abs(ate) >= 0.025:
                diag = (
                    f"Verified causal driver: directed pathway to target with "
                    f"{ate * 100:+.1f} pts failure reduction per 15% shift."
                )
            elif spec.role == "exogenous":
                diag = "Exogenous driver (uncontrollable external demand/load)."
            else:
                diag = "Secondary or weak operational influence."

            items.append(
                CorrelationVsCausalItem(
                    variable=spec.id,
                    label=spec.label,
                    role=spec.role,
                    actionable=spec.actionable,
                    pearson_corr=round(r["pearson_corr"], 3),
                    rf_importance=round(r["rf_importance"], 3),
                    naive_rank=n_rank,
                    causal_ate_10pct=round(ate, 4),
                    causal_rank=c_rank,
                    is_spurious_trap=is_trap,
                    diagnosis=diag,
                )
            )

        if traps and top_causal_label:
            headline = (
                f"Naive Random Forest flags {', '.join(traps[:2])} due to strong correlation, "
                f"whereas CausalTwin isolates {top_causal_label} as the true actionable root cause."
            )
        elif top_causal_label:
            headline = f"CausalTwin confirms {top_causal_label} carries the strongest interventional leverage."
        else:
            headline = "System operating in steady state with minimal active failure drivers."

        return BaselineComparisonResponse(
            target_node=target_node,
            rf_r2_score=round(max(-1.0, min(1.0, rf_r2)), 3),
            items=items,
            headline_insight=headline,
        )
