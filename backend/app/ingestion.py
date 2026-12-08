"""Heterogeneous time-series + discrete event ingestion & custom dataset loader."""

from __future__ import annotations

import io
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from .schemas import VariableSpec


def parse_custom_csv(
    raw_bytes: bytes,
    filename: str = "uploaded.csv",
) -> Tuple[pd.DataFrame, List[VariableSpec], List[Dict[str, float | int | str]]]:
    """Ingest heterogeneous CSV telemetry (continuous metrics + discrete events).

    Handles timestamp sorting, categorical/event encoding, missing-value
    imputation, and constructs VariableSpec metadata automatically.
    """
    text = raw_bytes.decode("utf-8", errors="replace")
    df = pd.read_csv(io.StringIO(text))
    if df.empty or len(df) < 25:
        raise ValueError("Dataset must contain at least 25 time-ordered rows.")
    if df.shape[1] < 3:
        raise ValueError("Dataset must contain at least 3 variables/columns.")

    # Identify and sort by time column if present
    time_col = None
    for candidate in ("timestamp", "time", "step", "date", "datetime", "tick"):
        matches = [c for c in df.columns if c.lower() == candidate]
        if matches:
            time_col = matches[0]
            break

    events: List[Dict[str, float | int | str]] = []
    drop_cols = []
    if time_col is not None:
        if pd.api.types.is_numeric_dtype(df[time_col]):
            df = df.sort_values(time_col).reset_index(drop=True)
        else:
            parsed = pd.to_datetime(df[time_col], errors="coerce")
            if parsed.notna().sum() > len(df) * 0.7:
                df = df.assign(_parsed_t=parsed).sort_values("_parsed_t").drop(columns=["_parsed_t"]).reset_index(drop=True)
        drop_cols.append(time_col)

    # Convert string/event columns into binary/numeric indicators where useful
    feature_df = pd.DataFrame(index=df.index)
    event_cols: set[str] = set()

    for col in df.columns:
        if col in drop_cols:
            continue
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            feature_df[col] = series.astype(float)
            event_cols.add(col)
        elif pd.api.types.is_numeric_dtype(series):
            cleaned = pd.to_numeric(series, errors="coerce").ffill().bfill()
            cleaned = cleaned.fillna(cleaned.median() if not np.isnan(cleaned.median()) else 0.0)
            if cleaned.std() > 1e-9:
                feature_df[col] = cleaned.astype(float)
                uniq = set(cleaned.unique().tolist())
                if uniq.issubset({0.0, 1.0}):
                    event_cols.add(col)
        else:
            # Categorical/text event column -> active non-empty event indicator
            lowered = series.astype(str).str.strip().str.lower()
            is_event = (~lowered.isin({"", "none", "nan", "null", "normal", "0", "false"})).astype(float)
            if is_event.std() > 1e-9:
                col_name = f"{col}_active"
                feature_df[col_name] = is_event
                event_cols.add(col_name)
                for idx in np.where(is_event.values > 0.5)[0][:40]:
                    events.append(
                        {
                            "step": int(idx),
                            "timestamp": f"Row {idx}",
                            "event_type": col,
                            "description": f"{col}={series.iloc[idx]}",
                        }
                    )

    if feature_df.shape[1] < 3:
        raise ValueError(
            "Need at least 3 non-constant numeric or event columns to discover causal structure."
        )

    # Cap at 14 columns for crisp graph visualization & fast discovery
    if feature_df.shape[1] > 14:
        feature_df = feature_df.iloc[:, :14]

    # Pick likely target column (last column or named failure/error/target/latency)
    cols = list(feature_df.columns)
    target_guess = cols[-1]
    for c in cols:
        lc = c.lower()
        if any(k in lc for k in ("fail", "error", "outage", "fault", "target", "breach")):
            target_guess = c
            break

    specs: List[VariableSpec] = []
    for c in cols:
        vmin = float(feature_df[c].min())
        vmax = float(feature_df[c].max())
        span = max(vmax - vmin, 1e-3)
        lc = c.lower()
        is_target = c == target_guess
        is_event = c in event_cols

        is_prob_col = is_target and vmin >= 0.0 and vmax <= 1.0 and any(
            k in lc for k in ("prob", "rate", "risk", "pct", "fail")
        )
        is_lever_name = any(
            k in lc for k in ("replica", "pool_cap", "ttl", "timeout", "limit", "cap", "coolant_pressure", "budget", "speed", "config")
        )
        is_non_lever = any(
            k in lc
            for k in (
                "traffic",
                "visitor",
                "demand",
                "ambient",
                "latency",
                "ticket",
                "abandon",
                "retry",
                "cpu",
                "alert",
                "friction",
                "queue",
                "saturation",
                "hit_pct",
                "hit_rate",
                "machine_temp",
            )
        )

        if is_target:
            role = "target"
            actionable = False
        elif is_event:
            role = "event"
            actionable = True
        elif is_lever_name and not is_non_lever:
            role = "lever"
            actionable = True
        elif is_non_lever:
            if any(k in lc for k in ("traffic", "visitor", "demand", "ambient")):
                role = "exogenous"
            elif any(k in lc for k in ("latency", "queue", "saturation", "hit_pct", "hit_rate", "friction", "machine_temp")):
                role = "mediator"
            else:
                role = "symptom_trap"
            actionable = False
        else:
            role = "mediator"
            actionable = True

        unit = "flag" if is_event else ("prob" if is_prob_col else "")
        min_b = 0.0 if (is_event or is_prob_col) else round(vmin - 0.1 * span, 4)
        max_b = 1.0 if (is_event or is_prob_col) else round(vmax + 0.15 * span, 4)

        specs.append(
            VariableSpec(
                id=c,
                label=c.replace("_", " ").title(),
                unit=unit,
                role=role,
                actionable=actionable,
                min_bound=min_b,
                max_bound=max_b,
                cost_per_pct_change=1.0,
                preferred_direction="decrease" if (is_target or is_event) else "either",
            )
        )

    # Attach step & timestamp for frontend charting
    out_df = feature_df.copy()
    out_df["step"] = np.arange(len(out_df))
    if time_col is not None:
        out_df["timestamp"] = df[time_col].astype(str).values
    else:
        out_df["timestamp"] = [f"T+{i:04d}" for i in range(len(out_df))]
    out_df["regime"] = f"custom:{filename}"

    return out_df, specs, events
