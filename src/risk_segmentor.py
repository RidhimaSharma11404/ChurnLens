"""Risk tier segmentation utilities for ChurnSight."""

from __future__ import annotations

import numpy as np
import pandas as pd

HIGH_THRESHOLD = 0.60
MEDIUM_THRESHOLD = 0.35

RISK_ORDER = ["High", "Medium", "Low"]
RISK_COLORS = {
    "High": "#EF4444",
    "Medium": "#F59E0B",
    "Low": "#10B981",
}


def assign_risk_tier(
    prob: float,
    high_threshold: float = HIGH_THRESHOLD,
    medium_threshold: float = MEDIUM_THRESHOLD,
) -> str:
    """Assign a single customer probability to High / Medium / Low risk."""
    if prob >= high_threshold:
        return "High"
    if prob >= medium_threshold:
        return "Medium"
    return "Low"


def segment_customers(
    df: pd.DataFrame,
    prob_col: str = "churn_probability",
    high_threshold: float = HIGH_THRESHOLD,
    medium_threshold: float = MEDIUM_THRESHOLD,
) -> pd.DataFrame:
    """Return a copy of `df` with `risk_tier` and `risk_priority` columns added."""
    out = df.copy()
    probs = out[prob_col].to_numpy(dtype=float)
    tiers = np.where(
        probs >= high_threshold,
        "High",
        np.where(probs >= medium_threshold, "Medium", "Low"),
    )
    out["risk_tier"] = tiers
    priority_map = {"High": 1, "Medium": 2, "Low": 3}
    out["risk_priority"] = out["risk_tier"].map(priority_map).astype(int)
    return out


def risk_tier_summary(
    df: pd.DataFrame,
    tier_col: str = "risk_tier",
    charge_col: str = "MonthlyCharges",
    prob_col: str = "churn_probability",
) -> pd.DataFrame:
    """Aggregate customer counts, MRR exposure, and average risk per tier."""
    rows = []
    total = max(len(df), 1)
    for tier in RISK_ORDER:
        sub = df[df[tier_col] == tier]
        count = len(sub)
        mrr = float(sub[charge_col].sum()) if charge_col in sub.columns else 0.0
        avg_prob = float(sub[prob_col].mean()) if count > 0 and prob_col in sub.columns else 0.0
        expected_mrr_risk = (
            float((sub[charge_col] * sub[prob_col]).sum())
            if count > 0 and charge_col in sub.columns and prob_col in sub.columns
            else 0.0
        )
        rows.append(
            {
                "risk_tier": tier,
                "customers": count,
                "share_pct": round(count / total * 100, 1),
                "avg_churn_prob": round(avg_prob, 4),
                "total_mrr": round(mrr, 2),
                "expected_mrr_at_risk": round(expected_mrr_risk, 2),
            }
        )
    return pd.DataFrame(rows)
