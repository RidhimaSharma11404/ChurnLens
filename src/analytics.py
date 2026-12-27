"""Business analytics: Health Score, Threshold Tuner, Churn Trend & ROI Simulator."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.preprocess import ADDON_COLS


def compute_health_components(
    df: pd.DataFrame,
    prob_col: str = "churn_probability",
) -> pd.DataFrame:
    """Return the five 0-100 sub-scores plus the weighted composite health score."""
    probs = df[prob_col].to_numpy(dtype=float) if prob_col in df.columns else np.full(len(df), 0.25)
    churn_safety = np.clip((1.0 - probs) * 100.0, 0.0, 100.0)

    tenure = df["tenure"].to_numpy(dtype=float) if "tenure" in df.columns else np.zeros(len(df))
    tenure_loyalty = np.clip(tenure / 60.0 * 100.0, 0.0, 100.0)

    contract_map = {"Two year": 100.0, "One year": 72.0, "Month-to-month": 24.0}
    if "Contract" in df.columns:
        contract_stability = df["Contract"].map(contract_map).fillna(40.0).to_numpy(dtype=float)
    else:
        contract_stability = np.full(len(df), 50.0)

    addon_score = np.zeros(len(df), dtype=float)
    for col in ADDON_COLS:
        if col in df.columns:
            addon_score += (df[col] == "Yes").astype(float).to_numpy()
    # Protective add-ons count slightly more than entertainment
    for col in ("OnlineSecurity", "TechSupport"):
        if col in df.columns:
            addon_score += 0.5 * (df[col] == "Yes").astype(float).to_numpy()
    service_stickiness = np.clip(addon_score / 5.0 * 100.0, 0.0, 100.0)

    pay_map = {
        "Credit card (automatic)": 100.0,
        "Bank transfer (automatic)": 95.0,
        "Mailed check": 60.0,
        "Electronic check": 30.0,
    }
    if "PaymentMethod" in df.columns:
        payment_reliability = df["PaymentMethod"].map(pay_map).fillna(55.0).to_numpy(dtype=float)
    else:
        payment_reliability = np.full(len(df), 60.0)

    composite = (
        0.45 * churn_safety
        + 0.20 * tenure_loyalty
        + 0.15 * contract_stability
        + 0.12 * service_stickiness
        + 0.08 * payment_reliability
    )

    return pd.DataFrame(
        {
            "churn_safety": np.round(churn_safety, 1),
            "tenure_loyalty": np.round(tenure_loyalty, 1),
            "contract_stability": np.round(contract_stability, 1),
            "service_stickiness": np.round(service_stickiness, 1),
            "payment_reliability": np.round(payment_reliability, 1),
            "health_score": np.round(np.clip(composite, 0.0, 100.0), 1),
        },
        index=df.index,
    )


def compute_health_score(df: pd.DataFrame, prob_col: str = "churn_probability") -> pd.Series:
    """Return a 0-100 composite Customer Health Score series."""
    return compute_health_components(df, prob_col=prob_col)["health_score"]


def health_band(score: float) -> str:
    """Categorize a 0-100 health score."""
    if score >= 75:
        return "Thriving"
    if score >= 55:
        return "Stable"
    if score >= 35:
        return "At Risk"
    return "Critical"


def evaluate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    retention_benefit: float = 350.0,
    outreach_cost: float = 35.0,
    thresholds: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Compute classification metrics and expected business value across decision thresholds."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.10, 0.91, 0.02), 2)

    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    rows = []

    for thr in thresholds:
        y_pred = (y_prob_arr >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        flagged = int(tp + fp)
        # Business model: each TP saves retention_benefit - outreach_cost; each FP costs outreach_cost
        expected_net_value = tp * retention_benefit - flagged * outreach_cost
        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
                "accuracy": float(accuracy_score(y_true_arr, y_pred)),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
                "flagged": flagged,
                "expected_net_value": float(expected_net_value),
            }
        )
    return pd.DataFrame(rows)


def simulate_churn_trend(
    df: pd.DataFrame,
    months: int = 12,
    monthly_new_customers: int = 100,
    intervention_coverage: float = 0.80,
    effectiveness_pct: float = 35.0,
    target_tiers: tuple[str, ...] = ("High",),
) -> pd.DataFrame:
    """Project customer base and MRR over `months` with vs without targeted retention."""
    total_customers = float(len(df))
    arpu = float(df["MonthlyCharges"].mean()) if "MonthlyCharges" in df.columns else 65.0

    # Derive monthly hazard rate from annual/snapshot churn probabilities
    mean_prob = float(df["churn_probability"].mean()) if "churn_probability" in df.columns else 0.26
    baseline_monthly_hazard = 1.0 - (1.0 - np.clip(mean_prob, 0.01, 0.95)) ** (1.0 / 12.0)

    # Share of churn hazard attributable to targeted risk tiers
    if "risk_tier" in df.columns and "churn_probability" in df.columns:
        total_risk_mass = float(df["churn_probability"].sum())
        target_mask = df["risk_tier"].isin(target_tiers)
        target_risk_mass = float(df.loc[target_mask, "churn_probability"].sum())
        targeted_risk_share = target_risk_mass / max(total_risk_mass, 1e-6)
    else:
        targeted_risk_share = 0.55

    reduction_factor = targeted_risk_share * np.clip(intervention_coverage, 0.0, 1.0) * (
        np.clip(effectiveness_pct, 0.0, 100.0) / 100.0
    )
    retention_monthly_hazard = baseline_monthly_hazard * (1.0 - reduction_factor)

    base_cust = total_customers
    ret_cust = total_customers
    cum_rev_saved = 0.0

    records = [
        {
            "month": 0,
            "baseline_customers": round(base_cust),
            "retention_customers": round(ret_cust),
            "customers_saved": 0,
            "baseline_mrr": round(base_cust * arpu, 2),
            "retention_mrr": round(ret_cust * arpu, 2),
            "monthly_revenue_saved": 0.0,
            "cumulative_revenue_saved": 0.0,
        }
    ]

    for m in range(1, months + 1):
        base_cust = base_cust * (1.0 - baseline_monthly_hazard) + monthly_new_customers
        ret_cust = ret_cust * (1.0 - retention_monthly_hazard) + monthly_new_customers
        cust_saved = max(0.0, ret_cust - base_cust)
        rev_saved = cust_saved * arpu
        cum_rev_saved += rev_saved
        records.append(
            {
                "month": m,
                "baseline_customers": round(base_cust),
                "retention_customers": round(ret_cust),
                "customers_saved": round(cust_saved),
                "baseline_mrr": round(base_cust * arpu, 2),
                "retention_mrr": round(ret_cust * arpu, 2),
                "monthly_revenue_saved": round(rev_saved, 2),
                "cumulative_revenue_saved": round(cum_rev_saved, 2),
            }
        )

    return pd.DataFrame(records)


def simulate_roi(
    df: pd.DataFrame,
    arpu: float | None = None,
    gross_margin_pct: float = 70.0,
    intervention_cost: float = 45.0,
    success_rate_pct: float = 32.0,
    target_tiers: tuple[str, ...] = ("High",),
    horizon_months: int = 12,
) -> dict:
    """Compute 12-month retention ROI projection, cashflow series, and scenarios."""
    target_df = df[df["risk_tier"].isin(target_tiers)] if "risk_tier" in df.columns else df
    targeted_customers = int(len(target_df))

    if arpu is None:
        arpu = float(target_df["MonthlyCharges"].mean()) if targeted_customers > 0 else 65.0

    expected_churners = (
        float(target_df["churn_probability"].sum())
        if targeted_customers > 0 and "churn_probability" in target_df.columns
        else targeted_customers * 0.65
    )

    margin = np.clip(gross_margin_pct, 1.0, 100.0) / 100.0
    success_rate = np.clip(success_rate_pct, 0.0, 100.0) / 100.0

    total_cost = targeted_customers * intervention_cost
    customers_saved = expected_churners * success_rate
    monthly_value_per_saved = arpu * margin
    protected_revenue_total = customers_saved * arpu * horizon_months
    protected_gross_profit = customers_saved * monthly_value_per_saved * horizon_months
    net_benefit = protected_gross_profit - total_cost
    roi_pct = (net_benefit / total_cost * 100.0) if total_cost > 0 else 0.0

    # Monthly cashflow assuming campaign cost incurred upfront (month 1) and retention value accrues evenly
    monthly_benefit = customers_saved * monthly_value_per_saved
    cum_benefit = 0.0
    payback_month = None
    cashflow_rows = []
    for m in range(1, horizon_months + 1):
        cum_benefit += monthly_benefit
        cum_net = cum_benefit - total_cost
        if payback_month is None and cum_net >= 0:
            payback_month = m
        cashflow_rows.append(
            {
                "month": m,
                "campaign_cost": round(total_cost if m == 1 else 0.0, 2),
                "cumulative_cost": round(total_cost, 2),
                "monthly_protected_profit": round(monthly_benefit, 2),
                "cumulative_protected_profit": round(cum_benefit, 2),
                "cumulative_net_benefit": round(cum_net, 2),
            }
        )

    break_even_success_rate = (
        (total_cost / max(expected_churners * monthly_value_per_saved * horizon_months, 1e-6)) * 100.0
    )

    # Conservative / Base / Optimistic scenarios
    scenarios = []
    for label, sr_mult, cost_mult in [
        ("Conservative", 0.65, 1.15),
        ("Base Case", 1.00, 1.00),
        ("Optimistic", 1.35, 0.90),
    ]:
        sr_s = np.clip(success_rate * sr_mult, 0.0, 0.95)
        cost_s = targeted_customers * intervention_cost * cost_mult
        saved_s = expected_churners * sr_s
        gp_s = saved_s * monthly_value_per_saved * horizon_months
        net_s = gp_s - cost_s
        roi_s = (net_s / cost_s * 100.0) if cost_s > 0 else 0.0
        scenarios.append(
            {
                "scenario": label,
                "success_rate_pct": round(sr_s * 100.0, 1),
                "intervention_cost": round(intervention_cost * cost_mult, 2),
                "total_cost": round(cost_s, 2),
                "customers_saved": round(saved_s, 1),
                "protected_profit": round(gp_s, 2),
                "net_benefit": round(net_s, 2),
                "roi_pct": round(roi_s, 1),
            }
        )

    return {
        "targeted_customers": targeted_customers,
        "expected_churners": round(expected_churners, 1),
        "arpu": round(arpu, 2),
        "customers_saved": round(customers_saved, 1),
        "total_cost": round(total_cost, 2),
        "protected_revenue": round(protected_revenue_total, 2),
        "protected_gross_profit": round(protected_gross_profit, 2),
        "net_benefit": round(net_benefit, 2),
        "roi_pct": round(roi_pct, 1),
        "payback_month": payback_month,
        "break_even_success_rate_pct": round(break_even_success_rate, 1),
        "cashflow": pd.DataFrame(cashflow_rows),
        "scenarios": pd.DataFrame(scenarios),
    }


def roi_sensitivity_matrix(
    df: pd.DataFrame,
    arpu: float,
    gross_margin_pct: float = 70.0,
    target_tiers: tuple[str, ...] = ("High",),
    horizon_months: int = 12,
    success_rates: Iterable[float] = (10, 15, 20, 25, 30, 35, 40, 50),
    costs: Iterable[float] = (15, 25, 35, 45, 60, 75, 90),
) -> tuple[list[float], list[float], np.ndarray]:
    """Compute a 2D ROI (%) grid across intervention costs and retention success rates."""
    sr_list = list(success_rates)
    cost_list = list(costs)
    grid = np.zeros((len(cost_list), len(sr_list)), dtype=float)

    for i, cost in enumerate(cost_list):
        for j, sr in enumerate(sr_list):
            res = simulate_roi(
                df=df,
                arpu=arpu,
                gross_margin_pct=gross_margin_pct,
                intervention_cost=float(cost),
                success_rate_pct=float(sr),
                target_tiers=target_tiers,
                horizon_months=horizon_months,
            )
            grid[i, j] = res["roi_pct"]

    return sr_list, cost_list, grid
