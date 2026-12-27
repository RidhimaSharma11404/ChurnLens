"""Actionable retention recommender mapping SHAP drivers to business plays."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd


def _get(row: Mapping[str, Any], key: str, default: Any = None) -> Any:
    return row[key] if key in row else default


def recommend_actions(
    customer_row: Mapping[str, Any],
    top_shap_drivers: Sequence[dict] | None = None,
    max_actions: int = 4,
) -> list[dict]:
    """Map customer attributes and positive SHAP churn drivers to retention actions.

    Each returned dictionary contains:
      - driver: What triggered the recommendation
      - action: Concrete intervention
      - category: Contract / Pricing / Support / Onboarding / Billing / Loyalty
      - priority: Critical / High / Medium / Low
      - estimated_reduction_pct: Expected relative churn probability drop (pp)
      - estimated_cost: Estimated intervention cost ($)
      - rationale: Short business explanation
    """
    actions: list[dict] = []
    seen_categories: set[str] = set()

    # Build a set of positive SHAP feature names to boost driver-aligned actions
    shap_boost_names: dict[str, float] = {}
    if top_shap_drivers:
        for d in top_shap_drivers:
            val = float(d.get("shap_value", 0.0))
            if val > 0:
                shap_boost_names[str(d.get("feature", ""))] = val

    def _has_shap_hint(*substrings: str) -> float:
        score = 0.0
        for feat, val in shap_boost_names.items():
            if any(s.lower() in feat.lower() for s in substrings):
                score = max(score, val)
        return score

    def _add(
        driver: str,
        action: str,
        category: str,
        priority: str,
        reduction_pct: float,
        cost: float,
        rationale: str,
        shap_score: float = 0.0,
    ) -> None:
        if category in seen_categories:
            return
        seen_categories.add(category)
        actions.append(
            {
                "driver": driver,
                "action": action,
                "category": category,
                "priority": priority,
                "estimated_reduction_pct": reduction_pct,
                "estimated_cost": cost,
                "rationale": rationale,
                "_rank_score": shap_score * 100.0 + reduction_pct,
            }
        )

    contract = str(_get(customer_row, "Contract", ""))
    tenure = float(_get(customer_row, "tenure", 0) or 0)
    internet = str(_get(customer_row, "InternetService", ""))
    online_sec = str(_get(customer_row, "OnlineSecurity", ""))
    tech_support = str(_get(customer_row, "TechSupport", ""))
    payment = str(_get(customer_row, "PaymentMethod", ""))
    monthly_charges = float(_get(customer_row, "MonthlyCharges", 0) or 0)
    paperless = str(_get(customer_row, "PaperlessBilling", ""))
    senior = int(_get(customer_row, "SeniorCitizen", 0) or 0)

    if contract == "Month-to-month":
        _add(
            driver="Month-to-month contract",
            action="Offer 12-month contract upgrade with 15% loyalty discount or 1 free month",
            category="Contract",
            priority="Critical" if tenure <= 12 else "High",
            reduction_pct=18.0,
            cost=55.0,
            rationale="Moving customers off month-to-month billing yields the single largest churn reduction.",
            shap_score=_has_shap_hint("Contract_Month-to-month", "IsNewMonthToMonth"),
        )

    if internet != "No" and (online_sec == "No" or tech_support == "No"):
        missing = []
        if online_sec == "No":
            missing.append("Online Security")
        if tech_support == "No":
            missing.append("Tech Support")
        bundle = " + ".join(missing)
        _add(
            driver=f"Missing {bundle}",
            action=f"Grant 90-day complimentary {bundle} trial and schedule proactive check-in",
            category="Support",
            priority="High",
            reduction_pct=12.0,
            cost=25.0,
            rationale="Security & tech support add-ons increase stickiness and cut frustration-driven churn.",
            shap_score=_has_shap_hint("OnlineSecurity_No", "TechSupport_No", "HasFiberNoSupport"),
        )

    if payment == "Electronic check":
        _add(
            driver="Manual electronic check payment",
            action="Incentivize switch to Auto-Pay (credit card / bank) with a $10 one-time bill credit",
            category="Billing",
            priority="Medium",
            reduction_pct=7.5,
            cost=12.0,
            rationale="Auto-pay removes monthly friction and lowers involuntary and bill-shock cancellations.",
            shap_score=_has_shap_hint("PaymentMethod_Electronic check", "IsAutoPay"),
        )

    if internet == "Fiber optic" and monthly_charges >= 75:
        _add(
            driver=f"High Fiber bill (${monthly_charges:.2f}/mo)",
            action="Run personalized plan right-sizing review or bundle Streaming credit ($10/mo for 6m)",
            category="Pricing",
            priority="High",
            reduction_pct=11.0,
            cost=45.0,
            rationale="High-ARPU Fiber customers are sensitive to perceived value gaps vs competitor promos.",
            shap_score=_has_shap_hint("MonthlyCharges", "Fiber optic", "ChargePerService"),
        )

    if tenure <= 12:
        _add(
            driver=f"Early-tenure risk ({int(tenure)} months)",
            action="Trigger 30/60/90-day onboarding outreach with usage tips and priority support lane",
            category="Onboarding",
            priority="High",
            reduction_pct=9.5,
            cost=20.0,
            rationale="First-year customers have the steepest churn hazard before habits and loyalty form.",
            shap_score=_has_shap_hint("tenure", "TenureBucket_0-6m", "TenureBucket_7-12m"),
        )

    if senior == 1 and (tech_support == "No" or paperless == "Yes"):
        _add(
            driver="Senior accessibility & support friction",
            action="Offer dedicated concierge phone support and optional mailed paper statements",
            category="Accessibility",
            priority="Medium",
            reduction_pct=6.5,
            cost=18.0,
            rationale="Simplifying billing and support channels markedly improves senior customer retention.",
            shap_score=_has_shap_hint("SeniorCitizen", "PaperlessBilling"),
        )

    if not actions:
        _add(
            driver="Low structural risk / maintenance",
            action="Enroll in VIP loyalty perk (speed boost / anniversary credit) to lock in renewal",
            category="Loyalty",
            priority="Low",
            reduction_pct=3.5,
            cost=15.0,
            rationale="Keep satisfied accounts engaged ahead of upcoming contract renewal windows.",
            shap_score=0.0,
        )

    actions.sort(key=lambda x: x["_rank_score"], reverse=True)
    cleaned = []
    for item in actions[:max_actions]:
        row = {k: v for k, v in item.items() if k != "_rank_score"}
        cleaned.append(row)
    return cleaned


def top_action_label(customer_row: Mapping[str, Any]) -> str:
    """Return a concise single-line top retention action for tables and CSV exports."""
    recs = recommend_actions(customer_row, max_actions=1)
    return recs[0]["action"] if recs else "Monitor account"


def primary_driver_label(customer_row: Mapping[str, Any]) -> str:
    """Return a concise heuristic primary risk driver label for bulk tables."""
    recs = recommend_actions(customer_row, max_actions=1)
    return recs[0]["driver"] if recs else "Healthy account profile"


def enrich_with_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    """Append `primary_driver` and `recommended_action` columns to a DataFrame."""
    out = df.copy()
    drivers = []
    acts = []
    for row in out.to_dict(orient="records"):
        rec = recommend_actions(row, max_actions=1)[0]
        drivers.append(rec["driver"])
        acts.append(rec["action"])
    out["primary_driver"] = drivers
    out["recommended_action"] = acts
    return out
