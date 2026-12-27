"""ChurnLens — 7-Page Explainable Churn Intelligence Platform."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (  # noqa: E402
    compute_health_components,
    evaluate_thresholds,
    health_band,
    roi_sensitivity_matrix,
    simulate_churn_trend,
    simulate_roi,
)
from src.explain import StackingShapExplainer  # noqa: E402
from src.generate_data import ensure_dataset  # noqa: E402
from src.preprocess import (  # noqa: E402
    REQUIRED_INPUT_COLS,
    clean_raw_df,
    transform_for_inference,
    validate_scoring_df,
)
from src.recommender import enrich_with_recommendations, recommend_actions  # noqa: E402
from src.risk_segmentor import (  # noqa: E402
    HIGH_THRESHOLD,
    MEDIUM_THRESHOLD,
    RISK_COLORS,
    RISK_ORDER,
    assign_risk_tier,
    risk_tier_summary,
    segment_customers,
)

MODELS_DIR = PROJECT_ROOT / "models"
DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"

st.set_page_config(
    page_title="ChurnLens — Explainable Churn Intelligence",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling — Minimal Executive Dark Theme (High Contrast)
# ---------------------------------------------------------------------------
PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#161F30",
    plot_bgcolor="rgba(11,15,23,0.45)",
    font=dict(family="Inter, system-ui, sans-serif", color="#E2E8F0", size=12),
    title=dict(font=dict(color="#F8FAFC", size=15), x=0.02, xanchor="left"),
    margin=dict(l=24, r=24, t=52, b=30),
    legend=dict(font=dict(color="#CBD5E1")),
)

CUSTOM_CSS = """
<style>
    /* Eliminate white top Streamlit toolbar strip and enforce obsidian canvas */
    .stApp { background-color: #0B0F17; color: #F1F5F9; }
    header[data-testid="stHeader"] {
        background-color: #0B0F17 !important;
        border-bottom: 1px solid rgba(148,163,184,0.10);
    }
    .block-container { padding-top: 1.5rem; padding-bottom: 2.2rem; max-width: 1420px; }

    /* Sidebar — deep navy, crisp high-contrast labels */
    div[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid rgba(148,163,184,0.14);
    }
    div[data-testid="stSidebar"] label,
    div[data-testid="stSidebar"] p,
    div[data-testid="stSidebar"] span {
        color: #E2E8F0;
    }
    .cl-brand {
        font-size: 1.28rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        color: #F8FAFC;
        margin: 0;
        text-transform: uppercase;
    }
    .cl-brand-sub {
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.18em;
        color: #818CF8;
        margin: 0.15rem 0 0 0;
        text-transform: uppercase;
    }

    /* High-contrast labels for forms & tabs */
    label[data-testid="stWidgetLabel"] p,
    button[data-baseweb="tab"] p {
        color: #CBD5E1 !important;
        font-weight: 500;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #F8FAFC !important;
        font-weight: 700;
    }

    /* Subtle executive page header */
    .cs-hero {
        background: #161F30;
        border: 1px solid rgba(148,163,184,0.14);
        border-left: 4px solid #6366F1;
        border-radius: 12px;
        padding: 1.05rem 1.35rem;
        margin-bottom: 1.15rem;
    }
    .cs-hero h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.015em;
        color: #F8FAFC;
    }
    .cs-hero p {
        margin: 0.25rem 0 0 0;
        color: #94A3B8;
        font-size: 0.90rem;
    }

    /* Unified slate-navy KPI cards */
    .cs-kpi {
        background: #161F30;
        border: 1px solid rgba(148,163,184,0.14);
        border-radius: 10px;
        padding: 0.92rem 1.08rem;
        height: 100%;
    }
    .cs-kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .cs-kpi-val {
        font-size: 1.52rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 0.22rem;
        line-height: 1.18;
    }
    .cs-kpi-sub { font-size: 0.78rem; color: #94A3B8; margin-top: 0.24rem; }
    .cs-delta-pos {
        display: inline-block;
        padding: 0.14rem 0.52rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
        background: rgba(16,185,129,0.16);
        color: #34D399;
        border: 1px solid rgba(16,185,129,0.35);
    }
    .cs-delta-neg {
        display: inline-block;
        padding: 0.14rem 0.52rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
        background: rgba(239,68,68,0.16);
        color: #FCA5A5;
        border: 1px solid rgba(239,68,68,0.38);
    }

    /* Card-framed Plotly charts */
    div[data-testid="stPlotlyChart"] {
        background: #161F30;
        border: 1px solid rgba(148,163,184,0.14);
        border-radius: 10px;
        padding: 0.35rem 0.35rem 0.15rem 0.35rem;
        overflow: hidden;
    }

    /* Risk status banner & recommendation cards */
    .cs-banner {
        border-radius: 10px;
        padding: 0.72rem 1rem;
        font-weight: 700;
        font-size: 0.90rem;
        letter-spacing: 0.02em;
        margin: 0.65rem 0 0.9rem 0;
        text-align: center;
    }
    .cs-badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .cs-card {
        background: #161F30;
        border: 1px solid rgba(148,163,184,0.14);
        border-radius: 10px;
        padding: 0.92rem 1.08rem;
        margin-bottom: 0.68rem;
    }
    .cs-card h4 { margin: 0 0 0.25rem 0; color: #F8FAFC; font-size: 0.94rem; }
    .cs-card p { margin: 0; color: #CBD5E1; font-size: 0.84rem; line-height: 1.45; }
    .cs-muted { color: #94A3B8; font-size: 0.80rem; }
    hr { border-color: rgba(148,163,184,0.14) !important; margin: 1.1rem 0 !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="cs-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def render_kpi(
    label: str,
    value: str,
    sub: str = "",
    accent: str = "#6366F1",
    delta_pill: str | None = None,
    delta_positive: bool = True,
) -> None:
    if delta_pill is not None:
        cls = "cs-delta-pos" if delta_positive else "cs-delta-neg"
        footer_html = f'<div class="cs-kpi-sub"><span class="{cls}">{delta_pill}</span></div>'
    else:
        footer_html = f'<div class="cs-kpi-sub">{sub}</div>'
    st.markdown(
        f"""
        <div class="cs-kpi" style="border-top: 2px solid {accent};">
            <div class="cs-kpi-label">{label}</div>
            <div class="cs-kpi-val">{value}</div>
            {footer_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def tier_badge(tier: str) -> str:
    color = RISK_COLORS.get(tier, "#64748B")
    return f'<span class="cs-badge" style="background:{color}22; color:{color}; border:1px solid {color}55;">{tier} Risk</span>'


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(**PLOT_LAYOUT, height=height)
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.10)", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#CBD5E1"))
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.10)", tickfont=dict(color="#CBD5E1"), title_font=dict(color="#CBD5E1"))
    return fig


def build_shap_waterfall_fig(explanation: dict, title: str = "SHAP Feature Impact (Log-Odds)") -> go.Figure:
    df = explanation["contributions"].copy()
    df = df.sort_values("abs_shap", ascending=True)  # largest near top/end for clarity

    labels = ["Base Value (Avg)"] + df["display_name"].tolist()
    values = [explanation["base_logit"]] + df["shap_value"].tolist()
    measures = ["absolute"] + ["relative"] * len(df)

    other = explanation.get("other_contribution", 0.0)
    if abs(other) > 1e-4:
        labels.append("Other Features")
        values.append(other)
        measures.append("relative")

    labels.append("Final Log-Odds")
    values.append(explanation["pred_logit"])
    measures.append("total")

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures,
            y=labels,
            x=values,
            text=[f"{v:+.3f}" if m == "relative" else f"{v:.3f}" for v, m in zip(values, measures)],
            textposition="outside",
            connector=dict(line=dict(color="rgba(148,163,184,0.35)", width=1)),
            increasing=dict(marker=dict(color="#EF4444")),
            decreasing=dict(marker=dict(color="#10B981")),
            totals=dict(marker=dict(color="#6366F1")),
        )
    )
    fig.update_layout(
        title=f"{title}  |  Ensemble Prob: {explanation['actual_prob'] * 100:.1f}%",
        xaxis_title="Log-Odds Contribution (Red = Higher Churn Risk, Green = Lower Risk)",
        showlegend=False,
    )
    return style_fig(fig, height=max(390, 32 * len(labels)))


# ---------------------------------------------------------------------------
# Artifact & Data Loading
# ---------------------------------------------------------------------------
def artifacts_exist() -> bool:
    required = [
        MODELS_DIR / "churnsight_model.joblib",
        MODELS_DIR / "preprocessor.joblib",
        MODELS_DIR / "feature_names.json",
        MODELS_DIR / "metrics.json",
    ]
    return all(p.exists() for p in required)


@st.cache_resource(show_spinner=False)
def load_artifacts():
    model = joblib.load(MODELS_DIR / "churnsight_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    with open(MODELS_DIR / "feature_names.json", encoding="utf-8") as f:
        feature_names = json.load(f)
    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    explainer = StackingShapExplainer(model, feature_names)
    test_preds_path = MODELS_DIR / "test_predictions.csv"
    test_preds = pd.read_csv(test_preds_path) if test_preds_path.exists() else None
    return model, preprocessor, feature_names, metrics, explainer, test_preds


@st.cache_data(show_spinner=False)
def load_scored_dataset(_model, _preprocessor) -> tuple[pd.DataFrame, np.ndarray]:
    ensure_dataset(DATA_PATH)
    raw = pd.read_csv(DATA_PATH)
    cleaned = clean_raw_df(raw)
    _, X_matrix = transform_for_inference(cleaned, _preprocessor)
    probs = _model.predict_proba(X_matrix)[:, 1]
    scored = cleaned.copy()
    scored["churn_probability"] = probs
    scored = segment_customers(scored, "churn_probability", HIGH_THRESHOLD, MEDIUM_THRESHOLD)
    health_df = compute_health_components(scored, "churn_probability")
    for col in health_df.columns:
        scored[col] = health_df[col]
    scored["health_band"] = scored["health_score"].map(health_band)
    scored = enrich_with_recommendations(scored)
    if "Churn" in scored.columns:
        scored["churn_binary"] = (
            scored["Churn"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)
        )
    return scored, X_matrix


# ---------------------------------------------------------------------------
# Guard if model not yet trained
# ---------------------------------------------------------------------------
if not artifacts_exist():
    render_hero(
        "ChurnLens — Setup Required",
        "No trained model artifacts were found in models/.",
    )
    st.error("Run the training pipeline once to generate model artifacts and metrics:")
    st.code("python src/train.py", language="bash")
    st.stop()

model, preprocessor, feature_names, metrics, explainer, test_preds = load_artifacts()
scored_df, X_full = load_scored_dataset(model, preprocessor)

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="padding:0.2rem 0 0.35rem 0;">'
        '<p class="cl-brand">CHURNLENS</p>'
        '<p class="cl-brand-sub">Intelligence Platform</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    PAGES = [
        "Overview",
        "Customer Risk Table",
        "Bulk Scorer",
        "Model Performance",
        "Advanced Analytics",
        "What-if Simulator",
        "ROI Simulator",
    ]
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")

    st.divider()
    st.markdown("**Risk Tier Thresholds**")
    high_thr = st.slider("High Risk ≥", 0.45, 0.85, float(HIGH_THRESHOLD), 0.05)
    med_thr = st.slider("Medium Risk ≥", 0.15, min(0.55, high_thr - 0.05), float(min(MEDIUM_THRESHOLD, high_thr - 0.05)), 0.05)

    # Re-apply tier segmentation dynamically if user adjusts thresholds
    active_df = segment_customers(scored_df, "churn_probability", high_thr, med_thr)

    st.divider()
    stack_m = metrics["models"]["stacking"]
    st.markdown("**Model Snapshot**")
    st.caption(
        f"Stacking Ensemble (XGB + LGB → LR)\n\n"
        f"• ROC-AUC: **{stack_m['roc_auc']:.3f}**\n"
        f"• F1: **{stack_m['f1']:.3f}** | Recall: **{stack_m['recall']:.3f}**\n"
        f"• Customers: **{len(active_df):,}**"
    )
    st.caption("Built from scratch • Ridhima Sharma")


# ---------------------------------------------------------------------------
# PAGE 1: Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    render_hero(
        "ChurnLens — Explainable Churn Intelligence Platform",
        "Executive portfolio overview powered by a Stacking Ensemble (XGBoost + LightGBM → Logistic Regression) and SHAP explainability.",
    )

    total_customers = len(active_df)
    actual_churn_rate = active_df["churn_binary"].mean() * 100 if "churn_binary" in active_df.columns else active_df["churn_probability"].mean() * 100
    high_risk_df = active_df[active_df["risk_tier"] == "High"]
    expected_mrr_risk = float((active_df["MonthlyCharges"] * active_df["churn_probability"]).sum())
    avg_health = float(active_df["health_score"].mean())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi("Total Customers", f"{total_customers:,}", f"Avg bill ${active_df['MonthlyCharges'].mean():.2f}/mo", "#6366F1")
    with c2:
        render_kpi("Churn Rate", f"{actual_churn_rate:.1f}%", f"{int(active_df['churn_binary'].sum()) if 'churn_binary' in active_df.columns else 0:,} churned accounts", "#EF4444")
    with c3:
        render_kpi("Expected MRR at Risk", f"${expected_mrr_risk:,.0f}", f"${expected_mrr_risk * 12:,.0f} annualized", "#F59E0B")
    with c4:
        render_kpi("High-Risk Accounts", f"{len(high_risk_df):,}", f"{len(high_risk_df) / total_customers * 100:.1f}% of base (≥{high_thr:.0%})", "#DC2626")
    with c5:
        render_kpi("Avg Health Score", f"{avg_health:.1f} / 100", f"{(active_df['health_score'] >= 75).mean() * 100:.1f}% thriving", "#10B981")

    st.markdown("")
    col_l, col_r = st.columns((1.35, 1))

    with col_l:
        contract_order = ["Month-to-month", "One year", "Two year"]
        if "Churn" in active_df.columns:
            cg = (
                active_df.groupby(["Contract", "Churn"], as_index=False)
                .size()
                .rename(columns={"size": "customers"})
            )
            cg["Status"] = cg["Churn"].map({"No": "Retained", "Yes": "Churned"}).fillna(cg["Churn"])
            cg["Contract"] = pd.Categorical(cg["Contract"], contract_order, ordered=True)
            cg = cg.sort_values("Contract")
            fig_contract = px.bar(
                cg,
                x="Contract",
                y="customers",
                color="Status",
                barmode="group",
                text="customers",
                color_discrete_map={"Retained": "#10B981", "Churned": "#EF4444"},
                category_orders={"Contract": contract_order, "Status": ["Retained", "Churned"]},
                title="Retained vs Churned by Contract Type",
            )
            fig_contract.update_traces(textposition="outside")
            fig_contract.update_layout(yaxis_title="Customers", xaxis_title="", legend_title="")
        else:
            contract_stats = (
                active_df.groupby("Contract", as_index=False)
                .agg(customers=("customerID", "count"), avg_risk=("churn_probability", "mean"))
            )
            contract_stats["churn_pct"] = contract_stats["avg_risk"] * 100
            contract_stats["Contract"] = pd.Categorical(contract_stats["Contract"], contract_order, ordered=True)
            contract_stats = contract_stats.sort_values("Contract")
            fig_contract = px.bar(
                contract_stats,
                x="Contract",
                y="churn_pct",
                color="Contract",
                text=contract_stats["churn_pct"].map(lambda v: f"{v:.1f}%"),
                color_discrete_map={"Month-to-month": "#EF4444", "One year": "#F59E0B", "Two year": "#10B981"},
                title="Churn Risk by Contract Type",
            )
            fig_contract.update_traces(textposition="outside")
            fig_contract.update_layout(showlegend=False, yaxis_title="Avg Churn Prob (%)", xaxis_title="")
        st.plotly_chart(style_fig(fig_contract, 360), width="stretch")

    with col_r:
        tier_sum = risk_tier_summary(active_df)
        fig_tier = px.pie(
            tier_sum,
            names="risk_tier",
            values="customers",
            hole=0.58,
            color="risk_tier",
            color_discrete_map=RISK_COLORS,
            category_orders={"risk_tier": RISK_ORDER},
            title="Risk Tier Distribution",
        )
        fig_tier.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_fig(fig_tier, 360), width="stretch")

    b1, b2, b3 = st.columns(3)
    with b1:
        tenure_df = active_df.copy()
        tenure_df["cohort"] = pd.cut(
            tenure_df["tenure"], bins=[-1, 6, 12, 24, 48, 72, 999], labels=["0–6m", "7–12m", "13–24m", "25–48m", "49–72m", "72+m"]
        ).astype(str)
        y_col = "churn_binary" if "churn_binary" in tenure_df.columns else "churn_probability"
        cohort_stats = tenure_df.groupby("cohort", as_index=False).agg(rate=(y_col, "mean"), count=("customerID", "count"))
        cohort_stats = cohort_stats[cohort_stats["count"] > 0]
        cohort_stats["pct"] = cohort_stats["rate"] * 100
        fig_tenure = px.bar(cohort_stats, x="cohort", y="pct", title="Churn by Tenure Cohort", color="pct", color_continuous_scale="RdYlGn_r")
        fig_tenure.update_layout(coloraxis_showscale=False, yaxis_title="Churn Rate (%)", xaxis_title="")
        st.plotly_chart(style_fig(fig_tenure, 310), width="stretch")

    with b2:
        y_col = "churn_binary" if "churn_binary" in active_df.columns else "churn_probability"
        pay_stats = active_df.groupby("PaymentMethod", as_index=False).agg(rate=(y_col, "mean"))
        pay_stats["pct"] = pay_stats["rate"] * 100
        pay_stats = pay_stats.sort_values("pct", ascending=True)
        fig_pay = px.bar(pay_stats, y="PaymentMethod", x="pct", orientation="h", title="Churn by Payment Method", color="pct", color_continuous_scale="OrRd")
        fig_pay.update_layout(coloraxis_showscale=False, xaxis_title="Churn Rate (%)", yaxis_title="")
        st.plotly_chart(style_fig(fig_pay, 310), width="stretch")

    with b3:
        if "Churn" in active_df.columns:
            fig_charge = px.histogram(
                active_df,
                x="MonthlyCharges",
                color="Churn",
                barmode="overlay",
                nbins=30,
                opacity=0.68,
                color_discrete_map={"Yes": "#EF4444", "No": "#10B981"},
                title="Monthly Charges Distribution",
            )
            fig_charge.update_layout(xaxis_title="Monthly Charges ($)", yaxis_title="Customers")
            st.plotly_chart(style_fig(fig_charge, 310), width="stretch")

    st.markdown("### Risk Tier Financial Exposure")
    tier_display = tier_sum.copy()
    tier_display.columns = ["Risk Tier", "Customers", "Share (%)", "Avg Churn Prob", "Total MRR ($)", "Expected MRR at Risk ($)"]
    st.dataframe(
        tier_display.style.format(
            {
                "Customers": "{:,}",
                "Share (%)": "{:.1f}%",
                "Avg Churn Prob": "{:.1%}",
                "Total MRR ($)": "${:,.2f}",
                "Expected MRR at Risk ($)": "${:,.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# PAGE 2: Customer Risk Table + SHAP Deep Dive
# ---------------------------------------------------------------------------
elif page == "Customer Risk Table":
    render_hero(
        "Customer Risk Table & SHAP Deep Dive",
        "Filter high-risk customers, inspect per-customer SHAP waterfall explanations, and review tailored retention plays.",
    )

    f1, f2, f3, f4 = st.columns((1.1, 1.1, 1.1, 1.4))
    with f1:
        sel_tiers = st.multiselect("Risk Tier", RISK_ORDER, default=["High", "Medium"])
    with f2:
        contracts = sorted(active_df["Contract"].dropna().unique().tolist())
        sel_contracts = st.multiselect("Contract", contracts, default=contracts)
    with f3:
        internets = sorted(active_df["InternetService"].dropna().unique().tolist())
        sel_internets = st.multiselect("Internet Service", internets, default=internets)
    with f4:
        search_id = st.text_input("Search Customer ID", placeholder="e.g. 7590-")

    prob_range = st.slider("Churn Probability Range", 0.0, 1.0, (0.0, 1.0), 0.02)

    filtered = active_df[
        active_df["risk_tier"].isin(sel_tiers if sel_tiers else RISK_ORDER)
        & active_df["Contract"].isin(sel_contracts if sel_contracts else contracts)
        & active_df["InternetService"].isin(sel_internets if sel_internets else internets)
        & active_df["churn_probability"].between(prob_range[0], prob_range[1])
    ]
    if search_id.strip():
        filtered = filtered[filtered["customerID"].str.contains(search_id.strip(), case=False, na=False)]

    filtered = filtered.sort_values("churn_probability", ascending=False)
    st.caption(f"Showing **{len(filtered):,}** of **{len(active_df):,}** customers.")

    table_cols = [
        "customerID",
        "risk_tier",
        "churn_probability",
        "health_score",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "InternetService",
        "PaymentMethod",
        "primary_driver",
    ]
    display_table = filtered[table_cols].head(500).copy()
    display_table.columns = [
        "Customer ID",
        "Risk Tier",
        "Churn Prob",
        "Health",
        "Contract",
        "Tenure (m)",
        "Monthly ($)",
        "Internet",
        "Payment",
        "Primary Driver",
    ]
    st.dataframe(
        display_table.style.format(
            {"Churn Prob": "{:.1%}", "Health": "{:.1f}", "Monthly ($)": "${:.2f}"}
        ),
        width="stretch",
        hide_index=True,
        height=310,
    )

    st.divider()
    st.markdown("### 🔎 Per-Customer SHAP Deep Dive")
    if len(filtered) == 0:
        st.warning("No customers match the current filters.")
    else:
        top_ids = filtered["customerID"].head(200).tolist()
        selected_id = st.selectbox("Select Customer to Explain", top_ids, index=0)
        row_idx = int(active_df.index[active_df["customerID"] == selected_id][0])
        pos_idx = active_df.index.get_loc(row_idx)
        cust_row = active_df.loc[row_idx]
        cust_prob = float(cust_row["churn_probability"])

        explanation = explainer.explain_instance(X_full[pos_idx], actual_prob=cust_prob, top_k=10)

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_kpi("Customer ID", str(cust_row["customerID"]), f"{cust_row['Contract']} • {int(cust_row['tenure'])}m tenure", "#6366F1")
        with p2:
            render_kpi("Churn Probability", f"{cust_prob * 100:.1f}%", f"{cust_row['risk_tier']} Risk Tier", RISK_COLORS[cust_row["risk_tier"]])
        with p3:
            render_kpi("Health Score", f"{cust_row['health_score']:.1f} / 100", str(cust_row["health_band"]), "#10B981")
        with p4:
            render_kpi("Monthly Charges", f"${cust_row['MonthlyCharges']:.2f}", f"Total ${cust_row['TotalCharges']:,.2f}", "#F59E0B")

        left_s, right_s = st.columns((1.45, 1))
        with left_s:
            st.plotly_chart(build_shap_waterfall_fig(explanation), width="stretch")
            mw = explanation["meta_weights"]
            st.caption(
                f"SHAP combines exact TreeExplainer values weighted by the Logistic Regression meta-learner "
                f"(XGBoost: {mw['xgb']:.1%}, LightGBM: {mw['lgb']:.1%})."
            )

        with right_s:
            st.markdown("#### Recommended Retention Actions")
            recs = recommend_actions(cust_row.to_dict(), top_shap_drivers=explanation["top_positive"], max_actions=4)
            for rec in recs:
                p_color = {"Critical": "#EF4444", "High": "#F59E0B", "Medium": "#6366F1", "Low": "#10B981"}.get(rec["priority"], "#64748B")
                st.markdown(
                    f"""
                    <div class="cs-card" style="border-left: 4px solid {p_color};">
                        <h4>{rec['action']}</h4>
                        <p><strong>Driver:</strong> {rec['driver']}<br/>
                        <strong>Est. Impact:</strong> −{rec['estimated_reduction_pct']:.1f} pp risk &nbsp;•&nbsp;
                        <strong>Est. Cost:</strong> ${rec['estimated_cost']:.0f} &nbsp;•&nbsp;
                        <strong>Priority:</strong> <span style="color:{p_color}; font-weight:600;">{rec['priority']}</span></p>
                        <p class="cs-muted" style="margin-top:0.25rem;">{rec['rationale']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# PAGE 3: Bulk Scorer
# ---------------------------------------------------------------------------
elif page == "Bulk Scorer":
    render_hero(
        "Bulk CSV Customer Scorer",
        "Upload a customer base CSV to score every account with the Stacking Ensemble, risk tier, health score, and retention action.",
    )

    sample_cols = ["customerID"] + REQUIRED_INPUT_COLS
    sample_csv = active_df[sample_cols].head(100).to_csv(index=False).encode("utf-8")

    top_a, top_b = st.columns((1.5, 1))
    with top_a:
        uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
    with top_b:
        st.markdown("&nbsp;")
        st.download_button(
            "⬇️ Download Sample CSV (100 rows)",
            data=sample_csv,
            file_name="churnlens_sample_customers.csv",
            mime="text/csv",
            width="stretch",
        )
        score_demo = st.button("⚡ Score Full Demo Dataset", width="stretch")

    target_raw = None
    if uploaded is not None:
        target_raw = pd.read_csv(uploaded)
    elif score_demo:
        target_raw = pd.read_csv(DATA_PATH)

    if target_raw is not None:
        ok, missing_cols = validate_scoring_df(target_raw)
        if not ok:
            st.error(f"Uploaded CSV is missing required columns: `{', '.join(missing_cols)}`")
            st.info(f"Required columns: `{', '.join(REQUIRED_INPUT_COLS)}`")
        else:
            with st.spinner(f"Scoring {len(target_raw):,} customers..."):
                cleaned = clean_raw_df(target_raw)
                _, X_batch = transform_for_inference(cleaned, preprocessor)
                probs = model.predict_proba(X_batch)[:, 1]
                out = cleaned.copy()
                out["churn_probability"] = np.round(probs, 4)
                out = segment_customers(out, "churn_probability", high_thr, med_thr)
                out["health_score"] = compute_health_components(out, "churn_probability")["health_score"]
                out = enrich_with_recommendations(out)
                out = out.sort_values("churn_probability", ascending=False)

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi("Scored Customers", f"{len(out):,}", "100% processed", "#6366F1")
            with k2:
                render_kpi("High-Risk Count", f"{(out['risk_tier'] == 'High').sum():,}", f"{(out['risk_tier'] == 'High').mean() * 100:.1f}% of upload", "#EF4444")
            with k3:
                render_kpi("Avg Churn Prob", f"{out['churn_probability'].mean() * 100:.1f}%", f"Avg Health {out['health_score'].mean():.1f}", "#F59E0B")
            with k4:
                exp_risk = float((out["MonthlyCharges"] * out["churn_probability"]).sum())
                render_kpi("MRR at Risk", f"${exp_risk:,.0f}", f"${exp_risk * 12:,.0f} annualized", "#10B981")

            c_l, c_r = st.columns((1, 1.8))
            with c_l:
                bsum = risk_tier_summary(out)
                fig_bs = px.bar(
                    bsum,
                    x="risk_tier",
                    y="customers",
                    color="risk_tier",
                    color_discrete_map=RISK_COLORS,
                    category_orders={"risk_tier": RISK_ORDER},
                    title="Scored Risk Tier Breakdown",
                    text="customers",
                )
                fig_bs.update_traces(textposition="outside")
                fig_bs.update_layout(showlegend=False, xaxis_title="", yaxis_title="Customers")
                st.plotly_chart(style_fig(fig_bs, 310), width="stretch")

            with c_r:
                st.markdown("#### Preview Scored Output")
                preview_cols = [
                    "customerID",
                    "risk_tier",
                    "churn_probability",
                    "health_score",
                    "Contract",
                    "MonthlyCharges",
                    "primary_driver",
                    "recommended_action",
                ]
                st.dataframe(out[preview_cols].head(200), width="stretch", hide_index=True, height=270)

            csv_out = out.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Scored Results CSV",
                data=csv_out,
                file_name="churnlens_scored_results.csv",
                mime="text/csv",
                type="primary",
            )
    else:
        st.info("Upload a CSV above or click **Score Full Demo Dataset** to preview batch scoring.")


# ---------------------------------------------------------------------------
# PAGE 4: Model Performance
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    render_hero(
        "Model Performance & Explainability",
        "Held-out test evaluation comparing XGBoost, LightGBM, and the Optuna-tuned Stacking Ensemble.",
    )

    m_stack = metrics["models"]["stacking"]
    m_xgb = metrics["models"]["xgboost"]
    m_lgb = metrics["models"]["lightgbm"]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi("ROC-AUC", f"{m_stack['roc_auc']:.3f}", f"PR-AUC {m_stack['pr_auc']:.3f}", "#6366F1")
    with c2:
        render_kpi("F1 Score", f"{m_stack['f1']:.3f}", f"@ threshold {m_stack['threshold']:.2f}", "#10B981")
    with c3:
        render_kpi("Precision", f"{m_stack['precision']:.3f}", "Flagged accuracy", "#F59E0B")
    with c4:
        render_kpi("Recall", f"{m_stack['recall']:.3f}", "Churners caught", "#EF4444")
    with c5:
        render_kpi("Accuracy", f"{m_stack['accuracy']:.3f}", f"Brier {m_stack['brier_score']:.3f}", "#38BDF8")

    st.markdown("#### Model Comparison (Held-Out Test Set)")
    comp_df = pd.DataFrame(
        [
            {"Model": "Stacking Ensemble (XGB + LGB → LR)", "Threshold": m_stack["threshold"], "ROC-AUC": m_stack["roc_auc"], "PR-AUC": m_stack["pr_auc"], "F1": m_stack["f1"], "Precision": m_stack["precision"], "Recall": m_stack["recall"], "Accuracy": m_stack["accuracy"], "Brier": m_stack["brier_score"]},
            {"Model": "XGBoost (Optuna)", "Threshold": m_xgb["threshold"], "ROC-AUC": m_xgb["roc_auc"], "PR-AUC": m_xgb["pr_auc"], "F1": m_xgb["f1"], "Precision": m_xgb["precision"], "Recall": m_xgb["recall"], "Accuracy": m_xgb["accuracy"], "Brier": m_xgb["brier_score"]},
            {"Model": "LightGBM (Optuna)", "Threshold": m_lgb["threshold"], "ROC-AUC": m_lgb["roc_auc"], "PR-AUC": m_lgb["pr_auc"], "F1": m_lgb["f1"], "Precision": m_lgb["precision"], "Recall": m_lgb["recall"], "Accuracy": m_lgb["accuracy"], "Brier": m_lgb["brier_score"]},
        ]
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    r1, r2 = st.columns(2)
    curves = metrics["curves"]
    with r1:
        fig_roc = go.Figure()
        for key, label, color in [
            ("stacking", f"Stacking (AUC={m_stack['roc_auc']:.3f})", "#6366F1"),
            ("xgboost", f"XGBoost (AUC={m_xgb['roc_auc']:.3f})", "#10B981"),
            ("lightgbm", f"LightGBM (AUC={m_lgb['roc_auc']:.3f})", "#F59E0B"),
        ]:
            fig_roc.add_trace(go.Scatter(x=curves[key]["fpr"], y=curves[key]["tpr"], name=label, mode="lines", line=dict(color=color, width=2.6)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", mode="lines", line=dict(color="#64748B", dash="dash")))
        fig_roc.update_layout(title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", legend=dict(x=0.52, y=0.08))
        st.plotly_chart(style_fig(fig_roc, 360), width="stretch")

    with r2:
        fig_pr = go.Figure()
        for key, label, color in [
            ("stacking", f"Stacking (PR-AUC={m_stack['pr_auc']:.3f})", "#6366F1"),
            ("xgboost", f"XGBoost (PR-AUC={m_xgb['pr_auc']:.3f})", "#10B981"),
            ("lightgbm", f"LightGBM (PR-AUC={m_lgb['pr_auc']:.3f})", "#F59E0B"),
        ]:
            fig_pr.add_trace(go.Scatter(x=curves[key]["recall"], y=curves[key]["precision"], name=label, mode="lines", line=dict(color=color, width=2.6)))
        fig_pr.update_layout(title="Precision-Recall Curves", xaxis_title="Recall", yaxis_title="Precision", legend=dict(x=0.05, y=0.12))
        st.plotly_chart(style_fig(fig_pr, 360), width="stretch")

    b1, b2 = st.columns((1, 1.35))
    with b1:
        cm = m_stack["confusion_matrix"]
        z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = go.Figure(
            go.Heatmap(
                z=z,
                x=["Predicted Stay", "Predicted Churn"],
                y=["Actual Stay", "Actual Churn"],
                colorscale="Blues",
                text=[[f"TN: {cm['tn']}", f"FP: {cm['fp']}"], [f"FN: {cm['fn']}", f"TP: {cm['tp']}"]],
                texttemplate="%{text}",
                textfont=dict(size=15),
                showscale=False,
            )
        )
        fig_cm.update_layout(title=f"Confusion Matrix (Stacking @ {m_stack['threshold']:.2f})")
        st.plotly_chart(style_fig(fig_cm, 360), width="stretch")

    with b2:
        gshap = pd.DataFrame(metrics["global_shap"]).head(15).sort_values("mean_abs_shap", ascending=True)
        fig_gs = px.bar(
            gshap,
            x="mean_abs_shap",
            y="display_name",
            orientation="h",
            title="Top 15 Global Churn Drivers (Mean |SHAP|)",
            color="mean_abs_shap",
            color_continuous_scale="Viridis",
        )
        fig_gs.update_layout(coloraxis_showscale=False, xaxis_title="Mean |SHAP Value| (Log-Odds)", yaxis_title="")
        st.plotly_chart(style_fig(fig_gs, 360), width="stretch")

    st.markdown("#### Model Architecture")
    arch_c1, arch_c2, arch_c3, arch_c4, arch_c5 = st.columns(5)
    with arch_c1:
        render_kpi("Base Learners", "XGB + LGB", "Gradient boosted trees", "#6366F1")
    with arch_c2:
        render_kpi("Meta-Learner", "LogReg", f"XGB {metrics['meta_learner_weights']['xgb']:.2f} / LGB {metrics['meta_learner_weights']['lgb']:.2f}", "#818CF8")
    with arch_c3:
        render_kpi("Optimization", "Optuna TPE", f"{metrics['optuna_trials_per_model']} trials / model", "#10B981")
    with arch_c4:
        render_kpi("Resampling", "SMOTE", f"{metrics['n_train']:,} → {metrics['n_train_smote']:,} rows", "#F59E0B")
    with arch_c5:
        render_kpi("Explainability", "SHAP Tree", "Meta-weighted exact", "#38BDF8")

    with st.expander("View Optuna Best Hyperparameters & Training Metadata"):
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("**XGBoost Best Params**")
            st.json(metrics["best_params"]["xgb"])
        with col_p2:
            st.markdown("**LightGBM Best Params**")
            st.json(metrics["best_params"]["lgb"])
        st.caption(
            f"Meta-learner weights — XGBoost: {metrics['meta_learner_weights']['xgb']:.3f}, "
            f"LightGBM: {metrics['meta_learner_weights']['lgb']:.3f} | "
            f"Train rows: {metrics['n_train']:,} (SMOTE → {metrics['n_train_smote']:,}) | "
            f"Test rows: {metrics['n_test']:,} | Features: {metrics['n_features']}"
        )


# ---------------------------------------------------------------------------
# PAGE 5: Advanced Analytics
# ---------------------------------------------------------------------------
elif page == "Advanced Analytics":
    render_hero(
        "Advanced Analytics",
        "Composite Customer Health Scoring, Decision Threshold Tuning, and 12-Month Churn Trend Simulation.",
    )

    tab1, tab2, tab3 = st.tabs(["💚 Customer Health Score", "🎚️ Threshold Tuner", "📈 Churn Trend Simulation"])

    # --- Tab 1: Health Score ---
    with tab1:
        h1, h2, h3, h4 = st.columns(4)
        with h1:
            render_kpi("Mean Health Score", f"{active_df['health_score'].mean():.1f}", "0–100 composite index", "#10B981")
        with h2:
            render_kpi("Thriving (≥75)", f"{(active_df['health_score'] >= 75).sum():,}", f"{(active_df['health_score'] >= 75).mean() * 100:.1f}%", "#22C55E")
        with h3:
            render_kpi("At Risk (35–54)", f"{active_df['health_score'].between(35, 54.99).sum():,}", "Needs check-in", "#F59E0B")
        with h4:
            render_kpi("Critical (<35)", f"{(active_df['health_score'] < 35).sum():,}", "Immediate outreach", "#EF4444")

        hc1, hc2 = st.columns(2)
        with hc1:
            fig_hdist = px.histogram(
                active_df,
                x="health_score",
                color="risk_tier",
                nbins=32,
                color_discrete_map=RISK_COLORS,
                category_orders={"risk_tier": RISK_ORDER},
                title="Customer Health Score Distribution",
            )
            fig_hdist.update_layout(xaxis_title="Health Score (0–100)", yaxis_title="Customers")
            st.plotly_chart(style_fig(fig_hdist, 340), width="stretch")

        with hc2:
            comp_means = pd.DataFrame(
                {
                    "Component": ["Churn Safety (45%)", "Tenure Loyalty (20%)", "Contract Stability (15%)", "Service Stickiness (12%)", "Payment Reliability (8%)"],
                    "Avg Score": [
                        active_df["churn_safety"].mean(),
                        active_df["tenure_loyalty"].mean(),
                        active_df["contract_stability"].mean(),
                        active_df["service_stickiness"].mean(),
                        active_df["payment_reliability"].mean(),
                    ],
                }
            )
            fig_comp = px.bar(comp_means, x="Avg Score", y="Component", orientation="h", title="Health Score Component Averages", color="Avg Score", color_continuous_scale="Tealgrn")
            fig_comp.update_layout(coloraxis_showscale=False, xaxis_range=[0, 100], yaxis_title="")
            st.plotly_chart(style_fig(fig_comp, 340), width="stretch")

        sample_sc = active_df.sample(min(1200, len(active_df)), random_state=42)
        fig_sc = px.scatter(
            sample_sc,
            x="health_score",
            y="churn_probability",
            color="risk_tier",
            color_discrete_map=RISK_COLORS,
            opacity=0.65,
            hover_data=["customerID", "Contract", "tenure", "MonthlyCharges"],
            title="Health Score vs Churn Probability",
        )
        fig_sc.update_layout(xaxis_title="Composite Health Score (0–100)", yaxis_title="Churn Probability")
        st.plotly_chart(style_fig(fig_sc, 330), width="stretch")

        st.markdown("#### Bottom 15 Accounts (Lowest Health Score)")
        low_cols = ["customerID", "health_score", "churn_probability", "risk_tier", "Contract", "tenure", "MonthlyCharges", "primary_driver"]
        st.dataframe(active_df.sort_values("health_score").head(15)[low_cols], width="stretch", hide_index=True)

    # --- Tab 2: Threshold Tuner ---
    with tab2:
        if test_preds is None:
            st.warning("Test predictions file (`models/test_predictions.csv`) not found. Re-run `python src/train.py`.")
        else:
            tc1, tc2, tc3 = st.columns(3)
            with tc1:
                sel_thr = st.slider("Decision Threshold", 0.10, 0.90, float(m_stack["threshold"] if "m_stack" in locals() else metrics["default_threshold"]), 0.02)
            with tc2:
                ret_benefit = st.number_input("Value of Saving 1 Churner ($)", min_value=50.0, max_value=5000.0, value=380.0, step=20.0)
            with tc3:
                out_cost = st.number_input("Outreach Cost per Flagged Customer ($)", min_value=1.0, max_value=500.0, value=35.0, step=5.0)

            thr_df = evaluate_thresholds(
                test_preds["y_true"].to_numpy(),
                test_preds["y_prob_stack"].to_numpy(),
                retention_benefit=ret_benefit,
                outreach_cost=out_cost,
            )
            cur = thr_df.iloc[(thr_df["threshold"] - sel_thr).abs().argsort()[:1]].iloc[0]
            best_f1 = thr_df.loc[thr_df["f1"].idxmax()]
            best_val = thr_df.loc[thr_df["expected_net_value"].idxmax()]

            k1, k2, k3, k4, k5 = st.columns(5)
            with k1:
                render_kpi("Precision", f"{cur['precision']:.3f}", f"{int(cur['flagged'])} flagged", "#F59E0B")
            with k2:
                render_kpi("Recall", f"{cur['recall']:.3f}", f"{int(cur['tp'])} TP / {int(cur['fn'])} FN", "#EF4444")
            with k3:
                render_kpi("F1 Score", f"{cur['f1']:.3f}", f"Best {best_f1['f1']:.3f} @ {best_f1['threshold']:.2f}", "#10B981")
            with k4:
                render_kpi("Accuracy", f"{cur['accuracy']:.3f}", f"{int(cur['tn'])} TN / {int(cur['fp'])} FP", "#6366F1")
            with k5:
                render_kpi("Expected Net Value", f"${cur['expected_net_value']:,.0f}", f"Max ${best_val['expected_net_value']:,.0f} @ {best_val['threshold']:.2f}", "#38BDF8")

            fig_thr = go.Figure()
            fig_thr.add_trace(go.Scatter(x=thr_df["threshold"], y=thr_df["precision"], name="Precision", line=dict(color="#F59E0B", width=2.4)))
            fig_thr.add_trace(go.Scatter(x=thr_df["threshold"], y=thr_df["recall"], name="Recall", line=dict(color="#EF4444", width=2.4)))
            fig_thr.add_trace(go.Scatter(x=thr_df["threshold"], y=thr_df["f1"], name="F1 Score", line=dict(color="#10B981", width=2.8)))
            fig_thr.add_vline(x=sel_thr, line_dash="dash", line_color="#6366F1", annotation_text=f"Selected ({sel_thr:.2f})")
            fig_thr.update_layout(title="Precision / Recall / F1 vs Decision Threshold", xaxis_title="Threshold", yaxis_title="Score")
            st.plotly_chart(style_fig(fig_thr, 340), width="stretch")

            fig_val = go.Figure()
            fig_val.add_trace(go.Scatter(x=thr_df["threshold"], y=thr_df["expected_net_value"], name="Net Value", fill="tozeroy", line=dict(color="#38BDF8", width=2.6)))
            fig_val.add_vline(x=float(best_val["threshold"]), line_dash="dot", line_color="#10B981", annotation_text=f"Optimal ({best_val['threshold']:.2f})")
            fig_val.add_vline(x=sel_thr, line_dash="dash", line_color="#6366F1")
            fig_val.update_layout(title="Expected Net Business Value Across Thresholds", xaxis_title="Threshold", yaxis_title="Net Value ($)")
            st.plotly_chart(style_fig(fig_val, 300), width="stretch")

    # --- Tab 3: Churn Trend Simulation ---
    with tab3:
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            months = st.slider("Projection Horizon (Months)", 6, 24, 12, 1)
        with s2:
            new_cust = st.number_input("Monthly New Customers", 0, 1000, 100, 10)
        with s3:
            coverage = st.slider("Intervention Coverage (%)", 10, 100, 80, 5) / 100.0
        with s4:
            effectiveness = st.slider("Retention Effectiveness (%)", 5, 80, 35, 5)
        tiers_sel = st.multiselect("Targeted Risk Tiers", RISK_ORDER, default=["High"], key="trend_tiers")

        trend_df = simulate_churn_trend(
            active_df,
            months=months,
            monthly_new_customers=int(new_cust),
            intervention_coverage=coverage,
            effectiveness_pct=float(effectiveness),
            target_tiers=tuple(tiers_sel) if tiers_sel else ("High",),
        )
        final_row = trend_df.iloc[-1]

        tk1, tk2, tk3, tk4 = st.columns(4)
        with tk1:
            render_kpi(f"Baseline Base (M{months})", f"{int(final_row['baseline_customers']):,}", "No retention action", "#EF4444")
        with tk2:
            render_kpi(f"With Retention (M{months})", f"{int(final_row['retention_customers']):,}", f"+{int(final_row['customers_saved']):,} saved", "#10B981")
        with tk3:
            render_kpi("Monthly MRR Protected", f"${final_row['monthly_revenue_saved']:,.0f}", f"At month {months}", "#6366F1")
        with tk4:
            render_kpi("Cumulative Revenue Saved", f"${final_row['cumulative_revenue_saved']:,.0f}", f"Over {months} months", "#F59E0B")

        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(x=trend_df["month"], y=trend_df["baseline_customers"], name="Baseline (No Retention)", line=dict(color="#EF4444", width=2.6, dash="dash")))
        fig_tr.add_trace(go.Scatter(x=trend_df["month"], y=trend_df["retention_customers"], name="With Targeted Retention", fill="tonexty", fillcolor="rgba(16,185,129,0.16)", line=dict(color="#10B981", width=2.8)))
        fig_tr.update_layout(title="Projected Customer Base: Baseline vs Targeted Retention", xaxis_title="Month", yaxis_title="Active Customers")
        st.plotly_chart(style_fig(fig_tr, 360), width="stretch")

        st.dataframe(trend_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 6: What-if Simulator
# ---------------------------------------------------------------------------
elif page == "What-if Simulator":
    render_hero(
        "What-if Churn Simulator",
        "Adjust customer attributes in real time to see how interventions shift churn probability, SHAP drivers, and recommended actions.",
    )

    preset_choice = st.selectbox(
        "Load Baseline Profile",
        ["Custom At-Risk Example", "Load Existing High-Risk Customer", "Load Existing Low-Risk Customer"],
    )
    if preset_choice == "Load Existing High-Risk Customer":
        base = active_df.sort_values("churn_probability", ascending=False).iloc[0].to_dict()
    elif preset_choice == "Load Existing Low-Risk Customer":
        base = active_df.sort_values("churn_probability", ascending=True).iloc[0].to_dict()
    else:
        base = {
            "customerID": "SIM-0001",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 6,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 89.5,
            "TotalCharges": 537.0,
        }

    # Pre-score the baseline for delta comparison
    base_df_one = pd.DataFrame([base])
    _, X_base = transform_for_inference(base_df_one, preprocessor)
    base_prob = float(model.predict_proba(X_base)[0, 1])

    col_in, col_out = st.columns((1.15, 1.35))
    with col_in:
        st.markdown("#### Customer Profile Controls")
        g1, g2 = st.columns(2)
        with g1:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], index=["Month-to-month", "One year", "Two year"].index(base["Contract"]))
            tenure = st.slider("Tenure (Months)", 0, 72, int(base["tenure"]))
            monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, float(base["MonthlyCharges"]), 0.5)
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"], index=["Fiber optic", "DSL", "No"].index(base["InternetService"]))
            payment = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(base["PaymentMethod"]),
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=["Yes", "No"].index(base["PaperlessBilling"]))
            senior = st.selectbox("Senior Citizen", [0, 1], index=int(base["SeniorCitizen"]), format_func=lambda x: "Yes" if x == 1 else "No")
        with g2:
            addon_opts = ["No internet service"] if internet == "No" else ["No", "Yes"]
            def _pick(col_name: str, label: str) -> str:
                if internet == "No":
                    return "No internet service"
                cur_val = base.get(col_name, "No")
                idx = addon_opts.index(cur_val) if cur_val in addon_opts else 0
                return st.selectbox(label, addon_opts, index=idx)

            online_sec = _pick("OnlineSecurity", "Online Security")
            tech_sup = _pick("TechSupport", "Tech Support")
            online_bak = _pick("OnlineBackup", "Online Backup")
            dev_prot = _pick("DeviceProtection", "Device Protection")
            stream_tv = _pick("StreamingTV", "Streaming TV")
            stream_mov = _pick("StreamingMovies", "Streaming Movies")
            partner = st.selectbox("Partner", ["Yes", "No"], index=["Yes", "No"].index(base["Partner"]))
            dependents = st.selectbox("Dependents", ["Yes", "No"], index=["Yes", "No"].index(base["Dependents"]))

        phone = base.get("PhoneService", "Yes")
        multi = base.get("MultipleLines", "No")
        gender = base.get("gender", "Female")
        total_charges = round(tenure * monthly_charges, 2)

    sim_record = {
        "customerID": "SIM-LIVE",
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multi,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "OnlineBackup": online_bak,
        "DeviceProtection": dev_prot,
        "TechSupport": tech_sup,
        "StreamingTV": stream_tv,
        "StreamingMovies": stream_mov,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    sim_df = pd.DataFrame([sim_record])
    _, X_sim = transform_for_inference(sim_df, preprocessor)
    sim_prob = float(model.predict_proba(X_sim)[0, 1])
    sim_tier = assign_risk_tier(sim_prob, high_thr, med_thr)
    sim_df["churn_probability"] = sim_prob
    sim_health = float(compute_health_components(sim_df, "churn_probability")["health_score"].iloc[0])
    sim_exp = explainer.explain_instance(X_sim[0], actual_prob=sim_prob, top_k=8)

    with col_out:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=sim_prob * 100,
                number={"suffix": "%", "font": {"size": 42}},
                delta={"reference": base_prob * 100, "suffix": " pp vs baseline", "increasing": {"color": "#EF4444"}, "decreasing": {"color": "#10B981"}},
                title={"text": f"Predicted Churn Probability — {sim_tier} Risk"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": RISK_COLORS[sim_tier]},
                    "steps": [
                        {"range": [0, med_thr * 100], "color": "rgba(16,185,129,0.20)"},
                        {"range": [med_thr * 100, high_thr * 100], "color": "rgba(245,158,11,0.22)"},
                        {"range": [high_thr * 100, 100], "color": "rgba(239,68,68,0.24)"},
                    ],
                },
            )
        )
        st.plotly_chart(style_fig(fig_gauge, 270), width="stretch")

        banner_cfg = {
            "High": ("#EF4444", "HIGH RISK — Immediate Retention Action Required"),
            "Medium": ("#F59E0B", "MEDIUM RISK — Proactive Engagement Recommended"),
            "Low": ("#10B981", "LOW RISK — Healthy Account Profile"),
        }
        b_col, b_txt = banner_cfg[sim_tier]
        st.markdown(
            f'<div class="cs-banner" style="background:{b_col}1f; color:{b_col}; border:1px solid {b_col}66;">{b_txt}</div>',
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            render_kpi("Health Score", f"{sim_health:.1f} / 100", health_band(sim_health), "#10B981")
        with m2:
            avg_diff = (sim_prob - active_df["churn_probability"].mean()) * 100
            render_kpi("vs Avg Customer", f"{avg_diff:+.1f} pp", f"Avg {active_df['churn_probability'].mean() * 100:.1f}%", "#6366F1")
        with m3:
            render_kpi("Est. Annual Revenue", f"${monthly_charges * 12:,.0f}", f"Total ${total_charges:,.0f}", "#F59E0B")

        st.plotly_chart(build_shap_waterfall_fig(sim_exp, "Live SHAP Explanation"), width="stretch")

    st.markdown("#### Live Retention Recommendations")
    recs = recommend_actions(sim_record, top_shap_drivers=sim_exp["top_positive"], max_actions=4)
    rc_cols = st.columns(len(recs))
    for col, rec in zip(rc_cols, recs):
        with col:
            p_color = {"Critical": "#EF4444", "High": "#F59E0B", "Medium": "#6366F1", "Low": "#10B981"}.get(rec["priority"], "#64748B")
            st.markdown(
                f"""
                <div class="cs-card" style="border-top: 3px solid {p_color}; height:100%;">
                    <h4>{rec['category']} • {rec['priority']}</h4>
                    <p>{rec['action']}</p>
                    <p class="cs-muted" style="margin-top:0.35rem;">−{rec['estimated_reduction_pct']:.1f} pp • ${rec['estimated_cost']:.0f}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 7: ROI Simulator
# ---------------------------------------------------------------------------
elif page == "ROI Simulator":
    render_hero(
        "Retention ROI Simulator",
        "Project 12-month financial returns, payback period, and sensitivity across intervention cost and retention success rates.",
    )

    top_roi_l, top_roi_r = st.columns((1, 1.35))
    with top_roi_l:
        st.markdown("#### Financial Model Parameters")
        tiers_roi = st.multiselect("Target Risk Tiers", RISK_ORDER, default=["High"], key="roi_tiers")
        default_arpu = float(active_df[active_df["risk_tier"].isin(tiers_roi or ["High"])]["MonthlyCharges"].mean())
        p1, p2 = st.columns(2)
        with p1:
            arpu = st.number_input("ARPU ($ / month)", 10.0, 500.0, round(default_arpu, 2), 1.0)
            intervention_cost = st.number_input("Intervention Cost ($)", 5.0, 500.0, 45.0, 5.0)
        with p2:
            gross_margin = st.slider("Gross Margin (%)", 20, 95, 70, 5)
            horizon = st.slider("Horizon (Months)", 6, 24, 12, 1)
        success_rate = st.slider("Expected Retention Success Rate (%)", 5, 80, 32, 1)

    roi_res = simulate_roi(
        active_df,
        arpu=arpu,
        gross_margin_pct=float(gross_margin),
        intervention_cost=float(intervention_cost),
        success_rate_pct=float(success_rate),
        target_tiers=tuple(tiers_roi) if tiers_roi else ("High",),
        horizon_months=int(horizon),
    )

    with top_roi_r:
        st.markdown("#### Calculated Financial Impact")
        net_accent = "#10B981" if roi_res["net_benefit"] >= 0 else "#EF4444"
        roi_arrow = "↑" if roi_res["roi_pct"] >= 0 else "↓"
        pb = f"Month {roi_res['payback_month']}" if roi_res["payback_month"] else "> Horizon"
        g1, g2, g3 = st.columns(3)
        with g1:
            render_kpi("Targeted Accounts", f"{roi_res['targeted_customers']:,}", f"{roi_res['expected_churners']:,.0f} expected churn", "#6366F1")
        with g2:
            render_kpi("Campaign Cost", f"${roi_res['total_cost']:,.0f}", f"${intervention_cost:.0f} / customer", "#F59E0B")
        with g3:
            render_kpi("Customers Saved", f"{roi_res['customers_saved']:,.1f}", f"{success_rate}% success rate", "#818CF8")
        st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
        g4, g5, g6 = st.columns(3)
        with g4:
            render_kpi("Protected Revenue", f"${roi_res['protected_revenue']:,.0f}", f"GP: ${roi_res['protected_gross_profit']:,.0f}", "#38BDF8")
        with g5:
            render_kpi("Net Benefit", f"${roi_res['net_benefit']:,.0f}", f"Break-even: {roi_res['break_even_success_rate_pct']:.1f}% SR", net_accent)
        with g6:
            render_kpi(
                "Net Retention ROI",
                f"{roi_res['roi_pct']:,.1f}%",
                accent=net_accent,
                delta_pill=f"{roi_arrow} {roi_res['roi_pct']:+,.1f}%  •  Payback: {pb}",
                delta_positive=roi_res["roi_pct"] >= 0,
            )

    st.divider()

    left_r, right_r = st.columns((1.2, 1))
    with left_r:
        cf = roi_res["cashflow"]
        fig_cf = go.Figure()
        fig_cf.add_trace(go.Scatter(x=cf["month"], y=cf["cumulative_protected_profit"], name="Cumulative Protected Gross Profit", line=dict(color="#10B981", width=2.8)))
        fig_cf.add_trace(go.Scatter(x=cf["month"], y=cf["cumulative_cost"], name="Campaign Cost", line=dict(color="#F59E0B", width=2.2, dash="dash")))
        fig_cf.add_trace(go.Bar(x=cf["month"], y=cf["cumulative_net_benefit"], name="Cumulative Net Benefit", marker_color=["#EF4444" if v < 0 else "#6366F1" for v in cf["cumulative_net_benefit"]], opacity=0.55))
        fig_cf.update_layout(title=f"{horizon}-Month Cumulative Cash Flow Projection", xaxis_title="Month", yaxis_title="USD ($)")
        st.plotly_chart(style_fig(fig_cf, 370), width="stretch")

    with right_r:
        sr_list, cost_list, grid = roi_sensitivity_matrix(
            active_df,
            arpu=arpu,
            gross_margin_pct=float(gross_margin),
            target_tiers=tuple(tiers_roi) if tiers_roi else ("High",),
            horizon_months=int(horizon),
        )
        fig_heat = go.Figure(
            go.Heatmap(
                z=grid,
                x=[f"{sr:.0f}%" for sr in sr_list],
                y=[f"${c:.0f}" for c in cost_list],
                colorscale="RdYlGn",
                zmid=0,
                text=[[f"{val:.0f}%" for val in row] for row in grid],
                texttemplate="%{text}",
                colorbar=dict(title="ROI %"),
            )
        )
        fig_heat.update_layout(
            title="Sensitivity Analysis: ROI (%) by Cost & Success Rate",
            xaxis_title="Retention Success Rate",
            yaxis_title="Intervention Cost / Customer",
        )
        st.plotly_chart(style_fig(fig_heat, 370), width="stretch")

    st.markdown("#### Scenario Comparison")
    sc_df = roi_res["scenarios"].copy()
    sc_col1, sc_col2 = st.columns((1.2, 1))
    with sc_col1:
        st.dataframe(
            sc_df.style.format(
                {
                    "success_rate_pct": "{:.1f}%",
                    "intervention_cost": "${:,.2f}",
                    "total_cost": "${:,.0f}",
                    "customers_saved": "{:,.1f}",
                    "protected_profit": "${:,.0f}",
                    "net_benefit": "${:,.0f}",
                    "roi_pct": "{:,.1f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    with sc_col2:
        fig_scn = px.bar(
            sc_df,
            x="scenario",
            y="net_benefit",
            color="scenario",
            text=sc_df["roi_pct"].map(lambda v: f"ROI {v:,.0f}%"),
            color_discrete_map={"Conservative": "#F59E0B", "Base Case": "#6366F1", "Optimistic": "#10B981"},
            title="Net Benefit by Scenario",
        )
        fig_scn.update_traces(textposition="outside")
        fig_scn.update_layout(showlegend=False, xaxis_title="", yaxis_title="Net Benefit ($)")
        st.plotly_chart(style_fig(fig_scn, 290), width="stretch")
