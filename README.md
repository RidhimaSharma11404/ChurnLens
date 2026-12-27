# ChurnLens — Explainable Churn Intelligence Platform

A production-grade customer churn prediction system built from scratch with a stacking ensemble (**XGBoost + LightGBM → Logistic Regression**), **Optuna** hyperparameter tuning, **SHAP** explainability, and a **7-page interactive Streamlit + Plotly dashboard**.

## Features

- **Stacking Ensemble** — XGBoost + LightGBM base learners stacked into a Logistic Regression meta-learner, tuned with Optuna using leak-free per-fold SMOTE
- **SHAP Explainability** — Per-customer waterfall charts combining meta-weighted `TreeExplainer` values across both tree models
- **Risk Tier Segmentation** — Dynamic High / Medium / Low risk classification with adjustable thresholds
- **Retention Recommender** — Maps SHAP churn drivers and customer attributes to concrete, prioritized business interventions
- **What-if Simulator** — Real-time churn probability gauge, live SHAP updates, and recommendations
- **ROI Simulator** — 12-month retention ROI projection, payback period, scenario comparison, and sensitivity heatmap
- **Customer Health Score** — 0–100 composite score across 5 weighted components
- **Threshold Tuner** — Optimize Precision, Recall, F1, and Expected Net Business Value
- **Churn Trend Simulation** — Projected customer base & MRR with vs without targeted retention
- **Bulk CSV Scorer** — Upload and score any Telco-schema CSV with downloadable output

## Project Structure

```text
churnlens/
├── .streamlit/
│   └── config.toml          # Dashboard theme & server config
├── data/                    # Dataset (telco_churn.csv; auto-generated if absent)
├── src/
│   ├── __init__.py
│   ├── generate_data.py     # Synthetic IBM Telco-schema dataset generator
│   ├── preprocess.py        # Cleaning, feature engineering, encoding, SMOTE
│   ├── train.py             # Stacking ensemble + Optuna tuning + evaluation
│   ├── explain.py           # Meta-weighted SHAP TreeExplainer
│   ├── risk_segmentor.py    # Risk tier assignment & exposure summaries
│   ├── recommender.py       # SHAP-aligned retention action recommender
│   └── analytics.py         # Health score, threshold tuner, churn & ROI sims
├── app/
│   └── dashboard.py         # 7-page interactive Streamlit dashboard
├── models/                  # Trained model, preprocessor, metrics & predictions
└── requirements.txt
```

## Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Dataset (Optional)
# Download the IBM Telco Customer Churn CSV from Kaggle and save as data/telco_churn.csv:
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# If absent, src/train.py automatically generates a realistic synthetic dataset matching the exact schema.

# Train the model
python src/train.py

# Run the dashboard
streamlit run app/dashboard.py
```

## Dashboard Pages

1. **Overview** — Executive KPIs, churn by contract, risk tier distribution, tenure & payment breakdowns
2. **Customer Risk Table** — Filterable customer table with per-customer SHAP waterfall deep dive and retention recommendations
3. **Bulk Scorer** — CSV upload, validation, batch scoring, and downloadable scored results
4. **Model Performance** — Comparison table, ROC & PR curves, confusion matrix, global SHAP feature importance, Optuna params
5. **Advanced Analytics** — Customer Health Score, Threshold Tuner, and Churn Trend Simulation tabs
6. **What-if Simulator** — Interactive profile controls, live probability gauge, SHAP waterfall, and recommendations
7. **ROI Simulator** — Cumulative cash flow projection, break-even analysis, scenarios, and sensitivity heatmap

## Author

**Ridhima Sharma** — [@RidhimaSharma11404](https://github.com/RidhimaSharma11404)
