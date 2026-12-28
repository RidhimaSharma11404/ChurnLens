# ChurnLens — Explainable Churn Intelligence Platform

A production-grade customer churn prediction system with stacking ensemble ML, Optuna hyperparameter tuning, SHAP explainability, and a 7-page interactive Streamlit dashboard — trained on the real **IBM Telco Customer Churn** dataset (7,043 customers, 26.54% churn rate).
 
## 🚀 Live Demo

👉 **[View Live Dashboard](https://churnlens-ridhima.streamlit.app/)**

## Features

- **Stacking Ensemble** — XGBoost + LightGBM → Logistic Regression meta-learner tuned with Optuna and leak-free per-fold SMOTE
- **SHAP Explainability** — Per-customer churn driver analysis with interactive Plotly waterfall charts weighted by the meta-learner
- **Risk Tier Segmentation** — Dynamic High / Medium / Low risk classification with MRR exposure tracking
- **Retention Recommender** — Maps SHAP drivers and customer attributes to actionable, prioritized business interventions
- **What-if Simulator** — Live churn probability gauge, SHAP waterfall, and recommendations updated in real time
- **ROI Simulator** — 12-month retention ROI projection, payback period, scenarios, and sensitivity analysis heatmap
- **Customer Health Score** — 0–100 composite score across 5 weighted components per customer
- **Threshold Tuner** — Optimize Precision, Recall, F1, and Expected Net Business Value
- **Churn Trend Simulation** — Projected customer base and MRR with vs without targeted retention
- **Bulk CSV Scorer** — Upload and score entire customer bases with downloadable results

## 📊 Model Performance

Evaluated on the untouched held-out test set (**1,409 customers**, IBM Telco Customer Churn dataset, decision threshold `0.45`):

| Metric | Stacking Ensemble (XGB + LGB → LR) | XGBoost (Optuna) | LightGBM (Optuna) |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | **0.8430** | 0.8432 | 0.8430 |
| **PR-AUC** | **0.6518** | 0.6493 | 0.6523 |
| **F1 Score** | **0.6189** | 0.6269 | 0.6270 |
| **Precision** | **0.5447** | 0.5338 | 0.5407 |
| **Recall** | **0.7166** | 0.7594 | 0.7460 |
| **Accuracy** | **0.7658** | 0.7601 | 0.7644 |
| **Brier Score** | **0.1501** | 0.1483 | 0.1443 |

## 🛠️ Tech Stack

- **ML:** XGBoost, LightGBM, Scikit-learn, SHAP, Optuna
- **Data:** Pandas, NumPy, Imbalanced-learn (SMOTE)
- **Dashboard:** Streamlit, Plotly
- **Deployment:** Streamlit Community Cloud

## 📁 Project Structure

```text
ChurnLens/
├── .streamlit/
│   └── config.toml          # Dashboard theme & server config
├── data/
│   └── telco_churn.csv      # IBM Telco Customer Churn dataset (7,043 rows)
├── src/
│   ├── __init__.py
│   ├── generate_data.py     # Fallback synthetic generator matching IBM schema
│   ├── preprocess.py        # Cleaning, 9 engineered features, encoding, SMOTE
│   ├── train.py             # Stacking ensemble + Optuna tuning + evaluation
│   ├── explain.py           # Meta-weighted dual TreeExplainer SHAP module
│   ├── risk_segmentor.py    # Risk tier assignment & MRR exposure summaries
│   ├── recommender.py       # SHAP-aligned retention action recommender
│   └── analytics.py         # Health score, threshold tuner, churn & ROI sims
├── app/
│   └── dashboard.py         # 7-page interactive Streamlit dashboard
├── models/                  # Trained model, preprocessor, metrics & test preds
└── requirements.txt
```

## ⚙️ Setup

```bash
# Clone the repo
git clone https://github.com/RidhimaSharma11404/ChurnLens.git
cd ChurnLens

# Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# (Optional) Retrain the model on data/telco_churn.csv
python src/train.py

# Run the dashboard
streamlit run app/dashboard.py
```

## 📸 Dashboard Pages

1. **Overview** — KPIs, churn by contract, risk tier distribution, tenure cohort, payment method, and MRR exposure
2. **Customer Risk Table** — Filterable table with per-customer SHAP waterfall deep dive and retention recommendations
3. **Bulk Scorer** — CSV upload, validation, batch scoring, and downloadable scored results
4. **Model Performance** — Model comparison table, ROC & PR curves, confusion matrix, global SHAP importance, and Optuna params
5. **Advanced Analytics** — Customer Health Score, Threshold Tuner, and Churn Trend Simulation
6. **What-if Simulator** — Live churn probability gauge with real-time SHAP explanation and recommendations
7. **ROI Simulator** — 12-month cash flow projection, break-even rate, scenarios, and sensitivity heatmap

## 👩‍💻 Author

**Ridhima Sharma**
- GitHub: [github.com/RidhimaSharma11404](https://github.com/RidhimaSharma11404)
- Live App: [churnlens-ridhima.streamlit.app](https://churnlens-ridhima.streamlit.app/)
