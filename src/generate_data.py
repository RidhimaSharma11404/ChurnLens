"""Generate a realistic synthetic Telco Customer Churn dataset.

Matches the exact IBM Telco Customer Churn schema so the entire ChurnSight
pipeline works out of the box without a manual Kaggle download. If you place
the real `telco_churn.csv` in `data/`, `src/train.py` uses that automatically.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "telco_churn.csv"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def generate_telco_churn(n_samples: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic Telco churn dataset with realistic correlations."""
    rng = np.random.default_rng(seed)

    # Unique customer IDs in IBM Telco style (e.g. 7590-VHVEG)
    digits = rng.integers(1000, 10000, size=n_samples)
    letters = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    codes = ["".join(rng.choice(letters, size=5)) for _ in range(n_samples)]
    customer_id = [f"{d}-{c}" for d, c in zip(digits, codes)]

    gender = rng.choice(["Male", "Female"], size=n_samples)
    senior = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = np.where(
        partner == "Yes",
        rng.choice(["Yes", "No"], size=n_samples, p=[0.45, 0.55]),
        rng.choice(["Yes", "No"], size=n_samples, p=[0.15, 0.85]),
    )

    # Contract drives tenure and churn heavily
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.21, 0.24],
    )

    tenure = np.empty(n_samples, dtype=int)
    mtm_mask = contract == "Month-to-month"
    one_mask = contract == "One year"
    two_mask = contract == "Two year"
    tenure[mtm_mask] = np.clip(rng.exponential(scale=16, size=mtm_mask.sum()).astype(int), 1, 72)
    tenure[one_mask] = np.clip(rng.normal(loc=42, scale=18, size=one_mask.sum()).astype(int), 1, 72)
    tenure[two_mask] = np.clip(rng.normal(loc=56, scale=15, size=two_mask.sum()).astype(int), 1, 72)

    # Introduce ~11 brand-new customers (tenure 0) similar to real dataset
    zero_idx = rng.choice(n_samples, size=min(11, n_samples // 500 + 1), replace=False)
    tenure[zero_idx] = 0

    phone_service = rng.choice(["Yes", "No"], size=n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_samples, p=[0.47, 0.53]),
    )

    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_samples,
        p=[0.44, 0.34, 0.22],
    )

    def _addon(yes_prob_fiber: float, yes_prob_dsl: float) -> np.ndarray:
        out = np.full(n_samples, "No internet service", dtype=object)
        f_mask = internet_service == "Fiber optic"
        d_mask = internet_service == "DSL"
        # Longer-tenure customers adopt protective add-ons more often
        p_f = np.clip(yes_prob_fiber + 0.003 * (tenure[f_mask] - 20), 0.10, 0.85)
        p_d = np.clip(yes_prob_dsl + 0.003 * (tenure[d_mask] - 20), 0.10, 0.85)
        out[f_mask] = np.where(rng.random(f_mask.sum()) < p_f, "Yes", "No")
        out[d_mask] = np.where(rng.random(d_mask.sum()) < p_d, "Yes", "No")
        return out

    online_security = _addon(0.28, 0.45)
    online_backup = _addon(0.39, 0.40)
    device_protection = _addon(0.41, 0.40)
    tech_support = _addon(0.28, 0.45)
    streaming_tv = _addon(0.55, 0.42)
    streaming_movies = _addon(0.56, 0.42)

    paperless = np.where(
        internet_service == "No",
        rng.choice(["Yes", "No"], size=n_samples, p=[0.35, 0.65]),
        rng.choice(["Yes", "No"], size=n_samples, p=[0.66, 0.34]),
    )

    payment_method = np.where(
        contract == "Month-to-month",
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_samples,
            p=[0.48, 0.22, 0.15, 0.15],
        ),
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_samples,
            p=[0.16, 0.20, 0.32, 0.32],
        ),
    )

    # MonthlyCharges realistically determined by service bundle
    base_charge = np.where(phone_service == "Yes", 20.0, 12.0)
    base_charge += np.where(multiple_lines == "Yes", 6.0, 0.0)
    base_charge += np.where(internet_service == "Fiber optic", 48.0, 0.0)
    base_charge += np.where(internet_service == "DSL", 25.0, 0.0)
    for addon_col, price in [
        (online_security, 5.0),
        (online_backup, 5.0),
        (device_protection, 5.0),
        (tech_support, 5.0),
        (streaming_tv, 10.0),
        (streaming_movies, 10.0),
    ]:
        base_charge += np.where(addon_col == "Yes", price, 0.0)

    monthly_charges = np.round(
        np.clip(base_charge + rng.normal(0, 4.5, size=n_samples), 18.25, 118.75), 2
    )

    total_charges_num = np.round(
        np.maximum(0.0, tenure * monthly_charges * rng.uniform(0.96, 1.04, size=n_samples)), 2
    )
    total_charges: list[str] = [
        " " if t == 0 else f"{tc:.2f}" for t, tc in zip(tenure, total_charges_num)
    ]

    # Calibrated logistic churn model with realistic noise (~26.5% churn rate, ~0.81-0.84 ROC-AUC)
    logit = (
        -1.55
        + 1.15 * (contract == "Month-to-month")
        - 0.22 * (contract == "One year")
        - 1.05 * (contract == "Two year")
        + 0.78 * (internet_service == "Fiber optic")
        - 0.70 * (internet_service == "No")
        - 0.032 * tenure
        + 0.014 * (monthly_charges - 60.0)
        + 0.48 * (payment_method == "Electronic check")
        - 0.22 * np.isin(payment_method, ["Bank transfer (automatic)", "Credit card (automatic)"])
        - 0.45 * (online_security == "Yes")
        - 0.42 * (tech_support == "Yes")
        - 0.16 * (online_backup == "Yes")
        - 0.12 * (device_protection == "Yes")
        + 0.20 * (streaming_tv == "Yes")
        + 0.20 * (streaming_movies == "Yes")
        + 0.28 * (paperless == "Yes")
        + 0.26 * (senior == 1)
        - 0.20 * (partner == "Yes")
        - 0.18 * (dependents == "Yes")
        + 0.22 * (multiple_lines == "Yes")
        + 0.35 * ((contract == "Month-to-month") & (tenure <= 12) & (internet_service == "Fiber optic"))
        + rng.normal(0, 0.45, size=n_samples)
    )

    churn_prob = _sigmoid(logit)
    churn_flag = rng.random(n_samples) < churn_prob
    churn = np.where(churn_flag, "Yes", "No")

    return pd.DataFrame(
        {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )


def ensure_dataset(output_path: Path = DEFAULT_OUTPUT, n_samples: int = 7043, seed: int = 42) -> Path:
    """Create the synthetic dataset if no dataset exists at `output_path`."""
    output_path = Path(output_path)
    if not output_path.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df = generate_telco_churn(n_samples=n_samples, seed=seed)
        df.to_csv(output_path, index=False)
        churn_rate = (df["Churn"] == "Yes").mean() * 100
        print(f"[data] Generated synthetic Telco dataset at {output_path} ({len(df)} rows, {churn_rate:.1f}% churn)")
    return output_path


if __name__ == "__main__":
    ensure_dataset()
