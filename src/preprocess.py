"""Data cleaning, feature engineering, encoding, scaling, and SMOTE pipeline."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "Churn"
ID_COL = "customerID"

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

REQUIRED_INPUT_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

BASE_NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
ENGINEERED_NUMERIC_COLS = [
    "ServiceCount",
    "ProtectiveAddonCount",
    "StreamingAddonCount",
    "ChargePerService",
    "AvgMonthlyChargeDiff",
    "ChargeToTenureRatio",
    "IsAutoPay",
    "HasFiberNoSupport",
    "IsNewMonthToMonth",
]

NUMERIC_COLS = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "TenureBucket",
]


def clean_raw_df(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize raw Telco churn columns and coerce numeric fields."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    # Strip whitespace in string columns
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].astype(str).str.strip()
        out.loc[out[col].isin(["", "nan", "None", "null"]), col] = np.nan

    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")

    if "MonthlyCharges" in out.columns:
        out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce")

    if "tenure" in out.columns:
        out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce").fillna(0).clip(lower=0)

    if "SeniorCitizen" in out.columns:
        # Accept either 0/1 or Yes/No
        if out["SeniorCitizen"].dtype == object:
            out["SeniorCitizen"] = (
                out["SeniorCitizen"].map({"Yes": 1, "No": 0, "1": 1, "0": 0}).fillna(0)
            )
        out["SeniorCitizen"] = pd.to_numeric(out["SeniorCitizen"], errors="coerce").fillna(0).astype(int)

    # Fill missing TotalCharges using tenure * MonthlyCharges (e.g., tenure == 0 blank rows)
    if {"TotalCharges", "MonthlyCharges", "tenure"}.issubset(out.columns):
        missing_tc = out["TotalCharges"].isna()
        if missing_tc.any():
            out.loc[missing_tc, "TotalCharges"] = (
                out.loc[missing_tc, "MonthlyCharges"].fillna(0) * out.loc[missing_tc, "tenure"].fillna(0)
            )

    if ID_COL not in out.columns:
        out[ID_COL] = [f"CUST-{i:05d}" for i in range(1, len(out) + 1)]
    else:
        out[ID_COL] = out[ID_COL].fillna("").astype(str)
        blank_id = out[ID_COL] == ""
        if blank_id.any():
            out.loc[blank_id, ID_COL] = [f"CUST-{i:05d}" for i in np.where(blank_id)[0]]

    # Fill any unexpected missing categorical values safely
    for col in REQUIRED_INPUT_COLS:
        if col in out.columns and col not in BASE_NUMERIC_COLS:
            out[col] = out[col].fillna("No")

    return out


def validate_scoring_df(df: pd.DataFrame) -> Tuple[bool, list[str]]:
    """Check that an uploaded scoring DataFrame contains all required raw columns."""
    cols = {str(c).strip() for c in df.columns}
    missing = [c for c in REQUIRED_INPUT_COLS if c not in cols]
    return len(missing) == 0, missing


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific retention features without train/serve skew."""
    out = clean_raw_df(df)

    # Count active add-ons and bundles
    service_count = np.zeros(len(out), dtype=float)
    for col in ["PhoneService", "MultipleLines"] + ADDON_COLS:
        if col in out.columns:
            service_count += (out[col] == "Yes").astype(float)
    if "InternetService" in out.columns:
        service_count += (out["InternetService"] != "No").astype(float)
    out["ServiceCount"] = service_count

    protective = np.zeros(len(out), dtype=float)
    for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]:
        if col in out.columns:
            protective += (out[col] == "Yes").astype(float)
    out["ProtectiveAddonCount"] = protective

    streaming = np.zeros(len(out), dtype=float)
    for col in ["StreamingTV", "StreamingMovies"]:
        if col in out.columns:
            streaming += (out[col] == "Yes").astype(float)
    out["StreamingAddonCount"] = streaming

    out["ChargePerService"] = out["MonthlyCharges"] / np.maximum(out["ServiceCount"], 1.0)
    expected_avg_monthly = out["TotalCharges"] / np.maximum(out["tenure"], 1.0)
    out["AvgMonthlyChargeDiff"] = np.where(
        out["tenure"] > 0, out["MonthlyCharges"] - expected_avg_monthly, 0.0
    )
    out["ChargeToTenureRatio"] = out["MonthlyCharges"] / np.maximum(out["tenure"] + 1.0, 1.0)

    out["IsAutoPay"] = (
        out["PaymentMethod"]
        .isin(["Bank transfer (automatic)", "Credit card (automatic)"])
        .astype(float)
    )
    out["HasFiberNoSupport"] = (
        (out["InternetService"] == "Fiber optic")
        & (out["TechSupport"] == "No")
        & (out["OnlineSecurity"] == "No")
    ).astype(float)
    out["IsNewMonthToMonth"] = (
        (out["Contract"] == "Month-to-month") & (out["tenure"] <= 12)
    ).astype(float)

    out["TenureBucket"] = pd.cut(
        out["tenure"],
        bins=[-1, 6, 12, 24, 48, 72, np.inf],
        labels=["0-6m", "7-12m", "13-24m", "25-48m", "49-60+m", "72+m"],
    ).astype(str)
    # Collapse rare 72+m bucket into 49-72m for clean stability
    out["TenureBucket"] = out["TenureBucket"].replace({"49-60+m": "49-72m", "72+m": "49-72m"})

    return out


def encode_target(series: pd.Series) -> np.ndarray:
    """Convert Churn Yes/No (or 1/0) column to binary integer array."""
    if pd.api.types.is_numeric_dtype(series):
        return (series.fillna(0).astype(int) > 0).astype(int).to_numpy()
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0})
    )
    if mapped.isna().any():
        raise ValueError("Target column 'Churn' contains unexpected values outside Yes/No or 0/1.")
    return mapped.astype(int).to_numpy()


def build_preprocessor() -> ColumnTransformer:
    """Build the scikit-learn ColumnTransformer for numeric scaling + one-hot encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return clean feature names produced by a fitted preprocessor."""
    return [str(name) for name in preprocessor.get_feature_names_out()]


def humanize_feature_name(name: str) -> str:
    """Convert encoded feature names into readable labels for charts & tables."""
    overrides = {
        "SeniorCitizen": "Senior Citizen",
        "tenure": "Tenure (Months)",
        "MonthlyCharges": "Monthly Charges ($)",
        "TotalCharges": "Total Charges ($)",
        "ServiceCount": "Active Service Count",
        "ProtectiveAddonCount": "Security & Support Add-ons",
        "StreamingAddonCount": "Streaming Add-ons",
        "ChargePerService": "Charge per Service ($)",
        "AvgMonthlyChargeDiff": "Recent Price Change ($)",
        "ChargeToTenureRatio": "Charge / Tenure Ratio",
        "IsAutoPay": "Automatic Payment",
        "HasFiberNoSupport": "Fiber Without Support/Security",
        "IsNewMonthToMonth": "New Month-to-Month (≤12m)",
    }
    if name in overrides:
        return overrides[name]

    for prefix in sorted(CATEGORICAL_COLS, key=len, reverse=True):
        token = f"{prefix}_"
        if name.startswith(token):
            val = name[len(token):]
            pretty_prefix = prefix.replace("InternetService", "Internet")
            pretty_prefix = pretty_prefix.replace("PaymentMethod", "Payment")
            pretty_prefix = pretty_prefix.replace("PaperlessBilling", "Paperless Billing")
            pretty_prefix = pretty_prefix.replace("OnlineSecurity", "Online Security")
            pretty_prefix = pretty_prefix.replace("OnlineBackup", "Online Backup")
            pretty_prefix = pretty_prefix.replace("DeviceProtection", "Device Protection")
            pretty_prefix = pretty_prefix.replace("TechSupport", "Tech Support")
            pretty_prefix = pretty_prefix.replace("StreamingTV", "Streaming TV")
            pretty_prefix = pretty_prefix.replace("StreamingMovies", "Streaming Movies")
            pretty_prefix = pretty_prefix.replace("PhoneService", "Phone Service")
            pretty_prefix = pretty_prefix.replace("MultipleLines", "Multiple Lines")
            pretty_prefix = pretty_prefix.replace("TenureBucket", "Tenure Group")
            pretty_prefix = pretty_prefix.replace("gender", "Gender")
            return f"{pretty_prefix}: {val}"
    return name


def prepare_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    apply_smote: bool = True,
) -> dict:
    """Split raw data first (no leakage), fit preprocessor on train, optionally apply SMOTE."""
    feat_df = engineer_features(df)
    if TARGET_COL not in feat_df.columns:
        raise ValueError(f"Training dataset must contain '{TARGET_COL}' column.")

    y = encode_target(feat_df[TARGET_COL])
    X_raw = feat_df[NUMERIC_COLS + CATEGORICAL_COLS].copy()
    ids = feat_df[ID_COL].copy()

    X_train_raw, X_test_raw, y_train, y_test, ids_train, ids_test = train_test_split(
        X_raw,
        y,
        ids,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train_raw)
    X_test_proc = preprocessor.transform(X_test_raw)
    feature_names = get_feature_names(preprocessor)

    if apply_smote:
        smote = SMOTE(random_state=random_state)
        X_train_res, y_train_res = smote.fit_resample(X_train_proc, y_train)
    else:
        X_train_res, y_train_res = X_train_proc, y_train

    return {
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "X_train_proc": X_train_proc,
        "X_test_proc": X_test_proc,
        "X_train_res": X_train_res,
        "y_train_res": y_train_res,
        "y_train": y_train,
        "y_test": y_test,
        "ids_train": ids_train,
        "ids_test": ids_test,
    }


def transform_for_inference(df: pd.DataFrame, preprocessor: ColumnTransformer) -> Tuple[pd.DataFrame, np.ndarray]:
    """Engineer features and transform raw customer rows for model inference."""
    feat_df = engineer_features(df)
    X_matrix = preprocessor.transform(feat_df[NUMERIC_COLS + CATEGORICAL_COLS])
    return feat_df, X_matrix
