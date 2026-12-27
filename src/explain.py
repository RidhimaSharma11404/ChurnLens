"""SHAP explainability for the ChurnSight XGBoost + LightGBM stacking ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.preprocess import humanize_feature_name


def _extract_class1_shap(values: Any) -> np.ndarray:
    """Normalize SHAP output formats across SHAP versions to shape (n_samples, n_features)."""
    if isinstance(values, list):
        arr = np.asarray(values[1] if len(values) > 1 else values[0], dtype=float)
    elif hasattr(values, "values"):
        arr = np.asarray(values.values, dtype=float)
    else:
        arr = np.asarray(values, dtype=float)

    if arr.ndim == 3:
        # (n_samples, n_features, n_classes)
        return arr[:, :, 1]
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def _extract_class1_base(expected_value: Any) -> float:
    """Normalize TreeExplainer.expected_value to a scalar float for class 1."""
    arr = np.asarray(expected_value, dtype=float).ravel()
    return float(arr[1] if arr.size > 1 else arr[0])


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


class StackingShapExplainer:
    """Combines exact TreeExplainer SHAP values from XGBoost & LightGBM base learners.

    Weights each base model's SHAP contributions using the normalized coefficients
    of the fitted Logistic Regression meta-learner so explanations reflect the
    actual stacking ensemble decision logic while remaining millisecond-fast.
    """

    def __init__(self, stacking_model: Any, feature_names: list[str]) -> None:
        self.model = stacking_model
        self.feature_names = list(feature_names)
        self.display_names = [humanize_feature_name(f) for f in self.feature_names]

        named = getattr(stacking_model, "named_estimators_", {})
        self.xgb_model = named.get("xgb")
        self.lgb_model = named.get("lgb")
        meta = getattr(stacking_model, "final_estimator_", None)

        raw_weights = np.array([0.5, 0.5], dtype=float)
        if meta is not None and hasattr(meta, "coef_"):
            coefs = np.maximum(np.asarray(meta.coef_, dtype=float).ravel(), 0.0)
            if coefs.size >= 2 and coefs[:2].sum() > 0:
                raw_weights = coefs[:2] / coefs[:2].sum()

        self.w_xgb = float(raw_weights[0])
        self.w_lgb = float(raw_weights[1])

        self._xgb_explainer = shap.TreeExplainer(self.xgb_model) if self.xgb_model is not None else None
        self._lgb_explainer = shap.TreeExplainer(self.lgb_model) if self.lgb_model is not None else None

    def shap_values_and_base(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute meta-weighted SHAP matrix (log-odds space) and scalar base value."""
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        total_w = 0.0
        shap_sum = np.zeros_like(X_arr, dtype=float)
        base_sum = 0.0

        if self._xgb_explainer is not None:
            sv_xgb = _extract_class1_shap(self._xgb_explainer.shap_values(X_arr))
            base_xgb = _extract_class1_base(self._xgb_explainer.expected_value)
            shap_sum += self.w_xgb * sv_xgb
            base_sum += self.w_xgb * base_xgb
            total_w += self.w_xgb

        if self._lgb_explainer is not None:
            sv_lgb = _extract_class1_shap(self._lgb_explainer.shap_values(X_arr))
            base_lgb = _extract_class1_base(self._lgb_explainer.expected_value)
            shap_sum += self.w_lgb * sv_lgb
            base_sum += self.w_lgb * base_lgb
            total_w += self.w_lgb

        if total_w > 0:
            return shap_sum / total_w, base_sum / total_w
        return shap_sum, 0.0

    def global_importance(self, X: np.ndarray, top_k: int = 20) -> pd.DataFrame:
        """Return top-k features ranked by mean absolute SHAP value."""
        sv, _ = self.shap_values_and_base(X)
        mean_abs = np.abs(sv).mean(axis=0)
        df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "display_name": self.display_names,
                "mean_abs_shap": mean_abs,
            }
        ).sort_values("mean_abs_shap", ascending=False)
        return df.head(top_k).reset_index(drop=True)

    def explain_instance(
        self,
        X_row: np.ndarray,
        actual_prob: float | None = None,
        top_k: int = 10,
    ) -> dict:
        """Compute per-customer SHAP waterfall breakdown and top risk/retention drivers."""
        row = np.asarray(X_row, dtype=float).reshape(1, -1)
        sv_matrix, base_logit = self.shap_values_and_base(row)
        sv = sv_matrix[0]
        pred_logit = float(base_logit + sv.sum())

        if actual_prob is None:
            actual_prob = float(self.model.predict_proba(row)[0, 1])

        full_df = pd.DataFrame(
            {
                "feature": self.feature_names,
                "display_name": self.display_names,
                "shap_value": sv,
                "abs_shap": np.abs(sv),
                "scaled_value": row[0],
                "direction": np.where(sv >= 0, "Increases Churn", "Reduces Churn"),
            }
        ).sort_values("abs_shap", ascending=False)

        top_df = full_df.head(top_k).reset_index(drop=True)
        other_sum = float(full_df.iloc[top_k:]["shap_value"].sum()) if len(full_df) > top_k else 0.0

        top_pos = full_df[full_df["shap_value"] > 0].head(5).to_dict(orient="records")
        top_neg = full_df[full_df["shap_value"] < 0].head(5).to_dict(orient="records")

        return {
            "base_logit": float(base_logit),
            "base_prob": _sigmoid(base_logit),
            "pred_logit": pred_logit,
            "pred_prob_from_shap": _sigmoid(pred_logit),
            "actual_prob": float(actual_prob),
            "other_contribution": other_sum,
            "meta_weights": {"xgb": self.w_xgb, "lgb": self.w_lgb},
            "contributions": top_df,
            "top_positive": top_pos,
            "top_negative": top_neg,
        }
