"""Train ChurnSight stacking ensemble (XGBoost + LightGBM -> Logistic Regression).

Includes Optuna hyperparameter tuning with leak-free per-fold SMOTE, full test-set
evaluation, global SHAP importance extraction, and artifact persistence to `models/`.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import StackingShapExplainer  # noqa: E402
from src.generate_data import ensure_dataset  # noqa: E402
from src.preprocess import prepare_train_test  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_PATH = PROJECT_ROOT / "data" / "telco_churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _tune_xgb(X_train: np.ndarray, y_train: np.ndarray, n_trials: int, seed: int) -> dict:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 320),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 0.95),
            "min_child_weight": trial.suggest_int("min_child_weight", 2, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 3.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 5.0, log=True),
            "eval_metric": "logloss",
            "random_state": seed,
            "n_jobs": 2,
            "tree_method": "hist",
        }
        pipe = ImbPipeline(
            [("smote", SMOTE(random_state=seed)), ("clf", XGBClassifier(**params))]
        )
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"[optuna] Best XGBoost CV ROC-AUC: {study.best_value:.4f}", flush=True)
    return {**study.best_params, "eval_metric": "logloss", "random_state": seed, "n_jobs": 2, "tree_method": "hist"}


def _tune_lgb(X_train: np.ndarray, y_train: np.ndarray, n_trials: int, seed: int) -> dict:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 320),
            "num_leaves": trial.suggest_int("num_leaves", 12, 40),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 0.95),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 60),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 3.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 5.0, log=True),
            "random_state": seed,
            "n_jobs": 1,
            "verbose": -1,
        }
        pipe = ImbPipeline(
            [("smote", SMOTE(random_state=seed)), ("clf", LGBMClassifier(**params))]
        )
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"[optuna] Best LightGBM CV ROC-AUC: {study.best_value:.4f}", flush=True)
    return {**study.best_params, "random_state": seed, "n_jobs": 1, "verbose": -1}


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(a), 4) for a in x], [round(float(b), 4) for b in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 4) for i in idx], [round(float(y[i]), 4) for i in idx]


def train_and_save(
    data_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
    n_trials: int = 16,
    seed: int = 42,
    default_threshold: float = 0.40,
) -> dict:
    """Run full training, evaluation, SHAP extraction, and save artifacts."""
    ensure_dataset(data_path)
    raw_df = pd.read_csv(data_path)
    print(f"[train] Loaded {len(raw_df)} rows from {data_path}")

    bundle = prepare_train_test(raw_df, test_size=0.20, random_state=seed, apply_smote=True)
    X_train_proc = bundle["X_train_proc"]
    y_train = bundle["y_train"]
    X_train_res = bundle["X_train_res"]
    y_train_res = bundle["y_train_res"]
    X_test_proc = bundle["X_test_proc"]
    y_test = bundle["y_test"]
    feature_names = bundle["feature_names"]
    preprocessor = bundle["preprocessor"]

    print(
        f"[train] Features: {len(feature_names)} | Train: {len(y_train)} (SMOTE -> {len(y_train_res)}) | Test: {len(y_test)}"
    )

    print(f"[optuna] Tuning XGBoost ({n_trials} trials)...")
    xgb_params = _tune_xgb(X_train_proc, y_train, n_trials=n_trials, seed=seed)
    print(f"[optuna] Tuning LightGBM ({n_trials} trials)...")
    lgb_params = _tune_lgb(X_train_proc, y_train, n_trials=n_trials, seed=seed)

    # Fit standalone base models on SMOTE-balanced train set for fair comparison
    xgb_clf = XGBClassifier(**xgb_params)
    lgb_clf = LGBMClassifier(**lgb_params)
    xgb_clf.fit(X_train_res, y_train_res)
    lgb_clf.fit(X_train_res, y_train_res)

    # Build and fit stacking ensemble: XGBoost + LightGBM -> LogisticRegression
    stacking = StackingClassifier(
        estimators=[
            ("xgb", XGBClassifier(**xgb_params)),
            ("lgb", LGBMClassifier(**lgb_params)),
        ],
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
        cv=5,
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=1,
    )
    print("[train] Fitting stacking ensemble (XGBoost + LightGBM -> Logistic Regression)...")
    stacking.fit(X_train_res, y_train_res)

    # Evaluate on held-out, untouched (non-SMOTE) test set
    xgb_prob = xgb_clf.predict_proba(X_test_proc)[:, 1]
    lgb_prob = lgb_clf.predict_proba(X_test_proc)[:, 1]
    stack_prob = stacking.predict_proba(X_test_proc)[:, 1]

    # Pick a balanced operational threshold around default_threshold optimizing recall & precision
    metrics_stack = _compute_metrics(y_test, stack_prob, threshold=default_threshold)
    metrics_xgb = _compute_metrics(y_test, xgb_prob, threshold=default_threshold)
    metrics_lgb = _compute_metrics(y_test, lgb_prob, threshold=default_threshold)
    metrics_stack_05 = _compute_metrics(y_test, stack_prob, threshold=0.50)

    print(
        f"[eval] Stacking @ {default_threshold:.2f} -> "
        f"ROC-AUC: {metrics_stack['roc_auc']:.4f} | F1: {metrics_stack['f1']:.4f} | "
        f"Precision: {metrics_stack['precision']:.4f} | Recall: {metrics_stack['recall']:.4f} | "
        f"Accuracy: {metrics_stack['accuracy']:.4f}"
    )
    print(
        f"[eval] Stacking @ 0.50 -> "
        f"ROC-AUC: {metrics_stack_05['roc_auc']:.4f} | F1: {metrics_stack_05['f1']:.4f} | "
        f"Precision: {metrics_stack_05['precision']:.4f} | Recall: {metrics_stack_05['recall']:.4f} | "
        f"Accuracy: {metrics_stack_05['accuracy']:.4f}"
    )

    # ROC & PR curves for Plotly
    curves = {}
    for name, probs in [("stacking", stack_prob), ("xgboost", xgb_prob), ("lightgbm", lgb_prob)]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec_c, rec_c, _ = precision_recall_curve(y_test, probs)
        fpr_d, tpr_d = _downsample_curve(fpr, tpr)
        rec_d, prec_d = _downsample_curve(rec_c, prec_c)
        curves[name] = {"fpr": fpr_d, "tpr": tpr_d, "recall": rec_d, "precision": prec_d}

    # Global SHAP importance from test set sample (up to 600 rows for speed)
    explainer = StackingShapExplainer(stacking, feature_names)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(X_test_proc), size=min(600, len(X_test_proc)), replace=False)
    global_shap_df = explainer.global_importance(X_test_proc[sample_idx], top_k=20)

    # Save artifacts
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(stacking, models_dir / "churnsight_model.joblib")
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")

    with open(models_dir / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)

    test_preds = pd.DataFrame(
        {
            "customerID": bundle["ids_test"].to_numpy(),
            "y_true": y_test,
            "y_prob_stack": np.round(stack_prob, 6),
            "y_prob_xgb": np.round(xgb_prob, 6),
            "y_prob_lgb": np.round(lgb_prob, 6),
        }
    )
    test_preds.to_csv(models_dir / "test_predictions.csv", index=False)

    meta_info = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(data_path.name),
        "n_rows": int(len(raw_df)),
        "n_train": int(len(y_train)),
        "n_train_smote": int(len(y_train_res)),
        "n_test": int(len(y_test)),
        "n_features": int(len(feature_names)),
        "churn_rate": round(float((raw_df["Churn"].astype(str).str.lower() == "yes").mean()), 4),
        "default_threshold": float(default_threshold),
        "optuna_trials_per_model": int(n_trials),
        "meta_learner_weights": {"xgb": round(explainer.w_xgb, 4), "lgb": round(explainer.w_lgb, 4)},
        "best_params": {
            "xgb": {k: v for k, v in xgb_params.items() if k not in {"n_jobs", "tree_method"}},
            "lgb": {k: v for k, v in lgb_params.items() if k not in {"n_jobs", "verbose"}},
        },
        "models": {
            "stacking": metrics_stack,
            "stacking_050": metrics_stack_05,
            "xgboost": metrics_xgb,
            "lightgbm": metrics_lgb,
        },
        "curves": curves,
        "global_shap": global_shap_df.to_dict(orient="records"),
    }

    with open(models_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(meta_info, f, indent=2)

    print(f"[save] Saved model, preprocessor, metrics, and predictions to {models_dir}")
    return meta_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ChurnSight stacking ensemble.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Path to telco_churn.csv")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="Output directory for artifacts")
    parser.add_argument("--trials", type=int, default=16, help="Optuna trials per base model")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--threshold", type=float, default=0.45, help="Default operating threshold")
    args = parser.parse_args()

    train_and_save(
        data_path=args.data,
        models_dir=args.models_dir,
        n_trials=args.trials,
        seed=args.seed,
        default_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
