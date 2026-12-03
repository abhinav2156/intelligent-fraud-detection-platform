"""Train and benchmark hybrid supervised & anomaly detection fraud models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import Config
from ml.data_generator import save_sample_datasets
from ml.features import FEATURE_COLUMNS, build_feature_frame


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def train_and_save_bundle(
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full preprocessing, SMOTE balancing, model training, evaluation, and artifact saving."""
    data_dir = data_dir or Config.DATA_DIR
    artifacts_dir = artifacts_dir or Config.ARTIFACTS_DIR
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_csv = data_dir / "training_transactions.csv"
    if not train_csv.exists():
        train_csv, _ = save_sample_datasets(data_dir)
    elif not (data_dir / "sample_transactions.csv").exists():
        save_sample_datasets(data_dir)

    raw_df = pd.read_csv(train_csv)
    X_df = build_feature_frame(raw_df)
    y = raw_df["is_fraud"].astype(int).to_numpy()

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_test_scaled = scaler.transform(X_test_df)

    # Handle class imbalance with SMOTE on the training split only
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

    supervised_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=160, max_depth=12, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=160,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    benchmarks: list[dict[str, Any]] = []
    trained_supervised: dict[str, Any] = {}

    for name, clf in supervised_models.items():
        clf.fit(X_train_bal, y_train_bal)
        probs = clf.predict_proba(X_test_scaled)[:, 1]
        preds = (probs >= 0.5).astype(int)
        metrics = _compute_metrics(y_test, probs, preds)
        benchmarks.append({"model": name, "paradigm": "Supervised", **metrics})
        trained_supervised[name] = clf

    # Unsupervised Anomaly Model 1: Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=150, contamination=float(y.mean()), random_state=42
    )
    iso_forest.fit(X_train_scaled)
    # Invert decision_function so higher means more anomalous
    iso_raw = -iso_forest.decision_function(X_test_scaled)
    iso_prob = _sigmoid(iso_raw * 6.0)
    iso_pred = (iso_forest.predict(X_test_scaled) == -1).astype(int)
    benchmarks.append(
        {
            "model": "Isolation Forest",
            "paradigm": "Unsupervised Anomaly",
            **_compute_metrics(y_test, iso_prob, iso_pred),
        }
    )

    # Unsupervised Anomaly Model 2: Autoencoder (MLP trained on normal transactions only)
    X_legit_train = X_train_scaled[y_train == 0]
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(14, 7, 14),
        activation="relu",
        max_iter=300,
        early_stopping=True,
        random_state=42,
    )
    autoencoder.fit(X_legit_train, X_legit_train)
    legit_recon = autoencoder.predict(X_legit_train)
    legit_mse = np.mean((X_legit_train - legit_recon) ** 2, axis=1)
    ae_p95 = float(np.percentile(legit_mse, 95))
    ae_p99 = float(np.percentile(legit_mse, 99))

    test_recon = autoencoder.predict(X_test_scaled)
    test_mse = np.mean((X_test_scaled - test_recon) ** 2, axis=1)
    ae_prob = _sigmoid((test_mse - ae_p95) / max(ae_p99 - ae_p95, 1e-4) * 2.5)
    ae_pred = (test_mse > ae_p99).astype(int)
    benchmarks.append(
        {
            "model": "Autoencoder",
            "paradigm": "Unsupervised Neural Net",
            **_compute_metrics(y_test, ae_prob, ae_pred),
        }
    )

    # Select best supervised model prioritizing PR-AUC and F1-Score
    supervised_benchmarks = [b for b in benchmarks if b["paradigm"] == "Supervised"]
    best_entry = max(supervised_benchmarks, key=lambda b: (b["pr_auc"], b["f1_score"]))
    best_model_name = best_entry["model"]

    # Baseline legitimate feature means (in raw feature space) for local XAI attributions
    legit_raw_df = X_train_df[y_train == 0]
    baseline_means = legit_raw_df.mean().to_dict()

    bundle = {
        "feature_columns": FEATURE_COLUMNS,
        "scaler": scaler,
        "supervised_models": trained_supervised,
        "best_model_name": best_model_name,
        "best_model": trained_supervised[best_model_name],
        "iso_forest": iso_forest,
        "autoencoder": autoencoder,
        "ae_p95": ae_p95,
        "ae_p99": ae_p99,
        "baseline_means": baseline_means,
        "benchmarks": benchmarks,
    }

    bundle_path = artifacts_dir / "fraud_bundle.joblib"
    benchmarks_path = artifacts_dir / "benchmarks.json"
    joblib.dump(bundle, bundle_path, compress=3)
    benchmarks_path.write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")

    return {
        "bundle_path": str(bundle_path),
        "best_model": best_model_name,
        "benchmarks": benchmarks,
    }


if __name__ == "__main__":
    summary = train_and_save_bundle()
    print(f"Best supervised model: {summary['best_model']}")
    for row in summary["benchmarks"]:
        print(
            f"  {row['model']:20s} | Precision={row['precision']:.3f} "
            f"Recall={row['recall']:.3f} F1={row['f1_score']:.3f} "
            f"ROC-AUC={row['roc_auc']:.3f} PR-AUC={row['pr_auc']:.3f}"
        )
