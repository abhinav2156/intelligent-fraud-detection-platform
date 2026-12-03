"""Real-time hybrid fraud predictor with risk tiering and local feature attributions."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import Config
from ml.features import (
    FEATURE_COLUMNS,
    build_feature_frame,
    human_feature_label,
    normalize_record,
)
from ml.train import train_and_save_bundle

EXPLAINABLE_FEATURES = [
    "amount_deviation_ratio",
    "txn_frequency_24h",
    "is_night_txn",
    "location_mismatch",
    "device_mismatch",
    "is_high_risk_category",
    "is_high_risk_type",
    "amount",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def classify_risk_level(risk_score: float) -> str:
    if risk_score <= Config.LOW_RISK_MAX:
        return "Low"
    if risk_score <= Config.MEDIUM_RISK_MAX:
        return "Medium"
    return "High"


class FraudPredictor:
    """Loads trained supervised + anomaly models and computes risk scores + XAI reasons."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.artifacts_dir = artifacts_dir or Config.ARTIFACTS_DIR
        self.bundle_path = self.artifacts_dir / "fraud_bundle.joblib"
        if not self.bundle_path.exists():
            train_and_save_bundle(artifacts_dir=self.artifacts_dir)
        self.bundle: dict[str, Any] = joblib.load(self.bundle_path)

    def get_benchmarks(self) -> dict[str, Any]:
        return {
            "best_model": self.bundle["best_model_name"],
            "models": self.bundle["benchmarks"],
        }

    def _compute_scores(self, feature_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scaler = self.bundle["scaler"]
        X_scaled = scaler.transform(feature_df[FEATURE_COLUMNS])

        sup_prob = self.bundle["best_model"].predict_proba(X_scaled)[:, 1]

        iso_raw = -self.bundle["iso_forest"].decision_function(X_scaled)
        iso_prob = _sigmoid(iso_raw * 6.0)

        recon = self.bundle["autoencoder"].predict(X_scaled)
        mse = np.mean((X_scaled - recon) ** 2, axis=1)
        ae_span = max(self.bundle["ae_p99"] - self.bundle["ae_p95"], 1e-4)
        ae_prob = _sigmoid((mse - self.bundle["ae_p95"]) / ae_span * 2.5)

        anomaly_score = 0.5 * iso_prob + 0.5 * ae_prob
        hybrid_risk = np.clip((0.78 * sup_prob + 0.22 * anomaly_score) * 100.0, 0.0, 100.0)
        return sup_prob, anomaly_score, hybrid_risk

    def _explain_batch(self, feat_df: pd.DataFrame, base_risks: np.ndarray) -> list[list[dict[str, Any]]]:
        """Compute local feature-attribution deltas in one vectorized model pass."""
        baseline = self.bundle["baseline_means"]
        n_rows = len(feat_df)
        if n_rows == 0:
            return []

        perturbed_frames: list[pd.DataFrame] = []
        for col in EXPLAINABLE_FEATURES:
            p_df = feat_df.copy()
            p_df[col] = baseline[col]
            perturbed_frames.append(p_df)

        stacked = pd.concat(perturbed_frames, ignore_index=True)
        _, _, perturbed_risks = self._compute_scores(stacked)

        explanations_all: list[list[dict[str, Any]]] = []
        for row_idx in range(n_rows):
            base_r = float(base_risks[row_idx])
            contribs: list[dict[str, Any]] = []
            for feat_idx, col in enumerate(EXPLAINABLE_FEATURES):
                p_risk = float(perturbed_risks[feat_idx * n_rows + row_idx])
                delta = round(base_r - p_risk, 2)
                contribs.append(
                    {
                        "feature": col,
                        "label": human_feature_label(col),
                        "value": round(float(feat_df.iloc[row_idx][col]), 2),
                        "impact": delta,
                        "direction": "increases_risk" if delta >= 0 else "reduces_risk",
                    }
                )
            contribs.sort(key=lambda c: abs(c["impact"]), reverse=True)
            explanations_all.append(contribs[:5])

        return explanations_all

    def predict_one(self, raw_txn: dict[str, Any], source_channel: str = "single_entry") -> dict[str, Any]:
        """Score a single transaction and generate explainable reasons."""
        return self.predict_batch([raw_txn], source_channel=source_channel)[0]

    def predict_batch(self, raw_records: list[dict[str, Any]], source_channel: str = "csv_upload") -> list[dict[str, Any]]:
        """Score a batch of uploaded transactions efficiently."""
        cleaned = [normalize_record(r) for r in raw_records]
        if not cleaned:
            return []
        feat_df = build_feature_frame(cleaned)
        sup_probs, anomaly_scores, risk_arr = self._compute_scores(feat_df)
        explanations_all = self._explain_batch(feat_df, risk_arr)

        results: list[dict[str, Any]] = []
        for idx, clean in enumerate(cleaned):
            risk_score = round(float(risk_arr[idx]), 2)
            risk_level = classify_risk_level(risk_score)

            results.append(
                {
                    **clean,
                    "transaction_ref": raw_records[idx].get("transaction_ref")
                    or f"TXN-{uuid.uuid4().hex[:10].upper()}",
                    "supervised_prob": round(float(sup_probs[idx]), 4),
                    "anomaly_score": round(float(anomaly_scores[idx]), 4),
                    "risk_score": risk_score,
                    "risk_level": risk_level,
                    "is_flagged": risk_level in {"Medium", "High"},
                    "model_used": f"{self.bundle['best_model_name']} + Hybrid Anomaly",
                    "explanations": explanations_all[idx],
                    "source_channel": source_channel,
                }
            )
        return results
