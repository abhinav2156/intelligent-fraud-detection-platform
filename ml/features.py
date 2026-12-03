"""Shared feature engineering and preprocessing for training and inference."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CARD_PURCHASE", "UPI"]
MERCHANT_CATEGORIES = [
    "groceries",
    "electronics",
    "travel",
    "utilities",
    "gaming",
    "crypto_exchange",
    "luxury_retail",
    "transfer_peer",
]

FEATURE_COLUMNS = [
    "amount",
    "amount_log",
    "amount_deviation_ratio",
    "hour_of_day",
    "is_night_txn",
    "txn_frequency_24h",
    "velocity_amount_product",
    "location_mismatch",
    "device_mismatch",
    "is_high_risk_category",
    "is_high_risk_type",
] + [f"type_{t}" for t in TRANSACTION_TYPES] + [f"cat_{c}" for c in MERCHANT_CATEGORIES]

FEATURE_LABELS = {
    "amount": "Transaction Amount",
    "amount_log": "Log Transaction Amount",
    "amount_deviation_ratio": "Amount Deviation vs. User Avg",
    "hour_of_day": "Hour of Day",
    "is_night_txn": "Off-Peak / Nocturnal Window",
    "txn_frequency_24h": "24h Transaction Frequency",
    "velocity_amount_product": "Velocity × Amount Deviation",
    "location_mismatch": "Location Mismatch",
    "device_mismatch": "New / Unrecognized Device",
    "is_high_risk_category": "High-Risk Merchant Category",
    "is_high_risk_type": "High-Risk Transfer Channel",
}

HIGH_RISK_CATEGORIES = {"crypto_exchange", "gaming", "luxury_retail", "electronics"}
HIGH_RISK_TYPES = {"TRANSFER", "CASH_OUT"}


def normalize_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Coerce and validate an incoming transaction dictionary."""
    amount = max(0.01, float(raw.get("amount", 0.0)))
    avg_user_amount = max(1.0, float(raw.get("avg_user_amount", amount or 100.0)))
    hour = int(float(raw.get("hour_of_day", 12))) % 24
    freq = max(1, int(float(raw.get("txn_frequency_24h", 1))))

    txn_type = str(raw.get("transaction_type", "PAYMENT")).strip().upper()
    if txn_type not in TRANSACTION_TYPES:
        txn_type = "PAYMENT"

    category = str(raw.get("merchant_category", "groceries")).strip().lower()
    if category not in MERCHANT_CATEGORIES:
        category = "groceries"

    loc_mismatch = int(bool(int(raw.get("location_mismatch", 0)))) if str(raw.get("location_mismatch", "0")).isdigit() else int(str(raw.get("location_mismatch", "")).lower() in {"true", "1", "yes"})
    dev_mismatch = int(bool(int(raw.get("device_mismatch", 0)))) if str(raw.get("device_mismatch", "0")).isdigit() else int(str(raw.get("device_mismatch", "")).lower() in {"true", "1", "yes"})

    return {
        "user_id": str(raw.get("user_id", "USR-1001")).strip() or "USR-1001",
        "amount": round(amount, 2),
        "transaction_type": txn_type,
        "merchant_category": category,
        "hour_of_day": hour,
        "txn_frequency_24h": freq,
        "avg_user_amount": round(avg_user_amount, 2),
        "location_mismatch": loc_mismatch,
        "device_mismatch": dev_mismatch,
    }


def build_feature_frame(records: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Transform raw transaction records into the exact numeric model feature matrix."""
    df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame([normalize_record(r) for r in records])

    feat = pd.DataFrame(index=df.index)
    amounts = df["amount"].astype(float).clip(lower=0.01)
    avg_amt = df["avg_user_amount"].astype(float).clip(lower=1.0)
    hours = df["hour_of_day"].astype(int).mod(24)
    freq = df["txn_frequency_24h"].astype(float).clip(lower=1.0)

    feat["amount"] = amounts
    feat["amount_log"] = np.log1p(amounts)
    feat["amount_deviation_ratio"] = (amounts / avg_amt).clip(upper=50.0)
    feat["hour_of_day"] = hours
    feat["is_night_txn"] = ((hours <= 5) | (hours >= 23)).astype(int)
    feat["txn_frequency_24h"] = freq
    feat["velocity_amount_product"] = np.log1p(freq * feat["amount_deviation_ratio"])
    feat["location_mismatch"] = df["location_mismatch"].astype(int)
    feat["device_mismatch"] = df["device_mismatch"].astype(int)
    feat["is_high_risk_category"] = df["merchant_category"].isin(HIGH_RISK_CATEGORIES).astype(int)
    feat["is_high_risk_type"] = df["transaction_type"].isin(HIGH_RISK_TYPES).astype(int)

    for t in TRANSACTION_TYPES:
        feat[f"type_{t}"] = (df["transaction_type"] == t).astype(int)
    for c in MERCHANT_CATEGORIES:
        feat[f"cat_{c}"] = (df["merchant_category"] == c).astype(int)

    return feat[FEATURE_COLUMNS]


def human_feature_label(col: str) -> str:
    if col in FEATURE_LABELS:
        return FEATURE_LABELS[col]
    if col.startswith("type_"):
        return f"Channel: {col.replace('type_', '')}"
    if col.startswith("cat_"):
        return f"Category: {col.replace('cat_', '').replace('_', ' ').title()}"
    return col
