"""Synthetic financial transaction dataset generator modeled on PaySim & Credit Card patterns."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from ml.features import MERCHANT_CATEGORIES, TRANSACTION_TYPES


def generate_synthetic_transactions(
    n_samples: int = 8000,
    fraud_ratio: float = 0.025,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic financial transactions with imbalanced fraud patterns and
    realistic behavioral overlap (nocturnal travel, borderline velocity, etc.).
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(20, int(n_samples * fraud_ratio))
    n_legit = n_samples - n_fraud

    # Legitimate transactions (INR scale, includes ~8% higher-value/late-night legitimate behavior)
    legit_avg = rng.lognormal(mean=7.6, sigma=0.75, size=n_legit).clip(300, 45000)
    legit_mult = rng.lognormal(mean=0.05, sigma=0.65, size=n_legit)
    legit_amt = (legit_avg * legit_mult).clip(150, 120000)
    legit_hour_probs = np.array(
        [
            0.02, 0.02, 0.015, 0.015, 0.015, 0.025,
            0.04, 0.05, 0.06, 0.07, 0.07, 0.07,
            0.07, 0.07, 0.07, 0.06, 0.055, 0.055,
            0.055, 0.045, 0.03, 0.02, 0.015, 0.015,
        ],
        dtype=float,
    )
    legit_hour_probs /= legit_hour_probs.sum()
    legit_hours = rng.choice(np.arange(24), size=n_legit, p=legit_hour_probs)
    legit_freq = rng.poisson(lam=1.9, size=n_legit).clip(1, 10)
    legit_loc = rng.binomial(1, 0.06, size=n_legit)
    legit_dev = rng.binomial(1, 0.05, size=n_legit)
    legit_types = rng.choice(TRANSACTION_TYPES, size=n_legit, p=[0.28, 0.14, 0.08, 0.12, 0.20, 0.18])
    legit_cats = rng.choice(
        MERCHANT_CATEGORIES,
        size=n_legit,
        p=[0.26, 0.14, 0.12, 0.20, 0.07, 0.04, 0.05, 0.12],
    )

    # Fraudulent transactions (INR scale, includes subtle lower-amount probes + high-velocity bursts)
    fraud_avg = rng.lognormal(mean=7.5, sigma=0.7, size=n_fraud).clip(400, 35000)
    fraud_mult = rng.uniform(1.8, 10.5, size=n_fraud)
    fraud_amt = (fraud_avg * fraud_mult).clip(4500, 295000)
    fraud_hour_probs = np.array(
        [
            0.10, 0.11, 0.11, 0.09, 0.07, 0.05,
            0.03, 0.03, 0.025, 0.025, 0.025, 0.025,
            0.025, 0.025, 0.025, 0.025, 0.025, 0.025,
            0.025, 0.025, 0.025, 0.025, 0.03, 0.03,
        ],
        dtype=float,
    )
    fraud_hour_probs /= fraud_hour_probs.sum()
    fraud_hours = rng.choice(np.arange(24), size=n_fraud, p=fraud_hour_probs)
    fraud_freq = rng.integers(3, 16, size=n_fraud)
    fraud_loc = rng.binomial(1, 0.62, size=n_fraud)
    fraud_dev = rng.binomial(1, 0.58, size=n_fraud)
    fraud_types = rng.choice(TRANSACTION_TYPES, size=n_fraud, p=[0.08, 0.40, 0.28, 0.06, 0.10, 0.08])
    fraud_cats = rng.choice(
        MERCHANT_CATEGORIES,
        size=n_fraud,
        p=[0.05, 0.22, 0.11, 0.04, 0.16, 0.22, 0.14, 0.06],
    )

    df_legit = pd.DataFrame(
        {
            "user_id": [f"USR-{1000 + (i % 650)}" for i in range(n_legit)],
            "amount": np.round(legit_amt, 2),
            "transaction_type": legit_types,
            "merchant_category": legit_cats,
            "hour_of_day": legit_hours,
            "txn_frequency_24h": legit_freq,
            "avg_user_amount": np.round(legit_avg, 2),
            "location_mismatch": legit_loc,
            "device_mismatch": legit_dev,
            "is_fraud": 0,
        }
    )

    df_fraud = pd.DataFrame(
        {
            "user_id": [f"USR-{1000 + (i % 650)}" for i in range(n_fraud)],
            "amount": np.round(fraud_amt, 2),
            "transaction_type": fraud_types,
            "merchant_category": fraud_cats,
            "hour_of_day": fraud_hours,
            "txn_frequency_24h": fraud_freq,
            "avg_user_amount": np.round(fraud_avg, 2),
            "location_mismatch": fraud_loc,
            "device_mismatch": fraud_dev,
            "is_fraud": 1,
        }
    )

    combined = pd.concat([df_legit, df_fraud], ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def save_sample_datasets(data_dir: Path) -> tuple[Path, Path]:
    """Generate and persist training CSV and a compact 35-row sample upload CSV."""
    data_dir.mkdir(parents=True, exist_ok=True)
    train_df = generate_synthetic_transactions(n_samples=6000, fraud_ratio=0.02, seed=42)
    train_path = data_dir / "training_transactions.csv"
    train_df.to_csv(train_path, index=False)

    upload_df = generate_synthetic_transactions(n_samples=35, fraud_ratio=0.18, seed=99).drop(
        columns=["is_fraud"]
    )
    upload_path = data_dir / "sample_transactions.csv"
    upload_df.to_csv(upload_path, index=False)
    return train_path, upload_path
