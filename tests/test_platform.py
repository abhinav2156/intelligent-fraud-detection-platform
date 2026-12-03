"""Automated pytest suite for ML pipeline, Flask API, and Admin review workflow."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from app import create_app
from database.db import FraudDatabase
from ml.predictor import FraudPredictor, classify_risk_level


@pytest.fixture()
def client(tmp_path: Path):
    db_file = tmp_path / "test_fraud.db"
    db = FraudDatabase(backend="sqlite", sqlite_path=str(db_file))
    predictor = FraudPredictor()
    flask_app = create_app(db=db, predictor=predictor, seed_on_empty=False)
    flask_app.config["TESTING"] = True
    return flask_app.test_client()


def test_risk_tier_classification():
    assert classify_risk_level(12.5) == "Low"
    assert classify_risk_level(52.0) == "Medium"
    assert classify_risk_level(88.4) == "High"


def test_single_predict_low_and_high_risk(client):
    safe_res = client.post(
        "/api/predict",
        json={
            "user_id": "USR-101",
            "amount": 45.0,
            "avg_user_amount": 80.0,
            "transaction_type": "PAYMENT",
            "merchant_category": "groceries",
            "hour_of_day": 14,
            "txn_frequency_24h": 1,
            "location_mismatch": 0,
            "device_mismatch": 0,
        },
    )
    assert safe_res.status_code == 200
    safe_txn = safe_res.get_json()["transaction"]
    assert safe_txn["risk_level"] == "Low"
    assert len(safe_txn["explanations"]) == 5

    risky_res = client.post(
        "/api/predict",
        json={
            "user_id": "USR-999",
            "amount": 9500.0,
            "avg_user_amount": 120.0,
            "transaction_type": "TRANSFER",
            "merchant_category": "crypto_exchange",
            "hour_of_day": 2,
            "txn_frequency_24h": 14,
            "location_mismatch": 1,
            "device_mismatch": 1,
        },
    )
    assert risky_res.status_code == 200
    risky_txn = risky_res.get_json()["transaction"]
    assert risky_txn["risk_level"] == "High"
    assert risky_txn["is_flagged"] is True


def test_batch_upload_dashboard_and_admin_review(client):
    csv_payload = (
        "user_id,amount,transaction_type,merchant_category,hour_of_day,txn_frequency_24h,avg_user_amount,location_mismatch,device_mismatch\n"
        "USR-201,1550.0,DEBIT,groceries,11,1,1600.0,0,0\n"
        "USR-202,245000.0,TRANSFER,crypto_exchange,3,12,3500.0,1,1\n"
    )
    up_res = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(csv_payload.encode("utf-8")), "batch.csv")},
        content_type="multipart/form-data",
    )
    assert up_res.status_code == 200
    up_json = up_res.get_json()
    assert up_json["summary"]["processed"] == 2
    assert up_json["summary"]["flagged"] >= 1

    flagged_ref = up_json["flagged_preview"][0]["transaction_ref"]

    rev_res = client.post(
        f"/api/admin/review/{flagged_ref}",
        json={"review_status": "Approved", "reviewer": "Abhinav", "note": "Verified with customer"},
    )
    assert rev_res.status_code == 200
    assert rev_res.get_json()["transaction"]["review_status"] == "Approved"

    dash_res = client.get("/api/dashboard")
    assert dash_res.status_code == 200
    dash = dash_res.get_json()
    assert dash["kpis"]["total_transactions"] == 2
    assert len(dash["benchmarks"]["models"]) == 5

    export_res = client.get("/api/report/export?flagged_only=true")
    assert export_res.status_code == 200
    assert flagged_ref in export_res.get_data(as_text=True)
