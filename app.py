"""Flask application serving the Fraud Detection REST API and Interactive Web UI."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file

from config import Config
from database.db import FraudDatabase
from ml.data_generator import save_sample_datasets
from ml.predictor import FraudPredictor

VALID_REVIEW_STATUSES = {
    "Pending",
    "Under Review",
    "Approved",
    "Confirmed Fraud",
    "False Positive",
    "Escalated",
    "Cleared",
    "Auto-Cleared",
}
def _seed_initial_transactions(db: FraudDatabase, predictor: FraudPredictor) -> None:
    """Populate initial scored transactions once when the database starts empty."""
    if db.count_transactions() > 0:
        return
    sample_csv = Config.DATA_DIR / "sample_transactions.csv"
    if not sample_csv.exists() or sample_csv.stat().st_size == 0:
        save_sample_datasets(Config.DATA_DIR)
    try:
        df = pd.read_csv(sample_csv)
    except Exception:
        return
    if df.empty:
        return
    scored = predictor.predict_batch(df.to_dict(orient="records"), source_channel="initial_seed")
    db.insert_transactions(scored)




def create_app(
    db: FraudDatabase | None = None,
    predictor: FraudPredictor | None = None,
    seed_on_empty: bool = True,
) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(Config.BASE_DIR / "templates"),
        static_folder=str(Config.BASE_DIR / "static"),
    )

    database = db or FraudDatabase()
    ml_predictor = predictor or FraudPredictor()

    if seed_on_empty:
        _seed_initial_transactions(database, ml_predictor)

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/health")
    def health() -> Response:
        return jsonify(
            {
                "status": "ok",
                "database_backend": database.active_backend,
                "best_model": ml_predictor.bundle["best_model_name"],
                "total_transactions": database.count_transactions(),
            }
        )

    @app.post("/api/predict")
    def predict_single() -> tuple[Response, int] | Response:
        payload: dict[str, Any] = request.get_json(silent=True) or {}
        if "amount" not in payload:
            return jsonify({"error": "Field 'amount' is required."}), 400
        try:
            amount_val = float(payload["amount"])
        except (TypeError, ValueError):
            return jsonify({"error": "Field 'amount' must be numeric."}), 400
        if amount_val <= 0:
            return jsonify({"error": "Field 'amount' must be greater than 0."}), 400

        scored = ml_predictor.predict_one(payload, source_channel="single_entry")
        database.insert_transactions([scored])
        return jsonify({"transaction": scored})

    @app.post("/api/upload")
    def upload_csv() -> tuple[Response, int] | Response:
        if "file" not in request.files:
            return jsonify({"error": "No CSV file provided under form field 'file'."}), 400
        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "Selected file is empty."}), 400
        if not uploaded.filename.lower().endswith(".csv"):
            return jsonify({"error": "Only .csv files are supported."}), 400

        try:
            df = pd.read_csv(uploaded.stream)
        except Exception as exc:
            return jsonify({"error": f"Failed to parse CSV: {exc}"}), 400

        if df.empty:
            return jsonify({"error": "Uploaded CSV contains no rows."}), 400
        if "amount" not in df.columns:
            return jsonify({"error": "CSV must contain at least an 'amount' column."}), 400

        records = df.head(500).to_dict(orient="records")
        scored = ml_predictor.predict_batch(records, source_channel="csv_upload")
        database.insert_transactions(scored)

        summary = {
            "processed": len(scored),
            "low_risk": sum(1 for r in scored if r["risk_level"] == "Low"),
            "medium_risk": sum(1 for r in scored if r["risk_level"] == "Medium"),
            "high_risk": sum(1 for r in scored if r["risk_level"] == "High"),
            "flagged": sum(1 for r in scored if r["is_flagged"]),
        }
        flagged_preview = [r for r in scored if r["is_flagged"]][:25]
        return jsonify({"summary": summary, "flagged_preview": flagged_preview, "transactions": scored[:50]})

    @app.get("/api/sample-csv")
    def download_sample_csv() -> Response:
        sample_csv = Config.DATA_DIR / "sample_transactions.csv"
        if not sample_csv.exists():
            save_sample_datasets(Config.DATA_DIR)
        return send_file(
            sample_csv,
            mimetype="text/csv",
            as_attachment=True,
            download_name="sample_transactions.csv",
        )

    @app.get("/api/dashboard")
    def dashboard() -> Response:
        summary = database.get_dashboard_summary()
        summary["benchmarks"] = ml_predictor.get_benchmarks()
        summary["database_backend"] = database.active_backend
        return jsonify(summary)

    @app.get("/api/transactions")
    def list_transactions() -> Response:
        risk_level = request.args.get("risk_level")
        review_status = request.args.get("review_status")
        flagged_only = request.args.get("flagged_only", "false").lower() == "true"
        search = request.args.get("search")
        limit = min(500, max(1, int(request.args.get("limit", "100"))))

        items = database.list_transactions(
            risk_level=risk_level,
            review_status=review_status,
            flagged_only=flagged_only,
            search=search,
            limit=limit,
        )
        return jsonify({"transactions": items, "count": len(items)})

    @app.post("/api/admin/review/<transaction_ref>")
    def review_transaction(transaction_ref: str) -> tuple[Response, int] | Response:
        payload: dict[str, Any] = request.get_json(silent=True) or {}
        new_status = str(payload.get("review_status", "")).strip()
        if new_status not in VALID_REVIEW_STATUSES:
            return (
                jsonify(
                    {
                        "error": f"Invalid status '{new_status}'. Choose from {sorted(VALID_REVIEW_STATUSES)}."
                    }
                ),
                400,
            )

        reviewer = str(payload.get("reviewer", "Admin Analyst")).strip() or "Admin Analyst"
        note = str(payload.get("note", "")).strip()
        updated = database.update_review_status(
            transaction_ref=transaction_ref,
            new_status=new_status,
            reviewer=reviewer,
            note=note,
        )
        if not updated:
            return jsonify({"error": f"Transaction '{transaction_ref}' not found."}), 404
        return jsonify({"transaction": updated})

    @app.get("/api/report/export")
    def export_report() -> Response:
        flagged_only = request.args.get("flagged_only", "false").lower() == "true"
        rows = database.list_transactions(flagged_only=flagged_only, limit=2000)
        export_cols = [
            "transaction_ref",
            "user_id",
            "amount",
            "transaction_type",
            "merchant_category",
            "hour_of_day",
            "txn_frequency_24h",
            "avg_user_amount",
            "location_mismatch",
            "device_mismatch",
            "risk_score",
            "risk_level",
            "is_flagged",
            "review_status",
            "reviewed_by",
            "source_channel",
            "created_at",
        ]
        df = pd.DataFrame(rows)
        if df.empty:
            df = pd.DataFrame(columns=export_cols)
        else:
            df = df[[c for c in export_cols if c in df.columns]]

        buf = io.StringIO()
        df.to_csv(buf, index=False)
        filename = "flagged_fraud_report.csv" if flagged_only else "all_transactions_report.csv"
        return Response(
            buf.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(
        host=Config.FLASK_HOST,
        port=Config.FLASK_PORT,
        debug=Config.FLASK_DEBUG,
    )
