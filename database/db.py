"""Database repository supporting MySQL (via mysql-connector) and SQLite fallback."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import Config


SQLITE_TRANSACTIONS_DDL = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_ref TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    amount REAL NOT NULL,
    transaction_type TEXT NOT NULL,
    merchant_category TEXT NOT NULL,
    hour_of_day INTEGER NOT NULL,
    txn_frequency_24h INTEGER NOT NULL DEFAULT 1,
    avg_user_amount REAL NOT NULL,
    location_mismatch INTEGER NOT NULL DEFAULT 0,
    device_mismatch INTEGER NOT NULL DEFAULT 0,
    supervised_prob REAL NOT NULL,
    anomaly_score REAL NOT NULL,
    risk_score REAL NOT NULL,
    risk_level TEXT NOT NULL,
    is_flagged INTEGER NOT NULL DEFAULT 0,
    model_used TEXT NOT NULL,
    explanation_json TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'Pending',
    reviewer_note TEXT,
    reviewed_by TEXT,
    reviewed_at TEXT,
    source_channel TEXT NOT NULL DEFAULT 'single_entry',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

SQLITE_AUDIT_DDL = """
CREATE TABLE IF NOT EXISTS admin_audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_ref TEXT NOT NULL,
    previous_status TEXT NOT NULL,
    new_status TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class FraudDatabase:
    """Unified persistence layer for transaction scores, alerts, and admin reviews."""

    def __init__(self, backend: str | None = None, sqlite_path: str | None = None) -> None:
        self.backend = (backend or Config.DB_BACKEND).lower()
        self.sqlite_path = sqlite_path or Config.SQLITE_PATH
        self.active_backend = "sqlite"
        self._init_schema()

    def _connect_mysql(self) -> Any:
        import mysql.connector

        conn = mysql.connector.connect(
            host=Config.MYSQL_HOST,
            port=Config.MYSQL_PORT,
            user=Config.MYSQL_USER,
            password=Config.MYSQL_PASSWORD,
            database=Config.MYSQL_DATABASE,
        )
        return conn

    @contextmanager
    def connection(self) -> Iterator[tuple[Any, str]]:
        """Yield (connection, placeholder_token) for MySQL or SQLite."""
        if self.backend == "mysql":
            try:
                conn = self._connect_mysql()
                self.active_backend = "mysql"
                try:
                    yield conn, "%s"
                    conn.commit()
                finally:
                    conn.close()
                return
            except Exception:
                # Fall back gracefully to SQLite when MySQL server is unavailable.
                pass

        Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        self.active_backend = "sqlite"
        try:
            yield conn, "?"
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        if self.backend == "mysql":
            try:
                import mysql.connector

                bootstrap = mysql.connector.connect(
                    host=Config.MYSQL_HOST,
                    port=Config.MYSQL_PORT,
                    user=Config.MYSQL_USER,
                    password=Config.MYSQL_PASSWORD,
                )
                cur = bootstrap.cursor()
                schema_text = (Config.BASE_DIR / "database" / "schema.sql").read_text(encoding="utf-8")
                for stmt in [s.strip() for s in schema_text.split(";") if s.strip()]:
                    cur.execute(stmt)
                bootstrap.commit()
                cur.close()
                bootstrap.close()
                self.active_backend = "mysql"
                return
            except Exception:
                pass

        with self.connection() as (conn, _):
            conn.execute(SQLITE_TRANSACTIONS_DDL)
            conn.execute(SQLITE_AUDIT_DDL)

    @staticmethod
    def _rows_to_dicts(cursor: Any, rows: list[Any]) -> list[dict[str, Any]]:
        if not rows:
            return []
        if isinstance(rows[0], sqlite3.Row):
            return [dict(r) for r in rows]
        cols = [d[0] for d in cursor.description]
        return [dict(zip(cols, r)) for r in rows]

    @staticmethod
    def _format_sql(sql: str, ph: str) -> str:
        return sql.replace("?", ph)

    def insert_transactions(self, records: list[dict[str, Any]]) -> int:
        """Persist scored transactions in bulk or single mode."""
        if not records:
            return 0
        sql_tpl = """
            INSERT INTO transactions (
                transaction_ref, user_id, amount, transaction_type, merchant_category,
                hour_of_day, txn_frequency_24h, avg_user_amount, location_mismatch,
                device_mismatch, supervised_prob, anomaly_score, risk_score, risk_level,
                is_flagged, model_used, explanation_json, review_status, source_channel, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        params_list = [
            (
                r["transaction_ref"],
                r["user_id"],
                float(r["amount"]),
                r["transaction_type"],
                r["merchant_category"],
                int(r["hour_of_day"]),
                int(r["txn_frequency_24h"]),
                float(r["avg_user_amount"]),
                int(bool(r["location_mismatch"])),
                int(bool(r["device_mismatch"])),
                float(r["supervised_prob"]),
                float(r["anomaly_score"]),
                float(r["risk_score"]),
                r["risk_level"],
                int(bool(r["is_flagged"])),
                r["model_used"],
                json.dumps(r["explanations"]),
                r.get("review_status", "Pending" if r["is_flagged"] else "Auto-Cleared"),
                r.get("source_channel", "single_entry"),
                r.get("created_at", now_iso),
            )
            for r in records
        ]
        with self.connection() as (conn, ph):
            cur = conn.cursor()
            cur.executemany(self._format_sql(sql_tpl, ph), params_list)
        return len(params_list)

    def list_transactions(
        self,
        risk_level: str | None = None,
        review_status: str | None = None,
        flagged_only: bool = False,
        search: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query stored transactions with optional filters."""
        clauses: list[str] = []
        args: list[Any] = []
        if risk_level and risk_level.lower() != "all":
            clauses.append("risk_level = ?")
            args.append(risk_level)
        if review_status and review_status.lower() != "all":
            clauses.append("review_status = ?")
            args.append(review_status)
        if flagged_only:
            clauses.append("is_flagged = 1")
        if search:
            clauses.append("(transaction_ref LIKE ? OR user_id LIKE ? OR merchant_category LIKE ?)")
            term = f"%{search.strip()}%"
            args.extend([term, term, term])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM transactions {where} ORDER BY id DESC LIMIT ?"
        args.append(int(limit))

        with self.connection() as (conn, ph):
            cur = conn.cursor()
            cur.execute(self._format_sql(sql, ph), tuple(args))
            rows = cur.fetchall()
            items = self._rows_to_dicts(cur, rows)

        for item in items:
            raw_exp = item.get("explanation_json") or "[]"
            item["explanations"] = json.loads(raw_exp) if isinstance(raw_exp, str) else raw_exp
            item["is_flagged"] = bool(item.get("is_flagged"))
            item["location_mismatch"] = bool(item.get("location_mismatch"))
            item["device_mismatch"] = bool(item.get("device_mismatch"))
        return items

    def update_review_status(
        self,
        transaction_ref: str,
        new_status: str,
        reviewer: str = "Admin Analyst",
        note: str = "",
    ) -> dict[str, Any] | None:
        """Update review status of a flagged transaction and record an audit log entry."""
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        with self.connection() as (conn, ph):
            cur = conn.cursor()
            cur.execute(
                self._format_sql("SELECT * FROM transactions WHERE transaction_ref = ?", ph),
                (transaction_ref,),
            )
            found = self._rows_to_dicts(cur, cur.fetchall())
            if not found:
                return None
            prev_status = found[0]["review_status"]

            cur.execute(
                self._format_sql(
                    """
                    UPDATE transactions
                    SET review_status = ?, reviewer_note = ?, reviewed_by = ?, reviewed_at = ?
                    WHERE transaction_ref = ?
                    """,
                    ph,
                ),
                (new_status, note, reviewer, now_iso, transaction_ref),
            )
            cur.execute(
                self._format_sql(
                    """
                    INSERT INTO admin_audit_logs (transaction_ref, previous_status, new_status, reviewer, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    ph,
                ),
                (transaction_ref, prev_status, new_status, reviewer, note, now_iso),
            )

        updated = self.list_transactions(search=transaction_ref, limit=1)
        return updated[0] if updated else None

    def get_dashboard_summary(self) -> dict[str, Any]:
        """Compute KPIs, risk distributions, hourly/category breakdowns, and recent alerts."""
        rows = self.list_transactions(limit=5000)
        total = len(rows)
        if total == 0:
            return {
                "kpis": {
                    "total_transactions": 0,
                    "suspicious_count": 0,
                    "high_risk_count": 0,
                    "medium_risk_count": 0,
                    "low_risk_count": 0,
                    "pending_reviews": 0,
                    "avg_risk_score": 0.0,
                    "total_volume": 0.0,
                    "flagged_volume": 0.0,
                },
                "risk_distribution": {"Low": 0, "Medium": 0, "High": 0},
                "hourly_trend": [],
                "category_breakdown": [],
                "audit_logs": [],
            }

        high = sum(1 for r in rows if r["risk_level"] == "High")
        med = sum(1 for r in rows if r["risk_level"] == "Medium")
        low = sum(1 for r in rows if r["risk_level"] == "Low")
        suspicious = sum(1 for r in rows if r["is_flagged"])
        pending = sum(1 for r in rows if r["is_flagged"] and r["review_status"] == "Pending")
        avg_score = round(sum(float(r["risk_score"]) for r in rows) / total, 2)
        total_vol = round(sum(float(r["amount"]) for r in rows), 2)
        flagged_vol = round(sum(float(r["amount"]) for r in rows if r["is_flagged"]), 2)

        # Hourly trend (0..23)
        hourly_map: dict[int, dict[str, int]] = {
            h: {"hour": h, "total": 0, "flagged": 0} for h in range(24)
        }
        cat_map: dict[str, dict[str, Any]] = {}
        for r in rows:
            hr = max(0, min(23, int(r["hour_of_day"])))
            hourly_map[hr]["total"] += 1
            if r["is_flagged"]:
                hourly_map[hr]["flagged"] += 1

            cat = r["merchant_category"]
            if cat not in cat_map:
                cat_map[cat] = {"category": cat, "total": 0, "flagged": 0, "volume": 0.0}
            cat_map[cat]["total"] += 1
            cat_map[cat]["volume"] = round(cat_map[cat]["volume"] + float(r["amount"]), 2)
            if r["is_flagged"]:
                cat_map[cat]["flagged"] += 1

        with self.connection() as (conn, ph):
            cur = conn.cursor()
            cur.execute(
                self._format_sql("SELECT * FROM admin_audit_logs ORDER BY id DESC LIMIT 15", ph)
            )
            audit_logs = self._rows_to_dicts(cur, cur.fetchall())

        return {
            "kpis": {
                "total_transactions": total,
                "suspicious_count": suspicious,
                "high_risk_count": high,
                "medium_risk_count": med,
                "low_risk_count": low,
                "pending_reviews": pending,
                "avg_risk_score": avg_score,
                "total_volume": total_vol,
                "flagged_volume": flagged_vol,
            },
            "risk_distribution": {"Low": low, "Medium": med, "High": high},
            "hourly_trend": list(hourly_map.values()),
            "category_breakdown": sorted(cat_map.values(), key=lambda x: x["flagged"], reverse=True),
            "audit_logs": audit_logs,
        }

    def count_transactions(self) -> int:
        with self.connection() as (conn, ph):
            cur = conn.cursor()
            cur.execute(self._format_sql("SELECT COUNT(*) FROM transactions", ph))
            row = cur.fetchone()
            return int(row[0]) if row else 0
