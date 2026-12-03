# Intelligent Financial Fraud Detection and Analytics Platform

Web-based financial fraud detection, real-time risk scoring, explainable AI (XAI) alert attribution, and analytics dashboard built with **HTML, CSS, JavaScript, Python (Flask), MySQL/SQLite, Pandas, Scikit-learn, imbalanced-learn, and XGBoost**.

**GLA University, Mathura — Department of Computer Engineering & Applications**  
**B.Tech. (CSE-CCV) Final Year Project (Session 2026–27) | Group No.: G359**  
- **Team Members:** Abhinav Pandey (`AA-02/2315000041`), Harsh Kumar (`AD-69/2315000905`), Prince (`Y-48/2315001674`), Durgesh Singh (`AA-20/2315000809`)
- **Project Supervisor:** Mr. Pratikshit Pandey, Assistant Professor

---

## Core Features

1. **Single Transaction Real-Time Check (`POST /api/predict`)**: Enter transaction amount, historical average, channel (`PAYMENT`, `UPI`, `CARD_PURCHASE`, `TRANSFER`, `CASH_OUT`), merchant category, hour of day, 24h velocity, and device/location mismatch flags to receive an instant **0–100 Risk Score** and **Low / Medium / High** tier.
2. **Batch CSV Dataset Upload (`POST /api/upload`)**: Upload transaction CSV files (or download the built-in sample CSV) for bulk ML scoring and flagged alert previews.
3. **Hybrid Machine Learning + Anomaly Detection (`ml/train.py`, `ml/predictor.py`)**:
   - Handles extreme class imbalance with **SMOTE**.
   - Benchmarks **Logistic Regression**, **Random Forest**, **XGBoost**, **Isolation Forest**, and an **MLP Autoencoder** on **Precision, Recall, F1-Score, ROC-AUC, and PR-AUC**.
   - Combines supervised fraud probability and unsupervised anomaly scores into a unified risk score with local **feature-attribution explanations**.
4. **Interactive Analytics Dashboard (`GET /api/dashboard`)**: KPI cards, 24-hour transaction vs. flagged trend chart, risk tier donut breakdown, category summary, and model benchmark table.
5. **Admin Review Console (`POST /api/admin/review/<txn_ref>`)**: Filter flagged Medium/High-risk transactions, inspect feature drivers, and record analyst decisions (`Confirmed Fraud`, `False Positive`, `Escalated`) with persistent audit logs and CSV export (`GET /api/report/export`).

---

## Project Structure

```text
fraud_detection_platform/
├── app.py                   # Flask REST API & web server
├── config.py                # Environment & runtime configuration
├── requirements.txt         # Python dependencies
├── .env.example             # Sample MySQL/SQLite configuration
├── database/
│   ├── schema.sql           # MySQL DDL schema
│   └── db.py                # MySQL + automatic SQLite repository layer
├── ml/
│   ├── data_generator.py    # Synthetic imbalanced transaction dataset generator
│   ├── features.py          # Shared preprocessing & behavioral feature engineering
│   ├── train.py             # SMOTE training & 5-model benchmark pipeline
│   └── predictor.py         # Real-time hybrid scoring & local XAI attributions
├── templates/
│   └── index.html           # Web platform UI
├── static/
│   ├── css/styles.css       # Dashboard & console styles
│   └── js/app.js            # Interactive Canvas charts, forms, upload & admin logic
└── tests/
    └── test_platform.py     # Automated pytest API & ML test suite
```

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train & benchmark the fraud models
python -m ml.train

# 4. Run tests
pytest -v

# 5. Start the web platform
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Optional: Using MySQL Instead of SQLite

1. Import `database/schema.sql` into your MySQL server (or let `app.py` bootstrap it automatically).
2. Copy `.env.example` to `.env` and set `DB_BACKEND=mysql` along with your `MYSQL_HOST`, `MYSQL_USER`, `MYSQL_PASSWORD`, and `MYSQL_DATABASE`.
3. Restart `python app.py`.
