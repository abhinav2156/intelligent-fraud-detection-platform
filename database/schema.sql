-- MySQL Schema for Intelligent Financial Fraud Detection and Analytics Platform
-- Group G359 | GLA University, Mathura

CREATE DATABASE IF NOT EXISTS fraud_detection_db;
USE fraud_detection_db;

CREATE TABLE IF NOT EXISTS transactions (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    transaction_ref VARCHAR(64) NOT NULL UNIQUE,
    user_id VARCHAR(64) NOT NULL,
    amount DECIMAL(14, 2) NOT NULL,
    transaction_type VARCHAR(32) NOT NULL,
    merchant_category VARCHAR(64) NOT NULL,
    hour_of_day TINYINT NOT NULL,
    txn_frequency_24h INT NOT NULL DEFAULT 1,
    avg_user_amount DECIMAL(14, 2) NOT NULL,
    location_mismatch TINYINT(1) NOT NULL DEFAULT 0,
    device_mismatch TINYINT(1) NOT NULL DEFAULT 0,
    supervised_prob DOUBLE NOT NULL,
    anomaly_score DOUBLE NOT NULL,
    risk_score DOUBLE NOT NULL,
    risk_level VARCHAR(16) NOT NULL,
    is_flagged TINYINT(1) NOT NULL DEFAULT 0,
    model_used VARCHAR(64) NOT NULL,
    explanation_json TEXT NOT NULL,
    review_status VARCHAR(32) NOT NULL DEFAULT 'Pending',
    reviewer_note TEXT NULL,
    reviewed_by VARCHAR(64) NULL,
    reviewed_at TIMESTAMP NULL,
    source_channel VARCHAR(32) NOT NULL DEFAULT 'single_entry',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_risk_level (risk_level),
    INDEX idx_review_status (review_status),
    INDEX idx_created_at (created_at)
);

CREATE TABLE IF NOT EXISTS admin_audit_logs (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    transaction_ref VARCHAR(64) NOT NULL,
    previous_status VARCHAR(32) NOT NULL,
    new_status VARCHAR(32) NOT NULL,
    reviewer VARCHAR(64) NOT NULL,
    note TEXT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_audit_txn_ref (transaction_ref)
);
