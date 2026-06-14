-- ============================================================
-- JPMC Banker Intelligence System — MySQL Schema
-- Module 2: CCB Business Banking (Role 210752162)
-- Mirrors JPMC's standardized, business-facing analytics feed
-- ============================================================

CREATE DATABASE IF NOT EXISTS jpmc_banker_intel;
USE jpmc_banker_intel;

-- ── 1. Core client table ──────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS clients (
    client_id               VARCHAR(10)     PRIMARY KEY,
    client_name             VARCHAR(255)    NOT NULL,
    industry                VARCHAR(100)    NOT NULL,
    years_in_operation      INT             NOT NULL,
    annual_revenue          DECIMAL(18,2)   NOT NULL,
    num_employees           INT             NOT NULL,
    years_as_client         INT             NOT NULL,
    created_at              TIMESTAMP       DEFAULT CURRENT_TIMESTAMP
);

-- ── 2. Engagement & relationship table ────────────────────────────────────────
CREATE TABLE IF NOT EXISTS client_engagement (
    engagement_id           INT             AUTO_INCREMENT PRIMARY KEY,
    client_id               VARCHAR(10)     NOT NULL,
    engagement_score        DECIMAL(5,1)    NOT NULL,
    banker_meetings_yr      INT             NOT NULL,
    complaints_filed        INT             NOT NULL,
    inactivity_flag         TINYINT(1)      NOT NULL DEFAULT 0,
    recorded_date           DATE            NOT NULL,
    FOREIGN KEY (client_id) REFERENCES clients(client_id)
);

-- ── 3. Financial metrics table ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS client_financials (
    financial_id            INT             AUTO_INCREMENT PRIMARY KEY,
    client_id               VARCHAR(10)     NOT NULL,
    avg_monthly_balance     DECIMAL(18,2)   NOT NULL,
    balance_volatility      DECIMAL(6,3)    NOT NULL,
    balance_trend_90d       DECIMAL(6,3)    NOT NULL,
    monthly_txn_volume      INT             NOT NULL,
    txn_growth_rate         DECIMAL(6,3)    NOT NULL,
    credit_score            INT             NOT NULL,
    days_past_due_90        INT             NOT NULL,
    loan_to_value           DECIMAL(5,2)    NOT NULL,
    missed_payments_6m      INT             NOT NULL,
    recorded_date           DATE            NOT NULL,
    FOREIGN KEY (client_id) REFERENCES clients(client_id)
);

-- ── 4. Product holdings table ──────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS product_holdings (
    holding_id              INT             AUTO_INCREMENT PRIMARY KEY,
    client_id               VARCHAR(10)     NOT NULL,
    product_name            VARCHAR(100)    NOT NULL,
    date_acquired           DATE            NOT NULL,
    is_active               TINYINT(1)      NOT NULL DEFAULT 1,
    FOREIGN KEY (client_id) REFERENCES clients(client_id)
);

-- ── 5. ML predictions table (written by propensity model) ─────────────────────
CREATE TABLE IF NOT EXISTS ml_predictions (
    prediction_id               INT             AUTO_INCREMENT PRIMARY KEY,
    client_id                   VARCHAR(10)     NOT NULL,
    pred_treasury_services      DECIMAL(5,4)    NOT NULL,
    pred_revolving_credit       DECIMAL(5,4)    NOT NULL,
    pred_trade_finance          DECIMAL(5,4)    NOT NULL,
    pred_payment_solutions      DECIMAL(5,4)    NOT NULL,
    pred_commercial_mortgage    DECIMAL(5,4)    NOT NULL,
    top_recommended_product     VARCHAR(100)    NOT NULL,
    churn_risk_tier             VARCHAR(10)     NOT NULL,
    churn_probability           DECIMAL(5,4)    NOT NULL,
    anomaly_score               DECIMAL(8,4)    NOT NULL,
    model_version               VARCHAR(50)     NOT NULL,
    predicted_at                TIMESTAMP       DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (client_id) REFERENCES clients(client_id)
);

-- ── 6. Banker brief view (the business-facing feed) ───────────────────────────
CREATE OR REPLACE VIEW banker_client_feed AS
SELECT
    c.client_id,
    c.client_name,
    c.industry,
    c.annual_revenue,
    c.years_as_client,
    e.engagement_score,
    e.banker_meetings_yr,
    e.inactivity_flag,
    f.avg_monthly_balance,
    f.balance_trend_90d,
    f.monthly_txn_volume,
    f.txn_growth_rate,
    f.credit_score,
    f.missed_payments_6m,
    p.top_recommended_product,
    p.churn_risk_tier,
    p.churn_probability,
    p.anomaly_score,
    p.pred_treasury_services,
    p.pred_revolving_credit,
    p.pred_trade_finance,
    p.pred_payment_solutions,
    p.pred_commercial_mortgage,
    p.predicted_at
FROM clients c
JOIN client_engagement  e ON c.client_id = e.client_id
JOIN client_financials  f ON c.client_id = f.client_id
JOIN ml_predictions     p ON c.client_id = p.client_id;

-- ── 7. Risk summary view for anomaly reporting ────────────────────────────────
CREATE OR REPLACE VIEW risk_summary AS
SELECT
    churn_risk_tier,
    COUNT(*)                        AS client_count,
    ROUND(AVG(churn_probability),4) AS avg_churn_prob,
    ROUND(AVG(anomaly_score),4)     AS avg_anomaly_score
FROM ml_predictions
GROUP BY churn_risk_tier
ORDER BY avg_churn_prob DESC;

-- ── 8. Industry performance view ──────────────────────────────────────────────
CREATE OR REPLACE VIEW industry_summary AS
SELECT
    c.industry,
    COUNT(*)                            AS total_clients,
    ROUND(AVG(f.credit_score),1)        AS avg_credit_score,
    ROUND(AVG(e.engagement_score),1)    AS avg_engagement,
    ROUND(AVG(f.balance_trend_90d),3)   AS avg_balance_trend,
    SUM(p.churn_risk_tier = 'High')     AS high_risk_count
FROM clients c
JOIN client_engagement  e ON c.client_id = e.client_id
JOIN client_financials  f ON c.client_id = f.client_id
JOIN ml_predictions     p ON c.client_id = p.client_id
GROUP BY c.industry
ORDER BY high_risk_count DESC;