-- Stage 3: Final analytics mart & dashboard views combining derived SQL risk signals and ML target columns.
CREATE OR REPLACE TABLE revenue_risk_mart AS
SELECT
    *,
    CASE
        WHEN seat_utilization_pct IS NULL OR rolling_3m_avg_utilization IS NULL THEN NULL
        ELSE seat_utilization_pct - rolling_3m_avg_utilization
    END AS usage_trend_delta_3m,
    (current_arr_usd / 12.0) AS mrr_usd,
    CASE
        WHEN renewal_days_remaining <= 60 THEN 1
        ELSE 0
    END AS renewal_window_60d_flag,
    CASE
        WHEN contract_type = 'Monthly' THEN 1
        WHEN contract_type = 'Annual' THEN 2
        ELSE 3
    END AS contract_commitment_ordinal,
    CASE
        WHEN plan_tier = 'Starter' THEN 1
        WHEN plan_tier = 'Growth' THEN 2
        WHEN plan_tier = 'Scale' THEN 3
        ELSE 4
    END AS plan_tier_ordinal
FROM int_account_features;

CREATE OR REPLACE VIEW latest_account_snapshot AS
WITH max_dt AS (
    SELECT MAX(snapshot_month) AS latest_month FROM revenue_risk_mart
)
SELECT m.*
FROM revenue_risk_mart m
CROSS JOIN max_dt d
WHERE m.snapshot_month = d.latest_month;

CREATE OR REPLACE VIEW segment_health_summary AS
SELECT
    segment,
    COUNT(*) AS account_count,
    ROUND(SUM(current_arr_usd), 2) AS total_arr_usd,
    ROUND(AVG(seat_utilization_pct), 4) AS avg_seat_utilization,
    ROUND(AVG(feature_adoption_score), 2) AS avg_feature_adoption,
    SUM(rolling_3m_tickets) AS total_3m_tickets,
    SUM(rolling_3m_failed_payments) AS total_3m_failed_payments,
    ROUND(AVG(churned_next_60d), 4) AS observed_churn_rate
FROM latest_account_snapshot
GROUP BY segment
ORDER BY total_arr_usd DESC;
