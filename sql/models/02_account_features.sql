-- Stage 2: Windowed behavioral, billing, and support velocity features at account-month grain.
CREATE OR REPLACE TABLE int_account_features AS
WITH base_ratios AS (
    SELECT
        *,
        CAST(DATE_DIFF('month', signup_date, snapshot_month) AS INTEGER) AS tenure_months,
        CASE
            WHEN active_users IS NULL OR seats_purchased <= 0 THEN NULL
            ELSE LEAST(1.5, active_users * 1.0 / seats_purchased)
        END AS seat_utilization_pct,
        LAG(api_calls, 1) OVER (PARTITION BY account_id ORDER BY snapshot_month) AS prev_api_calls,
        LAG(current_arr_usd, 1) OVER (PARTITION BY account_id ORDER BY snapshot_month) AS prev_arr_usd
    FROM stg_account_month
)
SELECT
    *,
    CASE
        WHEN api_calls IS NULL OR prev_api_calls IS NULL OR prev_api_calls <= 0 THEN NULL
        ELSE GREATEST(-0.95, LEAST(2.0, (api_calls - prev_api_calls) * 1.0 / prev_api_calls))
    END AS api_calls_mom_pct,
    CASE
        WHEN prev_arr_usd IS NULL OR prev_arr_usd <= 0 THEN 0.0
        ELSE (current_arr_usd - prev_arr_usd) * 1.0 / prev_arr_usd
    END AS arr_mom_pct,
    AVG(seat_utilization_pct) OVER (
        PARTITION BY account_id ORDER BY snapshot_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_avg_utilization,
    AVG(feature_adoption_score) OVER (
        PARTITION BY account_id ORDER BY snapshot_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_avg_adoption,
    SUM(ticket_count_1m) OVER (
        PARTITION BY account_id ORDER BY snapshot_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_tickets,
    SUM(high_severity_tickets_1m) OVER (
        PARTITION BY account_id ORDER BY snapshot_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_high_tickets,
    SUM(escalated_tickets_1m) OVER (
        PARTITION BY account_id ORDER BY snapshot_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_escalations,
    SUM(failed_payments_1m) OVER (
        PARTITION BY account_id ORDER BY snapshot_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_failed_payments,
    MAX(max_days_past_due) OVER (
        PARTITION BY account_id ORDER BY snapshot_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_max_dpd,
    AVG(avg_cs_sentiment) OVER (
        PARTITION BY account_id ORDER BY snapshot_month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ) AS rolling_3m_avg_sentiment
FROM base_ratios;
