-- BigQuery Standard SQL DDL & Partitioned/Clustered Revenue Risk Mart
-- Target dataset: `${GOOGLE_CLOUD_PROJECT}.${BIGQUERY_DATASET}`

CREATE SCHEMA IF NOT EXISTS `revguard_analytics`
OPTIONS (location = 'us-central1');

CREATE TABLE IF NOT EXISTS `revguard_analytics.accounts` (
    account_id STRING NOT NULL,
    company_name STRING NOT NULL,
    segment STRING NOT NULL,
    industry STRING NOT NULL,
    region STRING NOT NULL,
    plan_tier STRING NOT NULL,
    contract_type STRING NOT NULL,
    base_arr_usd FLOAT64 NOT NULL,
    seats_purchased INT64 NOT NULL,
    signup_date DATE NOT NULL,
    csm_owner STRING NOT NULL,
    executive_sponsor_engaged INT64 NOT NULL
)
CLUSTER BY segment, plan_tier;

CREATE TABLE IF NOT EXISTS `revguard_analytics.monthly_usage_metrics` (
    account_id STRING NOT NULL,
    snapshot_month DATE NOT NULL,
    active_users INT64,
    api_calls INT64,
    feature_adoption_score FLOAT64 NOT NULL,
    avg_session_minutes FLOAT64 NOT NULL,
    nps_score FLOAT64,
    current_arr_usd FLOAT64 NOT NULL,
    renewal_days_remaining INT64 NOT NULL,
    churned_next_60d INT64 NOT NULL,
    nrr_delta_next_90d_pct FLOAT64 NOT NULL
)
PARTITION BY DATE_TRUNC(snapshot_month, MONTH)
CLUSTER BY account_id;

CREATE TABLE IF NOT EXISTS `revguard_analytics.billing_events` (
    event_id STRING NOT NULL,
    account_id STRING NOT NULL,
    event_month DATE NOT NULL,
    invoice_amount_usd FLOAT64 NOT NULL,
    payment_status STRING NOT NULL,
    days_past_due INT64 NOT NULL,
    discount_pct FLOAT64 NOT NULL,
    expansion_flag INT64 NOT NULL
)
PARTITION BY DATE_TRUNC(event_month, MONTH)
CLUSTER BY account_id;

CREATE TABLE IF NOT EXISTS `revguard_analytics.support_tickets` (
    ticket_id STRING NOT NULL,
    account_id STRING NOT NULL,
    ticket_month DATE NOT NULL,
    severity STRING NOT NULL,
    category STRING NOT NULL,
    first_response_hours FLOAT64 NOT NULL,
    resolution_hours FLOAT64 NOT NULL,
    cs_sentiment_score FLOAT64 NOT NULL,
    escalated INT64 NOT NULL
)
PARTITION BY DATE_TRUNC(ticket_month, MONTH)
CLUSTER BY account_id, severity;

CREATE OR REPLACE TABLE `revguard_analytics.revenue_risk_mart`
PARTITION BY DATE_TRUNC(snapshot_month, MONTH)
CLUSTER BY segment, account_id AS
WITH billing_monthly AS (
    SELECT
        account_id,
        event_month AS snapshot_month,
        SUM(invoice_amount_usd) AS monthly_billed_usd,
        MAX(days_past_due) AS max_days_past_due,
        AVG(discount_pct) AS avg_discount_pct,
        COUNTIF(payment_status = 'failed') AS failed_payments_1m,
        COUNTIF(payment_status = 'late') AS late_payments_1m,
        MAX(expansion_flag) AS expansion_event_1m
    FROM `revguard_analytics.billing_events`
    GROUP BY 1, 2
),
support_monthly AS (
    SELECT
        account_id,
        ticket_month AS snapshot_month,
        COUNT(*) AS ticket_count_1m,
        COUNTIF(severity IN ('high', 'critical')) AS high_severity_tickets_1m,
        COUNTIF(severity = 'critical') AS critical_tickets_1m,
        AVG(first_response_hours) AS avg_first_response_hours,
        AVG(resolution_hours) AS avg_resolution_hours,
        AVG(cs_sentiment_score) AS avg_cs_sentiment,
        SUM(escalated) AS escalated_tickets_1m,
        COUNTIF(category IN ('api_latency', 'bug')) AS tech_friction_tickets_1m,
        COUNTIF(category IN ('onboarding', 'permissions')) AS onboarding_tickets_1m,
        COUNTIF(category = 'billing') AS billing_tickets_1m
    FROM `revguard_analytics.support_tickets`
    GROUP BY 1, 2
),
base_ratios AS (
    SELECT
        u.account_id,
        u.snapshot_month,
        a.company_name,
        a.segment,
        a.industry,
        a.region,
        a.plan_tier,
        a.contract_type,
        a.seats_purchased,
        a.signup_date,
        a.csm_owner,
        a.executive_sponsor_engaged,
        u.current_arr_usd,
        u.renewal_days_remaining,
        u.active_users,
        u.api_calls,
        u.feature_adoption_score,
        u.avg_session_minutes,
        u.nps_score,
        IF(u.active_users IS NULL OR u.api_calls IS NULL, 1, 0) AS telemetry_missing_flag,
        IF(u.nps_score IS NULL, 1, 0) AS nps_missing_flag,
        COALESCE(b.monthly_billed_usd, u.current_arr_usd / 12.0) AS monthly_billed_usd,
        COALESCE(b.max_days_past_due, 0) AS max_days_past_due,
        COALESCE(b.avg_discount_pct, 0.0) AS avg_discount_pct,
        COALESCE(b.failed_payments_1m, 0) AS failed_payments_1m,
        COALESCE(b.late_payments_1m, 0) AS late_payments_1m,
        COALESCE(b.expansion_event_1m, 0) AS expansion_event_1m,
        COALESCE(s.ticket_count_1m, 0) AS ticket_count_1m,
        COALESCE(s.high_severity_tickets_1m, 0) AS high_severity_tickets_1m,
        COALESCE(s.critical_tickets_1m, 0) AS critical_tickets_1m,
        COALESCE(s.avg_first_response_hours, 0.0) AS avg_first_response_hours,
        COALESCE(s.avg_resolution_hours, 0.0) AS avg_resolution_hours,
        COALESCE(s.avg_cs_sentiment, 0.15) AS avg_cs_sentiment,
        COALESCE(s.escalated_tickets_1m, 0) AS escalated_tickets_1m,
        COALESCE(s.tech_friction_tickets_1m, 0) AS tech_friction_tickets_1m,
        COALESCE(s.onboarding_tickets_1m, 0) AS onboarding_tickets_1m,
        COALESCE(s.billing_tickets_1m, 0) AS billing_tickets_1m,
        DATE_DIFF(u.snapshot_month, a.signup_date, MONTH) AS tenure_months,
        LEAST(1.5, SAFE_DIVIDE(CAST(u.active_users AS FLOAT64), CAST(a.seats_purchased AS FLOAT64))) AS seat_utilization_pct,
        LAG(u.api_calls, 1) OVER (PARTITION BY u.account_id ORDER BY u.snapshot_month) AS prev_api_calls,
        LAG(u.current_arr_usd, 1) OVER (PARTITION BY u.account_id ORDER BY u.snapshot_month) AS prev_arr_usd,
        u.churned_next_60d,
        u.nrr_delta_next_90d_pct
    FROM `revguard_analytics.monthly_usage_metrics` u
    INNER JOIN `revguard_analytics.accounts` a ON u.account_id = a.account_id
    LEFT JOIN billing_monthly b ON u.account_id = b.account_id AND u.snapshot_month = b.snapshot_month
    LEFT JOIN support_monthly s ON u.account_id = s.account_id AND u.snapshot_month = s.snapshot_month
)
SELECT
    *,
    GREATEST(-0.95, LEAST(2.0, SAFE_DIVIDE(CAST(api_calls - prev_api_calls AS FLOAT64), CAST(prev_api_calls AS FLOAT64)))) AS api_calls_mom_pct,
    COALESCE(SAFE_DIVIDE(current_arr_usd - prev_arr_usd, prev_arr_usd), 0.0) AS arr_mom_pct,
    AVG(seat_utilization_pct) OVER (PARTITION BY account_id ORDER BY snapshot_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_avg_utilization,
    AVG(feature_adoption_score) OVER (PARTITION BY account_id ORDER BY snapshot_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_avg_adoption,
    SUM(ticket_count_1m) OVER (PARTITION BY account_id ORDER BY snapshot_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_tickets,
    SUM(high_severity_tickets_1m) OVER (PARTITION BY account_id ORDER BY snapshot_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_high_tickets,
    SUM(escalated_tickets_1m) OVER (PARTITION BY account_id ORDER BY snapshot_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_escalations,
    SUM(failed_payments_1m) OVER (PARTITION BY account_id ORDER BY snapshot_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_failed_payments,
    MAX(max_days_past_due) OVER (PARTITION BY account_id ORDER BY snapshot_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_max_dpd,
    AVG(avg_cs_sentiment) OVER (PARTITION BY account_id ORDER BY snapshot_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3m_avg_sentiment,
    (current_arr_usd / 12.0) AS mrr_usd,
    IF(renewal_days_remaining <= 60, 1, 0) AS renewal_window_60d_flag
FROM base_ratios;
