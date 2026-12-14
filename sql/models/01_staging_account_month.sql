-- Stage 1: Monthly account grain joining usage telemetry, billing events, and support tickets.
CREATE OR REPLACE TABLE stg_account_month AS
WITH billing_monthly AS (
    SELECT
        account_id,
        event_month AS snapshot_month,
        SUM(invoice_amount_usd) AS monthly_billed_usd,
        MAX(days_past_due) AS max_days_past_due,
        AVG(discount_pct) AS avg_discount_pct,
        SUM(CASE WHEN payment_status = 'failed' THEN 1 ELSE 0 END) AS failed_payments_1m,
        SUM(CASE WHEN payment_status = 'late' THEN 1 ELSE 0 END) AS late_payments_1m,
        MAX(expansion_flag) AS expansion_event_1m
    FROM billing_events
    GROUP BY 1, 2
),
support_monthly AS (
    SELECT
        account_id,
        ticket_month AS snapshot_month,
        COUNT(*) AS ticket_count_1m,
        SUM(CASE WHEN severity IN ('high', 'critical') THEN 1 ELSE 0 END) AS high_severity_tickets_1m,
        SUM(CASE WHEN severity = 'critical' THEN 1 ELSE 0 END) AS critical_tickets_1m,
        AVG(first_response_hours) AS avg_first_response_hours,
        AVG(resolution_hours) AS avg_resolution_hours,
        AVG(cs_sentiment_score) AS avg_cs_sentiment,
        SUM(escalated) AS escalated_tickets_1m,
        SUM(CASE WHEN category IN ('api_latency', 'bug') THEN 1 ELSE 0 END) AS tech_friction_tickets_1m,
        SUM(CASE WHEN category IN ('onboarding', 'permissions') THEN 1 ELSE 0 END) AS onboarding_tickets_1m,
        SUM(CASE WHEN category = 'billing' THEN 1 ELSE 0 END) AS billing_tickets_1m
    FROM support_tickets
    GROUP BY 1, 2
)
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
    CASE WHEN u.active_users IS NULL OR u.api_calls IS NULL THEN 1 ELSE 0 END AS telemetry_missing_flag,
    CASE WHEN u.nps_score IS NULL THEN 1 ELSE 0 END AS nps_missing_flag,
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
    u.churned_next_60d,
    u.nrr_delta_next_90d_pct
FROM monthly_usage_metrics u
INNER JOIN accounts a ON u.account_id = a.account_id
LEFT JOIN billing_monthly b ON u.account_id = b.account_id AND u.snapshot_month = b.snapshot_month
LEFT JOIN support_monthly s ON u.account_id = s.account_id AND u.snapshot_month = s.snapshot_month;
