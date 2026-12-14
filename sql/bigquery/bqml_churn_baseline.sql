-- BigQuery ML Baseline Model for In-Warehouse Churn Scoring
-- Complements the primary TensorFlow Multi-Task Wide & Deep model deployed on Cloud Run / Vertex AI.

CREATE OR REPLACE MODEL `revguard_analytics.bqml_churn_boosted_tree`
TRANSFORM (
    segment,
    industry,
    region,
    plan_tier,
    contract_type,
    ML.STANDARD_SCALER(COALESCE(seat_utilization_pct, 0.55)) OVER () AS scaled_utilization,
    ML.STANDARD_SCALER(feature_adoption_score) OVER () AS scaled_adoption,
    ML.STANDARD_SCALER(COALESCE(api_calls_mom_pct, 0.0)) OVER () AS scaled_api_mom,
    ML.STANDARD_SCALER(rolling_3m_tickets) OVER () AS scaled_3m_tickets,
    ML.STANDARD_SCALER(rolling_3m_failed_payments) OVER () AS scaled_3m_failed_payments,
    ML.STANDARD_SCALER(rolling_3m_max_dpd) OVER () AS scaled_3m_max_dpd,
    ML.STANDARD_SCALER(rolling_3m_avg_sentiment) OVER () AS scaled_3m_sentiment,
    executive_sponsor_engaged,
    renewal_window_60d_flag,
    telemetry_missing_flag,
    nps_missing_flag,
    churned_next_60d
)
OPTIONS (
    model_type = 'BOOSTED_TREE_CLASSIFIER',
    input_label_cols = ['churned_next_60d'],
    auto_class_weights = TRUE,
    max_iterations = 50,
    learn_rate = 0.1
) AS
SELECT
    segment,
    industry,
    region,
    plan_tier,
    contract_type,
    seat_utilization_pct,
    feature_adoption_score,
    api_calls_mom_pct,
    rolling_3m_tickets,
    rolling_3m_failed_payments,
    rolling_3m_max_dpd,
    rolling_3m_avg_sentiment,
    executive_sponsor_engaged,
    renewal_window_60d_flag,
    telemetry_missing_flag,
    nps_missing_flag,
    churned_next_60d
FROM `revguard_analytics.revenue_risk_mart`
WHERE snapshot_month < DATE '2026-04-01';

-- Example in-warehouse batch scoring query:
-- SELECT account_id, company_name, current_arr_usd, predicted_churned_next_60d_probs
-- FROM ML.PREDICT(MODEL `revguard_analytics.bqml_churn_boosted_tree`,
--     (SELECT * FROM `revguard_analytics.revenue_risk_mart` WHERE snapshot_month = DATE '2026-06-01')
-- );
