"""Strict leakage-free feature engineering, splitting, and preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


NUMERIC_FEATURES: list[str] = [
    "current_arr_usd",
    "seats_purchased",
    "tenure_months",
    "renewal_days_remaining",
    "executive_sponsor_engaged",
    "seat_utilization_pct",
    "rolling_3m_avg_utilization",
    "usage_trend_delta_3m",
    "api_calls",
    "api_calls_mom_pct",
    "feature_adoption_score",
    "rolling_3m_avg_adoption",
    "avg_session_minutes",
    "nps_score",
    "max_days_past_due",
    "rolling_3m_max_dpd",
    "avg_discount_pct",
    "failed_payments_1m",
    "rolling_3m_failed_payments",
    "late_payments_1m",
    "ticket_count_1m",
    "rolling_3m_tickets",
    "high_severity_tickets_1m",
    "rolling_3m_high_tickets",
    "escalated_tickets_1m",
    "rolling_3m_escalations",
    "avg_first_response_hours",
    "avg_resolution_hours",
    "avg_cs_sentiment",
    "rolling_3m_avg_sentiment",
    "tech_friction_tickets_1m",
    "onboarding_tickets_1m",
    "billing_tickets_1m",
    "telemetry_missing_flag",
    "nps_missing_flag",
    "renewal_window_60d_flag",
]

ORDINAL_FEATURES: list[str] = ["contract_type", "plan_tier"]
ORDINAL_CATEGORIES: list[list[str]] = [
    ["Monthly", "Annual", "Multi-Year"],
    ["Starter", "Growth", "Scale", "Enterprise"],
]

NOMINAL_FEATURES: list[str] = ["segment", "industry", "region"]

TARGET_CHURN = "churned_next_60d"
TARGET_NRR = "nrr_delta_next_90d_pct"

FEATURE_LABELS: dict[str, str] = {
    "current_arr_usd": "Annual Recurring Revenue (ARR)",
    "seats_purchased": "Purchased seats",
    "tenure_months": "Customer tenure (months)",
    "renewal_days_remaining": "Days to renewal",
    "executive_sponsor_engaged": "Executive sponsor engagement",
    "seat_utilization_pct": "Seat utilization rate",
    "rolling_3m_avg_utilization": "3-month average seat utilization",
    "usage_trend_delta_3m": "Utilization trend vs 3m average",
    "api_calls": "Monthly API calls",
    "api_calls_mom_pct": "MoM API usage velocity",
    "feature_adoption_score": "Feature adoption score",
    "rolling_3m_avg_adoption": "3-month average feature adoption",
    "avg_session_minutes": "Avg session duration (mins)",
    "nps_score": "NPS survey score",
    "max_days_past_due": "Current days past due",
    "rolling_3m_max_dpd": "3-month peak days past due",
    "avg_discount_pct": "Contract discount %",
    "failed_payments_1m": "Failed payments (1m)",
    "rolling_3m_failed_payments": "Failed payments (3m)",
    "late_payments_1m": "Late payments (1m)",
    "ticket_count_1m": "Support tickets (1m)",
    "rolling_3m_tickets": "Support tickets (3m)",
    "high_severity_tickets_1m": "High/critical tickets (1m)",
    "rolling_3m_high_tickets": "High/critical tickets (3m)",
    "escalated_tickets_1m": "Escalated tickets (1m)",
    "rolling_3m_escalations": "Escalated tickets (3m)",
    "avg_first_response_hours": "First response SLA (hours)",
    "avg_resolution_hours": "Ticket resolution time (hours)",
    "avg_cs_sentiment": "Support ticket sentiment",
    "rolling_3m_avg_sentiment": "3-month support sentiment",
    "tech_friction_tickets_1m": "API/bug friction tickets (1m)",
    "onboarding_tickets_1m": "Onboarding/permissions tickets (1m)",
    "billing_tickets_1m": "Billing support tickets (1m)",
    "telemetry_missing_flag": "Missing telemetry indicator",
    "nps_missing_flag": "Missing NPS response indicator",
    "renewal_window_60d_flag": "Renewal within 60 days",
    "contract_type": "Contract commitment",
    "plan_tier": "Plan tier",
    "segment": "Customer segment",
    "industry": "Industry vertical",
    "region": "Geographic region",
}


@dataclass
class DatasetSplits:
    """Disjoint account + chronological splits with strict fit-on-train separation."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    missing_summary: dict[str, float]


def split_accounts_chronologically(df: pd.DataFrame, seed: int = 42) -> DatasetSplits:
    """Create train/val/test splits with zero account overlap AND chronological ordering.

    - Train: 70% of accounts across early snapshots (first ~75% of timeline)
    - Val: 15% of accounts across intermediate snapshots
    - Test: 15% of unseen accounts on the latest snapshot cohort
    """
    data = df.copy()
    data["snapshot_month"] = pd.to_datetime(data["snapshot_month"])
    all_months = sorted(data["snapshot_month"].unique())
    if len(all_months) < 4:
        raise ValueError(f"Need at least 4 monthly snapshots for chronological splitting, got {len(all_months)}")

    # Compute missingness diagnostics before any transformation
    missing_summary = {
        col: round(float(data[col].isna().mean()), 4)
        for col in NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES
        if data[col].isna().any()
    }

    # Drop only rows missing the supervised label if any
    data = data.dropna(subset=[TARGET_CHURN, TARGET_NRR]).reset_index(drop=True)

    # Stratify unique accounts by segment to prevent group leakage across splits
    acct_meta = (
        data.groupby("account_id", as_index=False)["segment"]
        .first()
        .sort_values("account_id")
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(seed)

    train_accts: set[str] = set()
    val_accts: set[str] = set()
    test_accts: set[str] = set()

    for _, seg_group in acct_meta.groupby("segment"):
        ids = seg_group["account_id"].to_numpy()
        perm = rng.permutation(ids)
        n = len(perm)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))
        train_accts.update(perm[:n_train].tolist())
        val_accts.update(perm[n_train : n_train + n_val].tolist())
        test_accts.update(perm[n_train + n_val :].tolist())

    val_months = all_months[-3:-1]
    test_month = all_months[-1]
    train_cutoff = val_months[0]

    train_df = data[
        data["account_id"].isin(train_accts) & (data["snapshot_month"] < train_cutoff)
    ].reset_index(drop=True)
    val_df = data[
        data["account_id"].isin(val_accts) & (data["snapshot_month"].isin(val_months))
    ].reset_index(drop=True)
    test_df = data[
        data["account_id"].isin(test_accts) & (data["snapshot_month"] == test_month)
    ].reset_index(drop=True)

    return DatasetSplits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        missing_summary=missing_summary,
    )


def build_preprocessor() -> ColumnTransformer:
    """Create scikit-learn ColumnTransformer fitted strictly on training data."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ORDINAL_CATEGORIES,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    nominal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("ord", ordinal_pipe, ORDINAL_FEATURES),
            ("nom", nominal_pipe, NOMINAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_columns() -> list[str]:
    """Return ordered list of all raw input columns consumed by preprocessor."""
    return NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES


def extract_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return expanded output column names after fitting ColumnTransformer."""
    return [str(c) for c in preprocessor.get_feature_names_out()]


def save_preprocessor(preprocessor: ColumnTransformer, path: Any) -> None:
    """Persist fitted preprocessing pipeline."""
    joblib.dump(preprocessor, path)


def load_preprocessor(path: Any) -> ColumnTransformer:
    """Load persisted preprocessing pipeline."""
    return joblib.load(path)
