"""Tests for SQL warehouse integrity, leakage-free splitting, and TensorFlow inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from revguard.config import get_settings
from revguard.ml.features import split_accounts_chronologically
from revguard.ml.predictor import RevGuardPredictor
from revguard.warehouse.duckdb_client import DuckDBWarehouse


def test_warehouse_tables_and_mart_exist() -> None:
    cfg = get_settings()
    assert cfg.duckdb_path.exists(), "Run `python -m revguard.warehouse.bootstrap` first."

    wh = DuckDBWarehouse(cfg.duckdb_path, read_only=True)
    try:
        tables = set(wh.list_tables())
        for expected in (
            "accounts",
            "monthly_usage_metrics",
            "billing_events",
            "support_tickets",
            "revenue_risk_mart",
            "latest_account_snapshot",
            "account_intelligence_360",
        ):
            assert expected in tables, f"Missing expected warehouse relation: {expected}"

        cnt = int(wh.execute_query("SELECT COUNT(*) AS c FROM account_intelligence_360")["c"].iloc[0])
        assert cnt == 1200

        # Confirm nullable telemetry was preserved rather than silently dropped
        null_tel = int(
            wh.execute_query("SELECT SUM(telemetry_missing_flag) AS n FROM revenue_risk_mart")["n"].iloc[0]
        )
        assert null_tel > 0
    finally:
        wh.close()


def test_strict_chronological_and_zero_account_overlap_split() -> None:
    cfg = get_settings()
    wh = DuckDBWarehouse(cfg.duckdb_path, read_only=True)
    try:
        mart_df = wh.execute_query("SELECT * FROM revenue_risk_mart ORDER BY account_id, snapshot_month")
    finally:
        wh.close()

    splits = split_accounts_chronologically(mart_df, seed=42)
    train_ids = set(splits.train_df["account_id"].unique())
    val_ids = set(splits.val_df["account_id"].unique())
    test_ids = set(splits.test_df["account_id"].unique())

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    assert splits.train_df["snapshot_month"].max() < splits.val_df["snapshot_month"].min()
    assert splits.val_df["snapshot_month"].max() < splits.test_df["snapshot_month"].min()


def test_tensorflow_predictor_inference_and_attributions() -> None:
    cfg = get_settings()
    predictor = RevGuardPredictor(cfg.model_dir)
    wh = DuckDBWarehouse(cfg.duckdb_path, read_only=True)
    try:
        sample = wh.execute_query("SELECT * FROM latest_account_snapshot LIMIT 5")
    finally:
        wh.close()

    preds = predictor.score_dataframe(sample, include_attributions=True, top_k=4)
    assert len(preds) == 5
    for item in preds:
        assert 0.0 <= item["churn_prob"] <= 1.0
        assert item["risk_tier"] in {"Low", "Moderate", "High", "Critical"}
        assert isinstance(item["predicted_nrr_delta_pct"], float)
        assert len(item["top_drivers"]) == 4
        assert np.isfinite(item["arr_at_risk_usd"])
