"""Bootstrap script to generate synthetic SaaS data and materialize SQL warehouse models."""

from __future__ import annotations

import argparse
from typing import Any

from revguard.config import Settings, get_settings
from revguard.warehouse.duckdb_client import DuckDBWarehouse
from revguard.warehouse.generator import generate_saas_dataset


def build_local_warehouse(
    settings: Settings | None = None,
    n_accounts: int = 1200,
    n_months: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate raw tables, load DuckDB, and execute SQL ELT pipeline models."""
    cfg = settings or get_settings()
    tables = generate_saas_dataset(n_accounts=n_accounts, n_months=n_months, seed=seed)

    wh = DuckDBWarehouse(cfg.duckdb_path)
    try:
        wh.load_raw_tables(tables)
        executed_models = wh.build_elt_models(cfg.sql_dir / "models")
        mart_count = int(wh.execute_query("SELECT COUNT(*) AS cnt FROM revenue_risk_mart")["cnt"].iloc[0])
        latest_count = int(wh.execute_query("SELECT COUNT(*) AS cnt FROM latest_account_snapshot")["cnt"].iloc[0])
        churn_rate = float(wh.execute_query("SELECT AVG(churned_next_60d) AS rate FROM revenue_risk_mart")["rate"].iloc[0])
    finally:
        wh.close()

    return {
        "db_path": str(cfg.duckdb_path),
        "raw_counts": {k: len(v) for k, v in tables.items()},
        "executed_models": executed_models,
        "revenue_risk_mart_rows": mart_count,
        "latest_account_snapshot_rows": latest_count,
        "overall_churn_rate": round(churn_rate, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local RevGuard DuckDB analytical warehouse.")
    parser.add_argument("--accounts", type=int, default=1200)
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = build_local_warehouse(n_accounts=args.accounts, n_months=args.months, seed=args.seed)
    print("RevGuard warehouse built:", summary)


if __name__ == "__main__":
    main()
