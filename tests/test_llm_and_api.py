"""Tests for SQL guardrails, NL-to-SQL service, RAG Copilot, and FastAPI endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from revguard.api.app import app
from revguard.llm.sql_guardrails import SQLValidationError, validate_readonly_sql


client = TestClient(app)


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE accounts",
        "DELETE FROM accounts WHERE account_id = 'ACC-0001'",
        "SELECT * FROM accounts; DROP TABLE accounts;",
        "UPDATE accounts SET segment = 'SMB'",
        "COPY accounts TO 'out.csv'",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "PRAGMA table_info('accounts')",
    ],
)
def test_sql_guardrails_block_unsafe_queries(bad_sql: str) -> None:
    with pytest.raises(SQLValidationError):
        validate_readonly_sql(bad_sql)


def test_sql_guardrails_allow_and_cap_readonly_cte() -> None:
    raw = """
    ```sql
    WITH top_accts AS (
        SELECT account_id, current_arr_usd FROM account_intelligence_360
    )
    SELECT * FROM top_accts ORDER BY current_arr_usd DESC;
    ```
    """
    validated = validate_readonly_sql(raw, max_rows=25)
    assert validated.startswith("WITH top_accts AS")
    assert "LIMIT 25" in validated


def test_api_overview_and_accounts() -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert "RevGuard AI" in root.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["scored_accounts"] == 1200
    assert health.json()["model_ready"] is True

    overview = client.get("/api/overview")
    assert overview.status_code == 200
    payload = overview.json()
    assert payload["kpis"]["total_accounts"] == 1200
    assert len(payload["top_at_risk"]) == 12

    accounts = client.get("/api/accounts?segment=Enterprise&limit=5")
    assert accounts.status_code == 200
    assert len(accounts.json()["accounts"]) == 5

    detail = client.get("/api/accounts/ACC-0001")
    assert detail.status_code == 200
    d_json = detail.json()
    assert d_json["account"]["account_id"] == "ACC-0001"
    assert len(d_json["history"]) == 12
    assert len(d_json["prediction"]["top_drivers"]) == 6


def test_api_what_if_simulation_and_copilot() -> None:
    sim = client.post(
        "/api/simulate",
        json={
            "account_id": "ACC-0001",
            "seat_utilization_pct": 0.92,
            "rolling_3m_failed_payments": 0,
            "rolling_3m_high_tickets": 0,
            "executive_sponsor_engaged": 1,
        },
    )
    assert sim.status_code == 200
    s_data = sim.json()
    assert "baseline" in s_data and "simulated" in s_data

    brief = client.post("/api/copilot/brief", json={"account_id": "ACC-0001"})
    assert brief.status_code == 200
    b_data = brief.json()
    assert b_data["account_id"] == "ACC-0001"
    assert len(b_data["matched_playbooks"]) >= 1
    assert "executive_summary" in b_data["brief"]
    assert "customer_email_body" in b_data["brief"]


def test_api_text_to_sql_and_model_metrics() -> None:
    sql_resp = client.post(
        "/api/sql/ask",
        json={"question": "Show top Enterprise accounts by ARR at risk"},
    )
    assert sql_resp.status_code == 200
    data = sql_resp.json()
    assert data["row_count"] > 0
    assert "SELECT" in data["sql"].upper()

    metrics_resp = client.get("/api/model/metrics")
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert m["split_summary"]["zero_account_overlap_verified"] is True
    assert len(m["model_comparisons"]) == 5
