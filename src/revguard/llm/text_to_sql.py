"""Guardrailed NL-to-SQL service powered by Gemini API with self-healing query execution."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from revguard.llm.client import GeminiLLMClient
from revguard.llm.sql_guardrails import SQLValidationError, validate_readonly_sql
from revguard.warehouse.base import WarehouseClient


SYSTEM_PROMPT = """You are a senior analytics engineer writing read-only SQL queries for RevGuard AI.
Rules:
1. Return ONLY a single valid SQL SELECT (or WITH ... SELECT) query inside a ```sql block or plain text.
2. Prefer querying `account_intelligence_360` for current account metrics + TensorFlow churn predictions (`churn_prob`, `risk_tier`, `predicted_nrr_delta_pct`, `arr_at_risk_usd`, `primary_risk_driver`), or `revenue_risk_mart` for historical monthly trends (`snapshot_month`).
3. Never mutate data or use DDL/DML keywords.
4. Include clear column aliases and `ORDER BY` + `LIMIT` (<= 50 rows unless user asks for an aggregate).
"""


def _deterministic_sql_router(question: str) -> tuple[str, str]:
    """Map common revenue/churn natural-language questions to verified SQL queries when offline."""
    q = question.lower()

    if any(k in q for k in ("trend", "month", "over time", "monthly", "history")):
        return (
            "Monthly revenue and churn trend across the 12-month warehouse timeline.",
            """
            SELECT
                strftime(snapshot_month, '%Y-%m') AS month,
                COUNT(*) AS active_accounts,
                ROUND(SUM(current_arr_usd), 0) AS total_arr_usd,
                ROUND(AVG(seat_utilization_pct) * 100, 1) AS avg_utilization_pct,
                ROUND(AVG(churned_next_60d) * 100, 2) AS observed_churn_pct,
                SUM(failed_payments_1m) AS failed_payments
            FROM revenue_risk_mart
            GROUP BY 1
            ORDER BY 1
            LIMIT 24
            """.strip(),
        )

    if any(k in q for k in ("payment", "billing", "past due", "failed", "invoice", "dunning")):
        return (
            "Accounts with payment failures or elevated days past due alongside TensorFlow churn risk.",
            """
            SELECT
                account_id,
                company_name,
                segment,
                ROUND(current_arr_usd, 0) AS arr_usd,
                rolling_3m_failed_payments AS failed_payments_3m,
                rolling_3m_max_dpd AS max_days_past_due,
                ROUND(churn_prob * 100, 1) AS churn_prob_pct,
                risk_tier,
                primary_risk_driver
            FROM account_intelligence_360
            WHERE rolling_3m_failed_payments > 0 OR rolling_3m_max_dpd >= 10
            ORDER BY arr_at_risk_usd DESC
            LIMIT 15
            """.strip(),
        )

    if any(k in q for k in ("ticket", "support", "escalat", "sentiment", "bug", "latency")):
        return (
            "Accounts experiencing high-severity support friction or escalations.",
            """
            SELECT
                account_id,
                company_name,
                segment,
                ROUND(current_arr_usd, 0) AS arr_usd,
                rolling_3m_tickets AS tickets_3m,
                rolling_3m_high_tickets AS high_tickets_3m,
                rolling_3m_escalations AS escalations_3m,
                ROUND(rolling_3m_avg_sentiment, 2) AS sentiment_3m,
                ROUND(churn_prob * 100, 1) AS churn_prob_pct,
                risk_tier
            FROM account_intelligence_360
            WHERE rolling_3m_high_tickets >= 1 OR rolling_3m_escalations >= 1
            ORDER BY rolling_3m_escalations DESC, arr_at_risk_usd DESC
            LIMIT 15
            """.strip(),
        )

    if any(k in q for k in ("expand", "upsell", "growth", "healthy", "nrr")):
        return (
            "Top expansion-ready accounts with high seat utilization and positive predicted NRR delta.",
            """
            SELECT
                account_id,
                company_name,
                segment,
                plan_tier,
                ROUND(current_arr_usd, 0) AS arr_usd,
                ROUND(seat_utilization_pct * 100, 1) AS utilization_pct,
                ROUND(api_calls_mom_pct * 100, 1) AS api_mom_pct,
                ROUND(predicted_nrr_delta_pct, 1) AS predicted_nrr_delta_pct,
                ROUND(churn_prob * 100, 1) AS churn_prob_pct
            FROM account_intelligence_360
            WHERE churn_prob < 0.25 AND predicted_nrr_delta_pct > 5.0
            ORDER BY predicted_nrr_delta_pct DESC, current_arr_usd DESC
            LIMIT 15
            """.strip(),
        )

    if any(k in q for k in ("segment", "region", "industry", "breakdown", "summary", "group")):
        dim = "region" if "region" in q else "industry" if "industry" in q else "segment"
        return (
            f"Portfolio revenue at risk aggregated by {dim}.",
            f"""
            SELECT
                {dim},
                COUNT(*) AS accounts,
                ROUND(SUM(current_arr_usd), 0) AS total_arr_usd,
                ROUND(SUM(arr_at_risk_usd), 0) AS arr_at_risk_usd,
                ROUND(AVG(churn_prob) * 100, 1) AS avg_churn_prob_pct,
                ROUND(AVG(predicted_nrr_delta_pct), 2) AS avg_nrr_delta_pct,
                SUM(CASE WHEN risk_tier IN ('Critical', 'High') THEN 1 ELSE 0 END) AS high_risk_accounts
            FROM account_intelligence_360
            GROUP BY 1
            ORDER BY arr_at_risk_usd DESC
            LIMIT 20
            """.strip(),
        )

    seg_filter = ""
    if "enterprise" in q:
        seg_filter = "WHERE segment = 'Enterprise'"
    elif "mid-market" in q or "mid market" in q:
        seg_filter = "WHERE segment = 'Mid-Market'"
    elif "smb" in q:
        seg_filter = "WHERE segment = 'SMB'"

    return (
        "Highest ARR-at-risk accounts ranked by TensorFlow churn exposure.",
        f"""
        SELECT
            account_id,
            company_name,
            segment,
            plan_tier,
            ROUND(current_arr_usd, 0) AS arr_usd,
            ROUND(churn_prob * 100, 1) AS churn_prob_pct,
            ROUND(arr_at_risk_usd, 0) AS arr_at_risk_usd,
            risk_tier,
            renewal_days_remaining,
            primary_risk_driver
        FROM account_intelligence_360
        {seg_filter}
        ORDER BY arr_at_risk_usd DESC
        LIMIT 15
        """.strip(),
    )


def _format_fallback_answer(question: str, rationale: str, df: pd.DataFrame) -> str:
    if df.empty:
        return f"{rationale} Query returned 0 matching rows for: '{question}'."
    preview = df.head(3).to_dict(orient="records")
    return (
        f"{rationale} Found {len(df)} row(s). "
        f"Top record summary: {preview[0]}"
    )


class TextToSQLService:
    """Converts natural language questions into validated SQL and grounded analytical answers."""

    def __init__(self, warehouse: WarehouseClient, llm: GeminiLLMClient) -> None:
        self.warehouse = warehouse
        self.llm = llm

    def ask(self, question: str) -> dict[str, Any]:
        schema_text = self.warehouse.get_schema_summary()
        dialect = "BigQuery Standard SQL" if self.warehouse.backend_name == "bigquery" else "DuckDB SQL"

        sql_prompt = (
            f"SQL Dialect: {dialect}\n"
            f"Warehouse Schema:\n{schema_text}\n\n"
            f"User Question: {question}\n\n"
            "Write a single safe SELECT query answering this question."
        )

        llm_resp = self.llm.generate(sql_prompt, system_instruction=SYSTEM_PROMPT, temperature=0.1)

        used_fallback = llm_resp is None
        provider = llm_resp.provider if llm_resp else "local-fallback"
        model_name = llm_resp.model if llm_resp else "sql-intent-router"

        if llm_resp is not None:
            candidate_sql = llm_resp.text
            try:
                safe_sql = validate_readonly_sql(candidate_sql, max_rows=100)
                df = self.warehouse.execute_query(safe_sql)
            except Exception as err:
                # One-shot self-healing retry on SQL syntax or schema error
                if isinstance(err, SQLValidationError):
                    raise
                repair_prompt = (
                    f"{sql_prompt}\n\nPrevious SQL:\n{candidate_sql}\n\n"
                    f"Execution Error: {err}\nFix the SQL query and return ONLY the corrected SQL."
                )
                retry_resp = self.llm.generate(
                    repair_prompt, system_instruction=SYSTEM_PROMPT, temperature=0.0
                )
                if retry_resp is None:
                    raise
                safe_sql = validate_readonly_sql(retry_resp.text, max_rows=100)
                df = self.warehouse.execute_query(safe_sql)

            # Summarize results with Gemini
            preview_csv = df.head(15).to_csv(index=False)
            summary_prompt = (
                f"Question: {question}\n"
                f"Executed SQL:\n{safe_sql}\n\n"
                f"Result Rows ({len(df)} total):\n{preview_csv}\n\n"
                "Provide a concise 2-3 sentence executive takeaway citing exact numbers from the rows above."
            )
            summary_resp = self.llm.generate(summary_prompt, temperature=0.25, max_output_tokens=300)
            answer_text = (
                summary_resp.text
                if summary_resp
                else _format_fallback_answer(question, "Query executed successfully.", df)
            )
        else:
            rationale, router_sql = _deterministic_sql_router(question)
            safe_sql = validate_readonly_sql(router_sql, max_rows=100)
            df = self.warehouse.execute_query(safe_sql)
            answer_text = _format_fallback_answer(question, rationale, df)

        # Clean NaN/Timestamp types for JSON serialization
        records = df.where(pd.notna(df), None).to_dict(orient="records")
        for row in records:
            for k, v in list(row.items()):
                if hasattr(v, "isoformat"):
                    row[k] = v.isoformat()

        return {
            "question": question,
            "sql": safe_sql,
            "columns": list(df.columns),
            "rows": records,
            "row_count": len(records),
            "answer": answer_text,
            "provider": provider,
            "model": model_name,
            "used_fallback": used_fallback,
        }
