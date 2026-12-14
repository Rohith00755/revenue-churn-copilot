"""FastAPI application exposing TensorFlow predictions, SQL analytics, and Gemini Copilot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from revguard.api.schemas import CopilotBriefRequest, SimulateRiskRequest, SQLAskRequest
from revguard.config import Settings, get_settings
from revguard.llm.client import GeminiLLMClient
from revguard.llm.copilot import RetentionCopilotService
from revguard.llm.sql_guardrails import SQLValidationError
from revguard.llm.text_to_sql import TextToSQLService
from revguard.ml.predictor import get_predictor
from revguard.warehouse.factory import get_warehouse


WEB_DIR = Path(__file__).resolve().parents[1] / "web"


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    clean = df.where(pd.notna(df), None).to_dict(orient="records")
    for row in clean:
        for k, v in list(row.items()):
            if hasattr(v, "isoformat"):
                row[k] = v.isoformat()
            elif isinstance(v, (np.floating, np.integer)):
                row[k] = v.item()
    return clean


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    app = FastAPI(
        title="RevGuard AI — Revenue & Churn Intelligence Copilot",
        version="0.1.0",
        description="Multi-task TensorFlow churn & NRR intelligence + SQL warehouse + Gemini Copilot.",
    )

    static_dir = WEB_DIR / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        index_path = WEB_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not built.")
        return FileResponse(index_path)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        llm = GeminiLLMClient(cfg)
        wh = get_warehouse(cfg, read_only=True)
        try:
            tables = wh.list_tables()
            acct_cnt = int(
                wh.execute_query("SELECT COUNT(*) AS cnt FROM account_intelligence_360")["cnt"].iloc[0]
            ) if "account_intelligence_360" in tables else 0
        finally:
            wh.close()

        model_ready = (cfg.model_dir / "revguard_multitask.keras").exists()
        return {
            "status": "ok",
            "warehouse_backend": cfg.warehouse_backend,
            "tables": tables,
            "scored_accounts": acct_cnt,
            "model_ready": model_ready,
            "llm_mode": "gemini-live" if llm.is_live_enabled() else "local-fallback",
            "gemini_model": cfg.gemini_model,
            "gcp_project": cfg.gcp_project or None,
        }

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        wh = get_warehouse(cfg, read_only=True)
        try:
            kpi_df = wh.execute_query(
                """
                SELECT
                    COUNT(*) AS total_accounts,
                    ROUND(SUM(current_arr_usd), 2) AS total_arr_usd,
                    ROUND(SUM(arr_at_risk_usd), 2) AS total_arr_at_risk_usd,
                    ROUND(SUM(projected_arr_90d_usd), 2) AS projected_arr_90d_usd,
                    ROUND(AVG(churn_prob), 4) AS avg_churn_prob,
                    ROUND(AVG(predicted_nrr_delta_pct), 2) AS avg_nrr_delta_pct,
                    SUM(CASE WHEN risk_tier IN ('Critical', 'High') THEN 1 ELSE 0 END) AS high_risk_count,
                    SUM(CASE WHEN risk_tier = 'Critical' THEN 1 ELSE 0 END) AS critical_count
                FROM account_intelligence_360
                """
            )
            seg_df = wh.execute_query(
                """
                SELECT
                    segment,
                    COUNT(*) AS accounts,
                    ROUND(SUM(current_arr_usd), 0) AS total_arr_usd,
                    ROUND(SUM(arr_at_risk_usd), 0) AS arr_at_risk_usd,
                    ROUND(AVG(churn_prob) * 100, 1) AS avg_churn_pct,
                    ROUND(AVG(seat_utilization_pct) * 100, 1) AS avg_utilization_pct
                FROM account_intelligence_360
                GROUP BY segment
                ORDER BY arr_at_risk_usd DESC
                """
            )
            tier_df = wh.execute_query(
                """
                SELECT
                    risk_tier,
                    COUNT(*) AS accounts,
                    ROUND(SUM(current_arr_usd), 0) AS total_arr_usd
                FROM account_intelligence_360
                GROUP BY risk_tier
                """
            )
            trend_df = wh.execute_query(
                """
                SELECT
                    strftime(snapshot_month, '%Y-%m') AS month,
                    ROUND(SUM(current_arr_usd) / 1000000.0, 2) AS arr_millions,
                    ROUND(AVG(churned_next_60d) * 100, 2) AS observed_churn_pct,
                    ROUND(AVG(seat_utilization_pct) * 100, 1) AS avg_utilization_pct,
                    SUM(failed_payments_1m) AS failed_payments
                FROM revenue_risk_mart
                GROUP BY 1
                ORDER BY 1
                """
            )
            top_risk_df = wh.execute_query(
                """
                SELECT
                    account_id,
                    company_name,
                    segment,
                    plan_tier,
                    contract_type,
                    ROUND(current_arr_usd, 0) AS current_arr_usd,
                    ROUND(churn_prob, 4) AS churn_prob,
                    risk_tier,
                    ROUND(predicted_nrr_delta_pct, 2) AS predicted_nrr_delta_pct,
                    ROUND(arr_at_risk_usd, 0) AS arr_at_risk_usd,
                    renewal_days_remaining,
                    ROUND(seat_utilization_pct, 3) AS seat_utilization_pct,
                    rolling_3m_failed_payments,
                    rolling_3m_high_tickets,
                    primary_risk_driver
                FROM account_intelligence_360
                ORDER BY arr_at_risk_usd DESC
                LIMIT 12
                """
            )
        finally:
            wh.close()

        return {
            "kpis": _df_to_records(kpi_df)[0],
            "segments": _df_to_records(seg_df),
            "risk_tiers": _df_to_records(tier_df),
            "monthly_trend": _df_to_records(trend_df),
            "top_at_risk": _df_to_records(top_risk_df),
        }

    @app.get("/api/accounts")
    def list_accounts(
        segment: str | None = Query(default=None),
        risk_tier: str | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int = Query(default=30, ge=1, le=200),
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: dict[str, Any] = {}
        if segment and segment != "All":
            clauses.append("segment = $segment")
            params["segment"] = segment
        if risk_tier and risk_tier != "All":
            clauses.append("risk_tier = $risk_tier")
            params["risk_tier"] = risk_tier
        if search:
            clauses.append("(LOWER(company_name) LIKE LOWER($search) OR LOWER(account_id) LIKE LOWER($search))")
            params["search"] = f"%{search.strip()}%"

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
        SELECT
            account_id,
            company_name,
            segment,
            industry,
            plan_tier,
            contract_type,
            csm_owner,
            ROUND(current_arr_usd, 0) AS current_arr_usd,
            ROUND(churn_prob, 4) AS churn_prob,
            risk_tier,
            ROUND(predicted_nrr_delta_pct, 2) AS predicted_nrr_delta_pct,
            ROUND(arr_at_risk_usd, 0) AS arr_at_risk_usd,
            renewal_days_remaining,
            ROUND(seat_utilization_pct, 3) AS seat_utilization_pct,
            primary_risk_driver
        FROM account_intelligence_360
        {where_sql}
        ORDER BY arr_at_risk_usd DESC
        LIMIT {int(limit)}
        """

        wh = get_warehouse(cfg, read_only=True)
        try:
            df = wh.execute_query(sql, params or None)
        finally:
            wh.close()
        return {"accounts": _df_to_records(df), "count": len(df)}

    @app.get("/api/accounts/{account_id}")
    def account_detail(account_id: str) -> dict[str, Any]:
        wh = get_warehouse(cfg, read_only=True)
        try:
            snap_df = wh.execute_query(
                "SELECT * FROM latest_account_snapshot WHERE account_id = $acc_id",
                {"acc_id": account_id},
            )
            if snap_df.empty:
                raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found.")

            hist_df = wh.execute_query(
                """
                SELECT
                    strftime(snapshot_month, '%Y-%m') AS month,
                    ROUND(current_arr_usd, 0) AS current_arr_usd,
                    ROUND(seat_utilization_pct, 3) AS seat_utilization_pct,
                    api_calls,
                    ROUND(feature_adoption_score, 1) AS feature_adoption_score,
                    ticket_count_1m,
                    failed_payments_1m
                FROM revenue_risk_mart
                WHERE account_id = $acc_id
                ORDER BY snapshot_month
                """,
                {"acc_id": account_id},
            )
            tickets_df = wh.execute_query(
                """
                SELECT ticket_id, strftime(ticket_month, '%Y-%m') AS month, severity, category,
                       ROUND(resolution_hours, 1) AS resolution_hours, cs_sentiment_score, escalated
                FROM support_tickets
                WHERE account_id = $acc_id
                ORDER BY ticket_month DESC
                LIMIT 8
                """,
                {"acc_id": account_id},
            )
            billing_df = wh.execute_query(
                """
                SELECT event_id, strftime(event_month, '%Y-%m') AS month,
                       ROUND(invoice_amount_usd, 2) AS invoice_amount_usd,
                       payment_status, days_past_due, discount_pct, expansion_flag
                FROM billing_events
                WHERE account_id = $acc_id
                ORDER BY event_month DESC
                LIMIT 6
                """,
                {"acc_id": account_id},
            )
        finally:
            wh.close()

        predictor = get_predictor(cfg)
        prediction = predictor.score_dataframe(snap_df, include_attributions=True, top_k=6)[0]
        return {
            "account": _df_to_records(snap_df)[0],
            "prediction": prediction,
            "history": _df_to_records(hist_df),
            "recent_tickets": _df_to_records(tickets_df),
            "recent_billing": _df_to_records(billing_df),
        }

    @app.post("/api/simulate")
    def simulate_risk(req: SimulateRiskRequest) -> dict[str, Any]:
        wh = get_warehouse(cfg, read_only=True)
        try:
            snap_df = wh.execute_query(
                "SELECT * FROM latest_account_snapshot WHERE account_id = $acc_id",
                {"acc_id": req.account_id},
            )
        finally:
            wh.close()

        if snap_df.empty:
            raise HTTPException(status_code=404, detail=f"Account '{req.account_id}' not found.")

        predictor = get_predictor(cfg)
        baseline = predictor.score_dataframe(snap_df, include_attributions=True, top_k=5)[0]

        sim_df = snap_df.copy()
        updates = req.model_dump(exclude={"account_id"}, exclude_none=True)
        for col, val in updates.items():
            sim_df.loc[:, col] = val

        if req.seat_utilization_pct is not None:
            seats = float(sim_df["seats_purchased"].iloc[0])
            sim_df.loc[:, "active_users"] = int(round(seats * req.seat_utilization_pct))
            sim_df.loc[:, "telemetry_missing_flag"] = 0
            roll_u = sim_df["rolling_3m_avg_utilization"].iloc[0]
            if pd.notna(roll_u):
                sim_df.loc[:, "usage_trend_delta_3m"] = req.seat_utilization_pct - float(roll_u)

        if req.renewal_days_remaining is not None:
            sim_df.loc[:, "renewal_window_60d_flag"] = 1 if req.renewal_days_remaining <= 60 else 0

        simulated = predictor.score_dataframe(sim_df, include_attributions=True, top_k=5)[0]
        return {
            "account_id": req.account_id,
            "baseline": baseline,
            "simulated": simulated,
            "arr_saved_usd": round(baseline["arr_at_risk_usd"] - simulated["arr_at_risk_usd"], 2),
            "churn_prob_delta": round(simulated["churn_prob"] - baseline["churn_prob"], 4),
        }

    @app.get("/api/model/metrics")
    def model_metrics() -> dict[str, Any]:
        report_path = cfg.model_dir / "training_report.json"
        if not report_path.exists():
            raise HTTPException(status_code=404, detail="Training report not found. Run revguard.ml.train.")
        return json.loads(report_path.read_text(encoding="utf-8"))

    @app.post("/api/sql/ask")
    def sql_ask(req: SQLAskRequest) -> dict[str, Any]:
        wh = get_warehouse(cfg, read_only=True)
        try:
            service = TextToSQLService(wh, GeminiLLMClient(cfg))
            return service.ask(req.question)
        except SQLValidationError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except Exception as err:
            raise HTTPException(status_code=500, detail=f"Query failed: {err}") from err
        finally:
            wh.close()

    @app.post("/api/copilot/brief")
    def copilot_brief(req: CopilotBriefRequest) -> dict[str, Any]:
        wh = get_warehouse(cfg, read_only=True)
        try:
            service = RetentionCopilotService(
                warehouse=wh,
                predictor=get_predictor(cfg),
                llm=GeminiLLMClient(cfg),
                settings=cfg,
            )
            return service.generate_account_brief(req.account_id)
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        finally:
            wh.close()

    return app


app = create_app()
