"""Retention Copilot combining SQL account context, TensorFlow inference, and Playbook RAG."""

from __future__ import annotations

import json
import re
from typing import Any

from revguard.config import Settings, get_settings
from revguard.llm.client import GeminiLLMClient
from revguard.llm.playbooks import PlaybookDoc, retrieve_relevant_playbooks
from revguard.ml.predictor import RevGuardPredictor
from revguard.warehouse.base import WarehouseClient


COPILOT_SYSTEM_PROMPT = """You are RevGuard AI, an enterprise Customer Success & Revenue Retention Copilot.
You combine live SQL telemetry, TensorFlow churn/NRR predictions, and internal retention playbooks.
Always ground every recommendation in exact metrics provided in context—never invent numbers.
Return valid JSON with keys:
- executive_summary (string, 2-3 crisp sentences)
- root_causes (array of 3 concise bullet strings)
- action_plan (array of 3 objects with keys: action, owner, timeline)
- customer_email_subject (string)
- customer_email_body (string, personalized, empathetic, under 160 words)
"""


def _build_deterministic_brief(
    account: dict[str, Any],
    prediction: dict[str, Any],
    playbooks: list[PlaybookDoc],
) -> dict[str, Any]:
    company = account["company_name"]
    seg = account["segment"]
    arr = float(account["current_arr_usd"])
    churn_pct = round(prediction["churn_prob"] * 100.0, 1)
    nrr_pct = prediction["predicted_nrr_delta_pct"]
    renewal_days = int(account.get("renewal_days_remaining", 90))
    csm = account.get("csm_owner", "Account CSM")

    top_drivers = prediction.get("top_drivers", [])
    driver_labels = [
        f"{d['label']} ({d['value']})" if d.get("value") is not None else d["label"]
        for d in top_drivers[:3]
    ]

    util_pct = (
        f"{round(float(account['seat_utilization_pct']) * 100, 1)}%"
        if account.get("seat_utilization_pct") is not None
        else "missing telemetry"
    )
    failed_3m = int(account.get("rolling_3m_failed_payments") or 0)
    high_tix = int(account.get("rolling_3m_high_tickets") or 0)

    is_expansion = prediction["churn_prob"] < 0.25 and nrr_pct > 5.0

    if is_expansion:
        summary = (
            f"{company} ({seg}, ${arr:,.0f} ARR) shows healthy engagement with {util_pct} seat "
            f"utilization and low {churn_pct}% churn risk. The TensorFlow model forecasts "
            f"{nrr_pct:+.1f}% 90-day NRR expansion potential ahead of renewal in {renewal_days} days."
        )
        email_subject = f"Unlocking additional capacity & team workflows for {company}"
        email_body = (
            f"Hi {company} team,\n\n"
            f"We noticed strong adoption across your workspace ({util_pct} seat utilization) and wanted "
            f"to share a quick usage benchmark ahead of your upcoming milestone.\n\n"
            f"Would you be open to a 20-minute session this week to review capacity planning and "
            f"higher-tier governance options so your team avoids seat bottlenecks?\n\n"
            f"Best regards,\n{csm}"
        )
        actions = [
            {
                "action": "Share seat saturation & API momentum brief with account champion",
                "owner": csm,
                "timeline": "Within 3 business days",
            },
            {
                "action": "Prepare tiered seat true-up and multi-year lock-in quote",
                "owner": "Account Executive",
                "timeline": "Within 7 business days",
            },
            {
                "action": "Invite champion to Executive Advisory Board / case study",
                "owner": "Customer Marketing",
                "timeline": "Within 14 days",
            },
        ]
    else:
        summary = (
            f"{company} ({seg}, ${arr:,.0f} ARR) is flagged at {churn_pct}% 60-day churn risk "
            f"(${prediction['arr_at_risk_usd']:,.0f} ARR at risk; projected NRR {nrr_pct:+.1f}%) "
            f"with renewal in {renewal_days} days. Key signals include {util_pct} seat utilization, "
            f"{failed_3m} failed payments (3m), and {high_tix} high-severity support tickets (3m)."
        )
        email_subject = f"Executive check-in & workflow optimization plan for {company}"
        email_body = (
            f"Hi {company} team,\n\n"
            f"I'm {csm}, your Customer Success lead. Ahead of your upcoming renewal window "
            f"({renewal_days} days), I wanted to partner closely to make sure your team is getting "
            f"full value from your active seats and that any recent support or billing friction is fully resolved.\n\n"
            f"Could we schedule a focused 30-minute success & roadmap review next week?\n\n"
            f"Best regards,\n{csm}"
        )
        actions = [
            {
                "action": f"Execute '{playbooks[0].title}' checklist and align on 30-day recovery targets"
                if playbooks
                else "Schedule immediate CSM executive health check-in",
                "owner": csm,
                "timeline": "Within 48 hours",
            },
            {
                "action": "Resolve open high-severity support tickets and billing blockers before renewal T-30"
                if (high_tix > 0 or failed_3m > 0)
                else "Run targeted role-based enablement session for inactive seat holders",
                "owner": "Support & Billing Ops" if (high_tix > 0 or failed_3m > 0) else "Solutions Engineering",
                "timeline": "Within 5 business days",
            },
            {
                "action": "Engage executive sponsor with ROI scorecard and flexible renewal options",
                "owner": "VP Customer Success / AE",
                "timeline": "Within 10 business days",
            },
        ]

    return {
        "executive_summary": summary,
        "root_causes": driver_labels or ["Sustained usage contraction vs historical baseline"],
        "action_plan": actions,
        "customer_email_subject": email_subject,
        "customer_email_body": email_body,
    }


def _extract_json_block(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "executive_summary" in parsed:
            return parsed
    except Exception:
        return None
    return None


class RetentionCopilotService:
    """Combines SQL warehouse telemetry, TensorFlow risk attributions, and RAG playbooks."""

    def __init__(
        self,
        warehouse: WarehouseClient,
        predictor: RevGuardPredictor,
        llm: GeminiLLMClient,
        settings: Settings | None = None,
    ) -> None:
        self.warehouse = warehouse
        self.predictor = predictor
        self.llm = llm
        self.cfg = settings or get_settings()

    def generate_account_brief(self, account_id: str) -> dict[str, Any]:
        acct_df = self.warehouse.execute_query(
            "SELECT * FROM latest_account_snapshot WHERE account_id = $acc_id",
            {"acc_id": account_id},
        )
        if acct_df.empty:
            raise KeyError(f"Account '{account_id}' not found in warehouse.")

        pred = self.predictor.score_dataframe(acct_df, include_attributions=True, top_k=5)[0]
        acct_record = acct_df.iloc[0].to_dict()
        for k, v in list(acct_record.items()):
            if hasattr(v, "isoformat"):
                acct_record[k] = v.isoformat()

        playbooks = retrieve_relevant_playbooks(
            acct_record, pred, self.cfg.playbooks_dir, top_k=2
        )

        playbook_context = "\n\n".join(
            f"### {pb.title}\n{pb.content}" for pb in playbooks
        )

        prompt = (
            f"Account Profile & SQL Telemetry:\n{json.dumps(acct_record, default=str, indent=2)}\n\n"
            f"TensorFlow Multi-Task Risk Prediction & Gradient Drivers:\n{json.dumps(pred, indent=2)}\n\n"
            f"Matched Retention Playbooks:\n{playbook_context}\n\n"
            "Generate the structured JSON retention brief."
        )

        llm_resp = self.llm.generate(
            prompt,
            system_instruction=COPILOT_SYSTEM_PROMPT,
            temperature=0.25,
            max_output_tokens=1100,
        )

        parsed_brief = _extract_json_block(llm_resp.text) if llm_resp else None
        if parsed_brief is not None and llm_resp is not None:
            brief = parsed_brief
            provider = llm_resp.provider
            model_name = llm_resp.model
            used_fallback = False
        else:
            brief = _build_deterministic_brief(acct_record, pred, playbooks)
            provider = "local-fallback"
            model_name = "rag-playbook-synthesizer"
            used_fallback = True

        return {
            "account_id": account_id,
            "company_name": acct_record["company_name"],
            "prediction": pred,
            "matched_playbooks": [{"slug": p.slug, "title": p.title} for p in playbooks],
            "brief": brief,
            "provider": provider,
            "model": model_name,
            "used_fallback": used_fallback,
        }
