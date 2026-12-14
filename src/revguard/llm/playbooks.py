"""Retention playbook RAG retriever grounded in curated markdown playbooks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PlaybookDoc:
    """Loaded retention playbook document."""

    slug: str
    title: str
    content: str


def load_playbooks(playbooks_dir: Path) -> list[PlaybookDoc]:
    """Load all markdown playbooks from disk."""
    docs: list[PlaybookDoc] = []
    for md_file in sorted(playbooks_dir.glob("*.md")):
        raw = md_file.read_text(encoding="utf-8").strip()
        first_line = raw.splitlines()[0].lstrip("#").strip() if raw else md_file.stem
        title = first_line.replace("Playbook:", "").strip()
        docs.append(PlaybookDoc(slug=md_file.stem, title=title, content=raw))
    return docs


def retrieve_relevant_playbooks(
    account_row: dict[str, Any],
    prediction: dict[str, Any],
    playbooks_dir: Path,
    top_k: int = 2,
) -> list[PlaybookDoc]:
    """Score and retrieve top playbooks matching account telemetry, billing, support, and ML risk."""
    docs = load_playbooks(playbooks_dir)
    if not docs:
        return []

    churn_prob = float(prediction.get("churn_prob", 0.0))
    nrr_delta = float(prediction.get("predicted_nrr_delta_pct", 0.0))
    segment = str(account_row.get("segment", ""))
    exec_sp = int(account_row.get("executive_sponsor_engaged", 1) or 0)
    renewal_days = int(account_row.get("renewal_days_remaining", 180) or 180)
    util = float(account_row.get("seat_utilization_pct") or 0.55)
    api_mom = float(account_row.get("api_calls_mom_pct") or 0.0)
    failed_3m = int(account_row.get("rolling_3m_failed_payments") or 0)
    max_dpd = int(account_row.get("rolling_3m_max_dpd") or 0)
    high_tix = int(account_row.get("rolling_3m_high_tickets") or 0)
    esc_tix = int(account_row.get("rolling_3m_escalations") or 0)
    sentiment = float(account_row.get("rolling_3m_avg_sentiment") or 0.0)
    onboard_tix = int(account_row.get("onboarding_tickets_1m") or 0)

    scored: list[tuple[float, PlaybookDoc]] = []
    for doc in docs:
        score = 0.0
        slug = doc.slug.lower()
        if "enterprise_sponsor" in slug:
            if segment in ("Enterprise", "Mid-Market"):
                score += 1.5
            if exec_sp == 0 and renewal_days <= 90:
                score += 3.0
            if churn_prob >= 0.45:
                score += 1.5
        elif "payment_recovery" in slug:
            score += failed_3m * 3.0
            if max_dpd >= 10:
                score += 2.5
        elif "onboarding_utilization" in slug:
            if util < 0.50:
                score += 3.0
            if api_mom < -0.15:
                score += 1.8
            score += onboard_tix * 1.5
        elif "technical_sla" in slug:
            score += high_tix * 2.0 + esc_tix * 2.8
            if sentiment < -0.15:
                score += 2.2
        elif "expansion_nrr" in slug:
            if churn_prob < 0.25 and nrr_delta > 4.0:
                score += 4.5
            if util >= 0.80 and api_mom > 0.08:
                score += 2.5

        scored.append((score, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]
