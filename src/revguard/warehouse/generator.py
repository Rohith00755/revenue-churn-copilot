"""Realistic B2B SaaS multi-table data generator for RevGuard AI."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd


SEGMENTS = ["Enterprise", "Mid-Market", "SMB"]
INDUSTRIES = ["FinTech", "Healthcare", "SaaS", "Retail", "Logistics", "Media"]
REGIONS = ["North America", "EMEA", "APAC", "LATAM"]
CSM_OWNERS = [
    "Aarav Mehta",
    "Elena Rostova",
    "Marcus Vance",
    "Priya Nair",
    "Liam O'Connor",
    "Sofia Alvarez",
]
TICKET_CATEGORIES = [
    "api_latency",
    "bug",
    "onboarding",
    "permissions",
    "billing",
    "feature_request",
]


def _month_starts(start_year: int = 2025, start_month: int = 7, count: int = 12) -> list[date]:
    months: list[date] = []
    y, m = start_year, start_month
    for _ in range(count):
        months.append(date(y, m, 1))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def generate_saas_dataset(
    n_accounts: int = 1200,
    n_months: int = 12,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Generate 4 relational SaaS tables with realistic temporal drift and missingness."""
    rng = np.random.default_rng(seed)
    months = _month_starts(2025, 7, n_months)

    # 1. Accounts dimension table
    segments = rng.choice(SEGMENTS, size=n_accounts, p=[0.18, 0.37, 0.45])
    industries = rng.choice(INDUSTRIES, size=n_accounts)
    regions = rng.choice(REGIONS, size=n_accounts, p=[0.46, 0.27, 0.19, 0.08])

    plan_tiers: list[str] = []
    contract_types: list[str] = []
    base_arrs: list[float] = []
    seats_list: list[int] = []
    exec_sponsors: list[int] = []

    for seg in segments:
        if seg == "Enterprise":
            plan_tiers.append(rng.choice(["Scale", "Enterprise"], p=[0.25, 0.75]))
            contract_types.append(rng.choice(["Annual", "Multi-Year"], p=[0.52, 0.48]))
            arr = float(np.round(rng.lognormal(mean=11.7, sigma=0.42), -2))
            arr = float(np.clip(arr, 72000.0, 360000.0))
            seats = int(np.clip(arr / rng.uniform(550, 820), 60, 500))
            exec_sponsors.append(int(rng.random() < 0.78))
        elif seg == "Mid-Market":
            plan_tiers.append(rng.choice(["Growth", "Scale"], p=[0.55, 0.45]))
            contract_types.append(rng.choice(["Monthly", "Annual", "Multi-Year"], p=[0.22, 0.65, 0.13]))
            arr = float(np.round(rng.lognormal(mean=10.45, sigma=0.38), -2))
            arr = float(np.clip(arr, 18000.0, 74000.0))
            seats = int(np.clip(arr / rng.uniform(450, 720), 18, 120))
            exec_sponsors.append(int(rng.random() < 0.52))
        else:
            plan_tiers.append(rng.choice(["Starter", "Growth"], p=[0.68, 0.32]))
            contract_types.append(rng.choice(["Monthly", "Annual"], p=[0.62, 0.38]))
            arr = float(np.round(rng.lognormal(mean=8.95, sigma=0.45), -1))
            arr = float(np.clip(arr, 2400.0, 17800.0))
            seats = int(np.clip(arr / rng.uniform(320, 620), 3, 28))
            exec_sponsors.append(int(rng.random() < 0.20))

        base_arrs.append(arr)
        seats_list.append(seats)

    account_ids = [f"ACC-{i + 1:04d}" for i in range(n_accounts)]
    prefixes = ["Apex", "Nova", "Vertex", "Helios", "Pulse", "Strata", "Vanguard", "Cobalt", "Aether", "Meridian"]
    suffixes = ["Labs", "Cloud", "Systems", "Dynamics", "AI", "Works", "Analytics", "Tech", "Group", "Global"]
    company_names = [
        f"{prefixes[i % len(prefixes)]} {suffixes[(i // len(prefixes)) % len(suffixes)]} {i + 1}"
        for i in range(n_accounts)
    ]

    signup_offsets_days = rng.integers(90, 1100, size=n_accounts)
    signup_dates = [
        (pd.Timestamp("2025-07-01") - pd.Timedelta(days=int(d))).date()
        for d in signup_offsets_days
    ]

    accounts_df = pd.DataFrame(
        {
            "account_id": account_ids,
            "company_name": company_names,
            "segment": segments,
            "industry": industries,
            "region": regions,
            "plan_tier": plan_tiers,
            "contract_type": contract_types,
            "base_arr_usd": base_arrs,
            "seats_purchased": seats_list,
            "signup_date": signup_dates,
            "csm_owner": rng.choice(CSM_OWNERS, size=n_accounts),
            "executive_sponsor_engaged": exec_sponsors,
        }
    )

    # Latent customer archetype determines longitudinal behavior
    archetypes = rng.choice(
        ["healthy_growth", "steady", "gradual_decay", "billing_stress", "support_friction"],
        size=n_accounts,
        p=[0.26, 0.40, 0.16, 0.08, 0.10],
    )

    usage_rows: list[dict[str, Any]] = []
    billing_rows: list[dict[str, Any]] = []
    ticket_rows: list[dict[str, Any]] = []
    event_counter = 1
    ticket_counter = 1

    for idx in range(n_accounts):
        acc_id = account_ids[idx]
        seg = segments[idx]
        ctype = contract_types[idx]
        seats = seats_list[idx]
        arr = base_arrs[idx]
        exec_sp = exec_sponsors[idx]
        arch = archetypes[idx]

        init_util = {
            "healthy_growth": rng.uniform(0.72, 0.96),
            "steady": rng.uniform(0.55, 0.80),
            "gradual_decay": rng.uniform(0.52, 0.78),
            "billing_stress": rng.uniform(0.42, 0.72),
            "support_friction": rng.uniform(0.45, 0.76),
        }[arch]

        init_adoption = {
            "healthy_growth": rng.uniform(68.0, 92.0),
            "steady": rng.uniform(52.0, 76.0),
            "gradual_decay": rng.uniform(44.0, 68.0),
            "billing_stress": rng.uniform(40.0, 66.0),
            "support_friction": rng.uniform(38.0, 65.0),
        }[arch]

        base_api = seats * rng.uniform(420.0, 1450.0)
        renewal_anchor = int(rng.integers(15, 360))
        prev_api_val = base_api
        recent_failed = 0
        recent_tickets = 0
        recent_high_tickets = 0
        recent_escalations = 0
        recent_dpd = 0

        for m_idx, snap_month in enumerate(months):
            # Monthly trajectory evolution
            if arch == "healthy_growth":
                util_step = rng.normal(0.014, 0.025)
                api_growth = rng.normal(0.055, 0.06)
                adopt_step = rng.normal(0.8, 1.8)
            elif arch == "steady":
                util_step = rng.normal(0.001, 0.03)
                api_growth = rng.normal(0.01, 0.07)
                adopt_step = rng.normal(0.1, 2.0)
            elif arch == "gradual_decay":
                util_step = rng.normal(-0.034, 0.035)
                api_growth = rng.normal(-0.075, 0.08)
                adopt_step = rng.normal(-2.1, 2.4)
            elif arch == "billing_stress":
                util_step = rng.normal(-0.018, 0.035)
                api_growth = rng.normal(-0.04, 0.08)
                adopt_step = rng.normal(-1.0, 2.2)
            else:  # support_friction
                util_step = rng.normal(-0.022, 0.04)
                api_growth = rng.normal(-0.05, 0.09)
                adopt_step = rng.normal(-1.4, 2.5)

            init_util = float(np.clip(init_util + util_step, 0.08, 1.25))
            init_adoption = float(np.clip(init_adoption + adopt_step, 8.0, 99.0))
            curr_api = max(80.0, prev_api_val * (1.0 + api_growth))
            api_mom = (curr_api - prev_api_val) / max(prev_api_val, 1.0)
            prev_api_val = curr_api

            if ctype == "Monthly":
                renewal_days = int(rng.integers(3, 30))
            else:
                renewal_days = int((renewal_anchor - m_idx * 30) % 365)
                if renewal_days == 0:
                    renewal_days = 1

            # Realistic occasional ARR expansion or contraction along timeline
            if arch == "healthy_growth" and m_idx in (4, 8, 10) and rng.random() < 0.25:
                arr = float(np.round(arr * rng.uniform(1.06, 1.18), 2))
                expansion_flag = 1
            elif arch in ("gradual_decay", "billing_stress") and m_idx in (5, 9) and rng.random() < 0.14:
                arr = float(np.round(arr * rng.uniform(0.84, 0.94), 2))
                expansion_flag = 0
            else:
                expansion_flag = 0

            # Billing event generation
            fail_prob = 0.015
            late_prob = 0.04
            if arch == "billing_stress":
                fail_prob = 0.24 if m_idx >= 3 else 0.10
                late_prob = 0.30
            elif arch == "gradual_decay" and m_idx >= 6:
                fail_prob = 0.08
                late_prob = 0.14
            elif seg == "SMB":
                fail_prob += 0.025
                late_prob += 0.04

            r_bill = rng.random()
            if r_bill < fail_prob:
                p_status = "failed"
                dpd = int(rng.integers(14, 48))
                failed_now = 1
            elif r_bill < fail_prob + late_prob:
                p_status = "late"
                dpd = int(rng.integers(4, 18))
                failed_now = 0
            else:
                p_status = "paid"
                dpd = 0
                failed_now = 0

            discount = float(np.round(rng.choice([0.0, 5.0, 10.0, 15.0, 20.0], p=[0.55, 0.15, 0.15, 0.10, 0.05]), 1))
            billing_rows.append(
                {
                    "event_id": f"INV-{event_counter:06d}",
                    "account_id": acc_id,
                    "event_month": snap_month,
                    "invoice_amount_usd": float(np.round(arr / 12.0, 2)),
                    "payment_status": p_status,
                    "days_past_due": dpd,
                    "discount_pct": discount,
                    "expansion_flag": expansion_flag,
                }
            )
            event_counter += 1

            # Support tickets generation
            lam_tickets = {
                "healthy_growth": 0.35,
                "steady": 0.55,
                "gradual_decay": 0.85,
                "billing_stress": 1.15,
                "support_friction": 2.35 if m_idx >= 2 else 1.1,
            }[arch]
            if seg == "Enterprise":
                lam_tickets *= 1.35

            n_tix = int(rng.poisson(lam_tickets))
            tix_high = 0
            tix_esc = 0
            sentiments: list[float] = []

            for _ in range(n_tix):
                if arch == "support_friction":
                    sev = str(rng.choice(["low", "medium", "high", "critical"], p=[0.12, 0.33, 0.35, 0.20]))
                    cat = str(rng.choice(["api_latency", "bug", "permissions", "onboarding", "billing"], p=[0.38, 0.32, 0.12, 0.10, 0.08]))
                    sent = float(np.clip(rng.normal(-0.38, 0.28), -1.0, 0.6))
                    frt = float(np.round(rng.uniform(4.0, 26.0), 2))
                    res_h = float(np.round(rng.uniform(18.0, 96.0), 2))
                elif arch == "billing_stress":
                    sev = str(rng.choice(["low", "medium", "high", "critical"], p=[0.20, 0.45, 0.25, 0.10]))
                    cat = str(rng.choice(["billing", "permissions", "onboarding", "bug"], p=[0.58, 0.15, 0.15, 0.12]))
                    sent = float(np.clip(rng.normal(-0.22, 0.26), -1.0, 0.7))
                    frt = float(np.round(rng.uniform(2.0, 16.0), 2))
                    res_h = float(np.round(rng.uniform(8.0, 56.0), 2))
                else:
                    sev = str(rng.choice(["low", "medium", "high", "critical"], p=[0.48, 0.36, 0.13, 0.03]))
                    cat = str(rng.choice(TICKET_CATEGORIES, p=[0.14, 0.16, 0.20, 0.15, 0.10, 0.25]))
                    sent = float(np.clip(rng.normal(0.24, 0.30), -0.8, 1.0))
                    frt = float(np.round(rng.uniform(0.5, 8.0), 2))
                    res_h = float(np.round(rng.uniform(3.0, 32.0), 2))

                esc = int((sev in ("high", "critical")) and (rng.random() < (0.48 if arch == "support_friction" else 0.18)))
                if sev in ("high", "critical"):
                    tix_high += 1
                tix_esc += esc
                sentiments.append(sent)

                ticket_rows.append(
                    {
                        "ticket_id": f"TKT-{ticket_counter:06d}",
                        "account_id": acc_id,
                        "ticket_month": snap_month,
                        "severity": sev,
                        "category": cat,
                        "first_response_hours": frt,
                        "resolution_hours": res_h,
                        "cs_sentiment_score": float(np.round(sent, 3)),
                        "escalated": esc,
                    }
                )
                ticket_counter += 1

            # Update short rolling memory for realistic label generation
            recent_failed = min(3, int(round(recent_failed * 0.55)) + failed_now)
            recent_tickets = min(10, int(round(recent_tickets * 0.55)) + n_tix)
            recent_high_tickets = min(6, int(round(recent_high_tickets * 0.55)) + tix_high)
            recent_escalations = min(4, int(round(recent_escalations * 0.55)) + tix_esc)
            recent_dpd = max(int(recent_dpd * 0.5), dpd)
            avg_sent = float(np.mean(sentiments)) if sentiments else 0.15

            # Realistic telemetry + survey missingness
            miss_tel_prob = 0.045 if arch in ("gradual_decay", "billing_stress") else 0.018
            telemetry_missing = rng.random() < miss_tel_prob
            active_users_val: int | None = None if telemetry_missing else int(max(1, round(seats * init_util)))
            api_calls_val: int | None = None if telemetry_missing else int(round(curr_api))

            nps_miss_prob = 0.28 if init_util < 0.45 else 0.14
            if rng.random() < nps_miss_prob:
                nps_val: float | None = None
            else:
                raw_nps = (init_util - 0.52) * 85.0 + avg_sent * 32.0 + rng.normal(0.0, 14.0)
                nps_val = float(np.round(np.clip(raw_nps, -100.0, 100.0), 1))

            session_mins = float(np.round(np.clip(11.0 + init_util * 24.0 + rng.normal(0, 4.0), 2.0, 68.0), 2))

            # Non-linear ground-truth risk equation (realistic interactions + irreducible stochasticity)
            renewal_near = 1.0 if renewal_days <= 60 else 0.0
            logit = (
                -2.65
                + 2.35 * max(0.0, 0.58 - init_util)
                + 1.65 * max(0.0, -api_mom)
                + 0.025 * max(0.0, 55.0 - init_adoption)
                + 0.85 * recent_failed
                + 0.026 * recent_dpd
                + 0.42 * recent_high_tickets
                + 0.65 * recent_escalations
                + 1.15 * max(0.0, -avg_sent)
                + 0.75 * renewal_near * max(0.0, 0.65 - init_util) * 2.0
                + (0.55 if (seg == "Enterprise" and exec_sp == 0 and renewal_near > 0) else 0.0)
                + (0.45 if ctype == "Monthly" else -0.25 if ctype == "Multi-Year" else 0.0)
                + (0.35 if telemetry_missing else 0.0)
                + rng.normal(0.0, 0.42)
            )
            churn_p = float(_sigmoid(logit))
            churned = int(rng.random() < churn_p)

            # Continuous NRR delta target (-100% if churned, else expansion/contraction continuum)
            if churned == 1:
                nrr_delta = float(np.round(np.clip(rng.normal(-94.0, 7.0), -100.0, -70.0), 2))
            else:
                raw_nrr = (
                    (init_util - 0.64) * 32.0
                    + api_mom * 18.0
                    + (init_adoption - 60.0) * 0.22
                    - recent_failed * 8.0
                    - recent_high_tickets * 2.5
                    + rng.normal(0.0, 5.5)
                )
                nrr_delta = float(np.round(np.clip(raw_nrr, -40.0, 48.0), 2))

            usage_rows.append(
                {
                    "account_id": acc_id,
                    "snapshot_month": snap_month,
                    "active_users": active_users_val,
                    "api_calls": api_calls_val,
                    "feature_adoption_score": float(np.round(init_adoption, 2)),
                    "avg_session_minutes": session_mins,
                    "nps_score": nps_val,
                    "current_arr_usd": arr,
                    "renewal_days_remaining": renewal_days,
                    "churned_next_60d": churned,
                    "nrr_delta_next_90d_pct": nrr_delta,
                }
            )

    usage_df = pd.DataFrame(usage_rows)
    # Keep nullable integer columns as Float64/Int64 so DuckDB stores true NULLs cleanly
    usage_df["active_users"] = usage_df["active_users"].astype("Int64")
    usage_df["api_calls"] = usage_df["api_calls"].astype("Int64")

    billing_df = pd.DataFrame(billing_rows)
    tickets_df = pd.DataFrame(ticket_rows)

    return {
        "accounts": accounts_df,
        "monthly_usage_metrics": usage_df,
        "billing_events": billing_df,
        "support_tickets": tickets_df,
    }
