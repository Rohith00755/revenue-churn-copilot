"""Pydantic request and response schemas for RevGuard AI API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SQLAskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


class CopilotBriefRequest(BaseModel):
    account_id: str = Field(..., min_length=3, max_length=64)


class SimulateRiskRequest(BaseModel):
    account_id: str = Field(..., min_length=3, max_length=64)
    seat_utilization_pct: float | None = Field(default=None, ge=0.0, le=1.5)
    api_calls_mom_pct: float | None = Field(default=None, ge=-0.95, le=2.0)
    feature_adoption_score: float | None = Field(default=None, ge=0.0, le=100.0)
    rolling_3m_failed_payments: int | None = Field(default=None, ge=0, le=10)
    rolling_3m_max_dpd: int | None = Field(default=None, ge=0, le=120)
    rolling_3m_high_tickets: int | None = Field(default=None, ge=0, le=20)
    rolling_3m_avg_sentiment: float | None = Field(default=None, ge=-1.0, le=1.0)
    executive_sponsor_engaged: int | None = Field(default=None, ge=0, le=1)
    renewal_days_remaining: int | None = Field(default=None, ge=1, le=365)
