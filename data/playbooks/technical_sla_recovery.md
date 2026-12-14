# Playbook: Technical Escalation & SLA Recovery

**Target Triggers:**
- `critical_or_high_tickets_3m >= 2` OR `escalated_tickets_3m >= 1`
- Negative support sentiment (`avg_cs_sentiment < -0.20`) or `api_latency` / `bug` tickets

## Recommended Actions
1. **Dedicated Engineering Triage**: Assign a Staff Support Engineer to own open `high`/`critical` tickets until P95 resolution time drops below SLA target.
2. **Transparent Root-Cause Brief**: Deliver a blameless RCA summary with concrete mitigation timelines before the next stakeholder check-in.
3. **API Rate-Limit & Webhook Tuning**: Review `api_calls_mom_pct` drops to detect silent integration failures or auth token expirations.
4. **Goodwill Service Credit Assessment**: For SLA breaches on Enterprise/Scale plans, prepare a pre-approved SLA credit tied to technical closure.
