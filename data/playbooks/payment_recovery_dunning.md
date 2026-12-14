# Playbook: Payment Recovery & Billing Friction Mitigation

**Target Triggers:**
- `days_past_due > 10` OR `rolling_3m_failed_payments >= 1`
- High-value billing tickets (`billing` category or `payment_status IN ('late', 'failed')`)

## Recommended Actions
1. **Proactive Soft Dunning**: Pause automated service-suspension threats for healthy-usage accounts; reach out to AP/Finance contact with an updated W-9 / PO reconciliation pack.
2. **Card/ACH Update Concierge**: Send a 1-click secure payment method update link alongside a summary of upcoming renewal dates.
3. **Contract Term Alignment**: Offer quarterly or annual ACH invoicing for SMB/Mid-Market accounts hitting corporate card limits.
4. **Finance-CSM Sync**: Verify whether late payment reflects procurement delays vs. intentional non-renewal intent.
