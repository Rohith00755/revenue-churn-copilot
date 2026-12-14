# Playbook: Low Seat Utilization & Re-Onboarding Sprint

**Target Triggers:**
- `seat_utilization_pct < 0.45` OR `api_calls_mom_pct < -0.20`
- High `onboarding` / `permissions` support ticket volume or `tenure_months <= 4`

## Recommended Actions
1. **Role-Based Enablement Workshop**: Run a 45-minute live workflow clinic tailored to inactive seat holders identified from seat utilization gaps.
2. **SSO & Provisioning Audit**: Check if `permissions` tickets are blocking team rollouts; resolve SCIM/SSO group sync blockers with Solutions Engineering.
3. **In-App Quickstart Templates**: Deploy pre-built templates matching the customer's `industry` vertical so teams reach first value in under 48 hours.
4. **14-Day Checkpoint**: Track `active_users` recovery; escalate to account executive if utilization remains under 40% before renewal T-45.
