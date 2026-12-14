const fmtCurrency = (v) =>
  new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 }).format(v || 0);
const fmtPct = (v, decimals = 1) => `${(Number(v || 0) * 100).toFixed(decimals)}%`;

let currentAccountDetail = null;
let simDebounceTimer = null;

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return res.json();
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
}

function activateTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
}

async function loadHealth() {
  const h = await fetchJson("/api/health");
  const wEl = document.getElementById("pillWarehouse");
  const mEl = document.getElementById("pillModel");
  const lEl = document.getElementById("pillLLM");

  wEl.textContent = `SQL: ${h.warehouse_backend.toUpperCase()} (${h.scored_accounts} accts)`;
  wEl.classList.add("ok");
  mEl.textContent = `TensorFlow: ${h.model_ready ? "Wide & Deep Ready" : "Not Trained"}`;
  if (h.model_ready) mEl.classList.add("ok");
  lEl.textContent = `Copilot: ${h.llm_mode === "gemini-live" ? h.gemini_model : "Local Fallback"}`;
  lEl.classList.add("ok");
}

function renderTrendSvg(rows) {
  if (!rows.length) return "<p class='muted'>No trend data.</p>";
  const w = 520, h = 190, pad = 28;
  const maxChurn = Math.max(35, ...rows.map((r) => r.observed_churn_pct));
  const xStep = (w - pad * 2) / Math.max(1, rows.length - 1);

  const churnPts = rows
    .map((r, i) => `${pad + i * xStep},${h - pad - (r.observed_churn_pct / maxChurn) * (h - pad * 2)}`)
    .join(" ");
  const utilPts = rows
    .map((r, i) => `${pad + i * xStep},${h - pad - (r.avg_utilization_pct / 100) * (h - pad * 2)}`)
    .join(" ");

  const labels = rows
    .filter((_, i) => i % 2 === 0 || i === rows.length - 1)
    .map((r) => {
      const idx = rows.indexOf(r);
      return `<text x="${pad + idx * xStep}" y="${h - 6}" fill="#94a3b8" font-size="10" text-anchor="middle">${r.month.slice(2)}</text>`;
    })
    .join("");

  return `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#26334d" />
      <polyline fill="none" stroke="#10b981" stroke-width="2.5" points="${utilPts}" />
      <polyline fill="none" stroke="#ef4444" stroke-width="2.5" points="${churnPts}" />
      ${labels}
    </svg>
    <div style="display:flex;gap:18px;font-size:12px;color:#94a3b8;margin-top:4px;">
      <span><strong style="color:#10b981;">&mdash;</strong> Avg Seat Utilization (%)</span>
      <span><strong style="color:#ef4444;">&mdash;</strong> Observed 60d Churn Rate (%)</span>
    </div>
  `;
}

function renderSegmentBars(segments) {
  const maxRisk = Math.max(1, ...segments.map((s) => s.arr_at_risk_usd));
  return segments
    .map(
      (s) => `
      <div class="bar-row">
        <div><strong>${s.segment}</strong><div class="muted">${s.accounts} accts &middot; ${s.avg_churn_pct}% risk</div></div>
        <div class="bar-track"><div class="bar-fill danger" style="width:${(s.arr_at_risk_usd / maxRisk) * 100}%"></div></div>
        <div style="text-align:right;font-weight:600;">${fmtCurrency(s.arr_at_risk_usd)}</div>
      </div>`
    )
    .join("");
}

async function loadOverview() {
  const data = await fetchJson("/api/overview");
  const k = data.kpis;
  const kpis = [
    { label: "Total Portfolio ARR", value: fmtCurrency(k.total_arr_usd), sub: `${k.total_accounts} active SaaS accounts` },
    { label: "Expected ARR at Risk", value: fmtCurrency(k.total_arr_at_risk_usd), sub: `${k.high_risk_count} High / ${k.critical_count} Critical accounts` },
    { label: "Mean 60d Churn Risk", value: fmtPct(k.avg_churn_prob), sub: "Scored by TensorFlow Wide & Deep" },
    { label: "Projected 90d ARR", value: fmtCurrency(k.projected_arr_90d_usd), sub: `Avg predicted NRR delta: ${k.avg_nrr_delta_pct > 0 ? "+" : ""}${k.avg_nrr_delta_pct}%` },
  ];
  document.getElementById("overviewKpis").innerHTML = kpis
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value">${c.value}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>`
    )
    .join("");

  document.getElementById("trendChart").innerHTML = renderTrendSvg(data.monthly_trend);
  document.getElementById("segmentChart").innerHTML = renderSegmentBars(data.segments);

  const tbody = document.querySelector("#topRiskTable tbody");
  tbody.innerHTML = data.top_at_risk
    .map(
      (r) => `
      <tr class="clickable" data-acc="${r.account_id}">
        <td><strong>${r.company_name}</strong><div class="muted">${r.account_id}</div></td>
        <td>${r.segment}</td>
        <td>${r.plan_tier}</td>
        <td>${fmtCurrency(r.current_arr_usd)}</td>
        <td><span class="risk-badge risk-${r.risk_tier}">${fmtPct(r.churn_prob)} (${r.risk_tier})</span></td>
        <td><strong>${fmtCurrency(r.arr_at_risk_usd)}</strong></td>
        <td style="color:${r.predicted_nrr_delta_pct >= 0 ? "#6ee7b7" : "#fca5a5"}">${r.predicted_nrr_delta_pct > 0 ? "+" : ""}${r.predicted_nrr_delta_pct}%</td>
        <td>${r.renewal_days_remaining}d</td>
        <td class="muted">${r.primary_risk_driver || "-"}</td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", async () => {
      activateTab("inspector");
      document.getElementById("accountSelect").value = tr.dataset.acc;
      await loadAccountDetail(tr.dataset.acc);
    });
  });
}

async function loadAccountsList(autoSelect = true) {
  const seg = document.getElementById("segmentFilter").value;
  const tier = document.getElementById("tierFilter").value;
  const q = document.getElementById("accountSearch").value;
  const params = new URLSearchParams({ segment: seg, risk_tier: tier, limit: "60" });
  if (q) params.set("search", q);

  const res = await fetchJson(`/api/accounts?${params.toString()}`);
  const sel = document.getElementById("accountSelect");
  sel.innerHTML = res.accounts
    .map((a) => `<option value="${a.account_id}">${a.company_name} (${a.account_id}) — ${fmtPct(a.churn_prob)} risk | ${fmtCurrency(a.current_arr_usd)}</option>`)
    .join("");

  if (autoSelect && res.accounts.length) {
    await loadAccountDetail(res.accounts[0].account_id);
  }
}

function renderAccountSparkline(history) {
  if (!history.length) return "<p class='muted'>No history</p>";
  const w = 480, h = 135, pad = 22;
  const xStep = (w - pad * 2) / Math.max(1, history.length - 1);
  const pts = history
    .map((r, i) => {
      const util = r.seat_utilization_pct == null ? 0.5 : Math.min(1.2, r.seat_utilization_pct);
      return `${pad + i * xStep},${h - pad - (util / 1.2) * (h - pad * 2)}`;
    })
    .join(" ");
  return `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#26334d" />
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${pts}" />
    </svg>
  `;
}

function syncSlidersFromAccount(acct) {
  const utilPct = Math.round((acct.seat_utilization_pct || 0.55) * 100);
  const apiPct = Math.round((acct.api_calls_mom_pct || 0) * 100);
  const fail = Math.min(4, Number(acct.rolling_3m_failed_payments || 0));
  const tix = Math.min(8, Number(acct.rolling_3m_high_tickets || 0));
  const adopt = Math.round(acct.feature_adoption_score || 60);
  const sponsor = Number(acct.executive_sponsor_engaged || 0);

  document.getElementById("simUtil").value = utilPct;
  document.getElementById("simApi").value = Math.max(-80, Math.min(80, apiPct));
  document.getElementById("simFail").value = fail;
  document.getElementById("simTickets").value = tix;
  document.getElementById("simAdopt").value = adopt;
  document.getElementById("simSponsor").value = sponsor;
  updateSliderLabels();
}

function updateSliderLabels() {
  document.getElementById("valUtil").textContent = `${document.getElementById("simUtil").value}%`;
  const apiVal = Number(document.getElementById("simApi").value);
  document.getElementById("valApi").textContent = `${apiVal > 0 ? "+" : ""}${apiVal}%`;
  document.getElementById("valFail").textContent = document.getElementById("simFail").value;
  document.getElementById("valTickets").textContent = document.getElementById("simTickets").value;
  document.getElementById("valAdopt").textContent = document.getElementById("simAdopt").value;
  document.getElementById("valSponsor").textContent = document.getElementById("simSponsor").value === "1" ? "Yes" : "No";
}

async function runSimulation() {
  if (!currentAccountDetail) return;
  const payload = {
    account_id: currentAccountDetail.account.account_id,
    seat_utilization_pct: Number(document.getElementById("simUtil").value) / 100.0,
    api_calls_mom_pct: Number(document.getElementById("simApi").value) / 100.0,
    rolling_3m_failed_payments: Number(document.getElementById("simFail").value),
    rolling_3m_high_tickets: Number(document.getElementById("simTickets").value),
    feature_adoption_score: Number(document.getElementById("simAdopt").value),
    executive_sponsor_engaged: Number(document.getElementById("simSponsor").value),
  };
  const res = await fetchJson("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const base = res.baseline;
  const sim = res.simulated;
  const saved = res.arr_saved_usd;
  document.getElementById("simBanner").innerHTML = `
    <div><span class="muted">Baseline Risk</span><br><strong>${fmtPct(base.churn_prob)} (${base.risk_tier})</strong></div>
    <div><span class="muted">Simulated Risk</span><br><strong style="color:${sim.churn_prob <= base.churn_prob ? "#6ee7b7" : "#fca5a5"}">${fmtPct(sim.churn_prob)} (${sim.risk_tier})</strong></div>
    <div><span class="muted">ARR Impact</span><br><strong style="color:${saved >= 0 ? "#6ee7b7" : "#fca5a5"}">${saved >= 0 ? "Saves " : "Adds "}${fmtCurrency(Math.abs(saved))}</strong></div>
  `;
}

async function loadAccountDetail(accountId) {
  const detail = await fetchJson(`/api/accounts/${encodeURIComponent(accountId)}`);
  currentAccountDetail = detail;
  const a = detail.account;
  const p = detail.prediction;

  document.getElementById("inspCompanyTitle").textContent = `${a.company_name} (${a.account_id})`;
  const badge = document.getElementById("inspRiskBadge");
  badge.textContent = `${fmtPct(p.churn_prob)} Risk · ${p.risk_tier}`;
  badge.className = `risk-badge risk-${p.risk_tier}`;

  document.getElementById("inspMetaStrip").innerHTML = `
    <div class="meta-item"><span>ARR</span><strong>${fmtCurrency(a.current_arr_usd)}</strong></div>
    <div class="meta-item"><span>Segment / Plan</span><strong>${a.segment} / ${a.plan_tier}</strong></div>
    <div class="meta-item"><span>Renewal In</span><strong>${a.renewal_days_remaining} days</strong></div>
    <div class="meta-item"><span>CSM Owner</span><strong>${a.csm_owner}</strong></div>
    <div class="meta-item"><span>Predicted 90d NRR</span><strong>${p.predicted_nrr_delta_pct > 0 ? "+" : ""}${p.predicted_nrr_delta_pct}%</strong></div>
  `;

  document.getElementById("inspDrivers").innerHTML = p.top_drivers
    .map(
      (d) => `
      <div class="driver-row">
        <span>${d.label}${d.value !== null ? `: <strong>${d.value}</strong>` : ""}</span>
        <span style="color:${d.direction === "increases_risk" ? "#fca5a5" : "#6ee7b7"};font-weight:600;">
          ${d.direction === "increases_risk" ? "+ Risk" : "- Risk"} (${Math.abs(d.impact_score).toFixed(2)})
        </span>
      </div>`
    )
    .join("");

  document.getElementById("inspHistoryChart").innerHTML = renderAccountSparkline(detail.history);
  syncSlidersFromAccount(a);
  await runSimulation();
}

async function generateCopilotBrief() {
  if (!currentAccountDetail) return;
  const btn = document.getElementById("runBriefBtn");
  const body = document.getElementById("copilotBody");
  btn.disabled = true;
  btn.textContent = "Synthesizing Brief...";
  try {
    const res = await fetchJson("/api/copilot/brief", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ account_id: currentAccountDetail.account.account_id }),
    });
    const b = res.brief;
    document.getElementById("briefProviderBadge").textContent = `${res.provider} (${res.model})`;
    body.innerHTML = `
      <p style="font-size:14px;">${b.executive_summary}</p>
      <div class="copilot-grid">
        <div>
          <h3 class="section-sub">Root Causes &amp; Matched Playbooks</h3>
          <ul>${b.root_causes.map((c) => `<li>${c}</li>`).join("")}</ul>
          <p class="muted">Playbooks retrieved: ${res.matched_playbooks.map((m) => `<strong>${m.title}</strong>`).join(", ")}</p>
          <h3 class="section-sub">Action Plan</h3>
          <table>
            <thead><tr><th>Action</th><th>Owner</th><th>Timeline</th></tr></thead>
            <tbody>
              ${b.action_plan.map((a) => `<tr><td style="white-space:normal;">${a.action}</td><td>${a.owner}</td><td>${a.timeline}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
        <div>
          <h3 class="section-sub">Draft Customer Email — ${b.customer_email_subject}</h3>
          <div class="email-box">${b.customer_email_body}</div>
        </div>
      </div>
    `;
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Gemini Retention Action Brief";
  }
}

async function runSqlQuestion(question) {
  const card = document.getElementById("sqlResultCard");
  card.style.display = "block";
  document.getElementById("sqlAnswer").textContent = "Executing read-only SQL query...";
  try {
    const res = await fetchJson("/api/sql/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    document.getElementById("sqlMetaBadge").textContent = `${res.row_count} rows · ${res.provider}`;
    document.getElementById("sqlAnswer").textContent = res.answer;
    document.getElementById("sqlCodeBlock").textContent = res.sql;
    if (!res.rows.length) {
      document.getElementById("sqlTableWrap").innerHTML = "<p class='muted'>Query returned 0 rows.</p>";
      return;
    }
    const headers = res.columns.map((c) => `<th>${c}</th>`).join("");
    const body = res.rows
      .map((r) => `<tr>${res.columns.map((c) => `<td>${r[c] ?? "<span class='muted'>NULL</span>"}</td>`).join("")}</tr>`)
      .join("");
    document.getElementById("sqlTableWrap").innerHTML = `<table><thead><tr>${headers}</tr></thead><tbody>${body}</tbody></table>`;
  } catch (err) {
    document.getElementById("sqlAnswer").textContent = `Error: ${err.message}`;
  }
}

async function loadModelMetrics() {
  const rep = await fetchJson("/api/model/metrics");
  const s = rep.split_summary;
  const tfModel = rep.model_comparisons.find((m) => m.model_name.includes("TensorFlow")) || rep.model_comparisons[rep.model_comparisons.length - 1];

  document.getElementById("modelSplitKpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Train Split</div><div class="kpi-value">${s.train_rows.toLocaleString()}</div><div class="kpi-sub">${s.train_accounts} accts (${s.train_date_range[0]}..${s.train_date_range[1]})</div></div>
    <div class="kpi-card"><div class="kpi-label">Out-of-Time Test</div><div class="kpi-value">${s.test_rows}</div><div class="kpi-sub">${s.test_accounts} unseen accts (${s.test_date_range[0]})</div></div>
    <div class="kpi-card"><div class="kpi-label">TensorFlow PR-AUC</div><div class="kpi-value">${tfModel.pr_auc}</div><div class="kpi-sub">95% CI: [${tfModel.bootstrap_95_ci.pr_auc.ci_low}, ${tfModel.bootstrap_95_ci.pr_auc.ci_high}]</div></div>
    <div class="kpi-card"><div class="kpi-label">SavedModel Size</div><div class="kpi-value">${rep.artifact_sizes_kb.saved_model_kb} KB</div><div class="kpi-sub">Batch inference: ${tfModel.batch_inference_ms} ms</div></div>
  `;

  document.querySelector("#modelBenchTable tbody").innerHTML = rep.model_comparisons
    .map((m) => {
      const prCi = m.bootstrap_95_ci.pr_auc;
      const rocCi = m.bootstrap_95_ci.roc_auc;
      const isTf = m.model_name.includes("TensorFlow");
      return `
        <tr class="${isTf ? "highlight-row" : ""}">
          <td><strong>${m.model_name}</strong></td>
          <td>${m.pr_auc} <span class="muted">[${prCi.ci_low}–${prCi.ci_high}]</span></td>
          <td>${m.roc_auc} <span class="muted">[${rocCi.ci_low}–${rocCi.ci_high}]</span></td>
          <td>${m.f1}</td>
          <td>${m.brier_score}</td>
          <td>${m.nrr_mae_pct ?? "-"}</td>
          <td>${m.batch_inference_ms} ms</td>
        </tr>`;
    })
    .join("");

  const maxDrop = Math.max(0.001, ...rep.global_feature_importance.map((f) => f.pr_auc_drop));
  document.getElementById("importanceChart").innerHTML = rep.global_feature_importance
    .slice(0, 9)
    .map(
      (f) => `
      <div class="bar-row">
        <div title="${f.feature}">${f.label}</div>
        <div class="bar-track"><div class="bar-fill" style="width:${(f.pr_auc_drop / maxDrop) * 100}%"></div></div>
        <div style="text-align:right;">-${(f.pr_auc_drop * 100).toFixed(2)} pts</div>
      </div>`
    )
    .join("");

  const cm = tfModel.confusion_matrix;
  document.getElementById("sliceAndCmBox").innerHTML = `
    <div class="cm-grid">
      <div class="cm-cell"><span>True Negative</span><strong>${cm.tn}</strong></div>
      <div class="cm-cell"><span>False Positive</span><strong>${cm.fp}</strong></div>
      <div class="cm-cell"><span>False Negative</span><strong>${cm.fn}</strong></div>
      <div class="cm-cell"><span>True Positive</span><strong>${cm.tp}</strong></div>
    </div>
    <table>
      <thead><tr><th>Segment Slice</th><th>N</th><th>Churn Rate</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1</th></tr></thead>
      <tbody>
        ${tfModel.segment_slices
          .map(
            (sl) => `
            <tr>
              <td><strong>${sl.slice_value}</strong></td>
              <td>${sl.count}</td>
              <td>${fmtPct(sl.positive_rate)}</td>
              <td>${sl.roc_auc ?? "-"}</td>
              <td>${sl.pr_auc ?? "-"}</td>
              <td>${sl.f1}</td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function wireInspectorControls() {
  ["segmentFilter", "tierFilter"].forEach((id) =>
    document.getElementById(id).addEventListener("change", () => loadAccountsList(true))
  );
  document.getElementById("accountSearch").addEventListener("input", () => loadAccountsList(true));
  document.getElementById("accountSelect").addEventListener("change", (e) => loadAccountDetail(e.target.value));

  ["simUtil", "simApi", "simFail", "simTickets", "simAdopt", "simSponsor"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      updateSliderLabels();
      clearTimeout(simDebounceTimer);
      simDebounceTimer = setTimeout(runSimulation, 140);
    });
  });

  document.getElementById("resetSimBtn").addEventListener("click", () => {
    if (currentAccountDetail) {
      syncSlidersFromAccount(currentAccountDetail.account);
      runSimulation();
    }
  });
  document.getElementById("runBriefBtn").addEventListener("click", generateCopilotBrief);

  document.getElementById("sqlForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = document.getElementById("sqlQuestion").value.trim();
    if (q) runSqlQuestion(q);
  });
  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("sqlQuestion").value = chip.dataset.q;
      runSqlQuestion(chip.dataset.q);
    });
  });
}

async function init() {
  setupTabs();
  wireInspectorControls();
  await Promise.all([loadHealth(), loadOverview(), loadAccountsList(true), loadModelMetrics()]);
}

init().catch((err) => console.error("Dashboard initialization failed:", err));
