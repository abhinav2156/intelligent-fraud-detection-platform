const state = {
  transactions: [],
  dashboard: null,
};

const TAB_META = {
  dashboard: [
    "Dashboard Overview",
    "Transaction statistics, fraud trends, suspicious counts, and risk stratification.",
  ],
  transactions: [
    "Transactions & Single Prediction",
    "Enter transaction details for instant Logistic Regression / Random Forest risk scoring.",
  ],
  upload: [
    "Upload Data (CSV Dataset)",
    "Upload transaction CSV datasets for bulk preprocessing, ML scoring, and flagged previews.",
  ],
  analytics: [
    "Model Analytics & Reports",
    "Compare Logistic Regression, Random Forest, and hybrid detectors on Precision, Recall, F1, ROC-AUC, and PR Curve.",
  ],
  alerts: [
    "Flagged Alerts",
    "Live monitoring feed of Medium and High risk transactions awaiting verification.",
  ],
  admin: [
    "Admin Review Module",
    "Review flagged alerts and record Approve, Mark as Fraud, or Escalate decisions.",
  ],
};

function fmtINR(val) {
  return "₹" + Number(val || 0).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function renderXaiList(container, items) {
  if (!items || !items.length) {
    container.innerHTML = `<p class="muted small">No feature attribution data available.</p>`;
    return;
  }
  const maxAbs = Math.max(...items.map((i) => Math.abs(i.impact)), 1);
  container.innerHTML = items
    .map((item) => {
      const pct = Math.min(100, Math.round((Math.abs(item.impact) / maxAbs) * 100));
      const positive = item.impact >= 0;
      const color = positive ? "#ef4444" : "#10b981";
      const sign = positive ? "+" : "";
      return `
        <div class="xai-item">
          <div class="xai-meta">
            <span>${item.label} <small class="muted">(${item.value})</small></span>
            <strong style="color:${color}">${sign}${item.impact} pts</strong>
          </div>
          <div class="xai-track">
            <div class="xai-fill" style="width:${pct}%; background:${color}"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function drawTrendChart(hourly) {
  const canvas = document.getElementById("trend-chart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const pad = { top: 20, right: 16, bottom: 28, left: 36 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const data = hourly && hourly.length ? hourly : Array.from({ length: 24 }, (_, i) => ({ hour: i, total: 0, flagged: 0 }));
  const maxVal = Math.max(5, ...data.map((d) => d.total));

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.fillStyle = "#94a3b8";
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    ctx.fillText(String(Math.round(maxVal * (1 - i / 4))), 6, y + 4);
  }

  const barStep = plotW / data.length;
  const barW = Math.max(6, barStep * 0.62);

  data.forEach((d, idx) => {
    const x = pad.left + idx * barStep + (barStep - barW) / 2;
    const totalH = (d.total / maxVal) * plotH;
    const flagH = (d.flagged / maxVal) * plotH;

    ctx.fillStyle = "rgba(59, 130, 246, 0.55)";
    ctx.fillRect(x, pad.top + plotH - totalH, barW, totalH);

    if (d.flagged > 0) {
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(x, pad.top + plotH - flagH, barW, flagH);
    }

    if (idx % 3 === 0) {
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`${String(d.hour).padStart(2, "0")}h`, x - 2, h - 8);
    }
  });
}

function drawRiskChart(dist) {
  const canvas = document.getElementById("risk-chart");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const items = [
    { label: "Low", count: dist.Low || 0, color: "#10b981" },
    { label: "Medium", count: dist.Medium || 0, color: "#f59e0b" },
    { label: "High", count: dist.High || 0, color: "#ef4444" },
  ];
  const total = Math.max(1, items.reduce((acc, i) => acc + i.count, 0));

  const cx = 105;
  const cy = h / 2;
  const radius = 78;
  let angle = -Math.PI / 2;

  items.forEach((item) => {
    const slice = (item.count / total) * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, radius, angle, angle + slice);
    ctx.closePath();
    ctx.fillStyle = item.color;
    ctx.fill();
    angle += slice;
  });

  ctx.beginPath();
  ctx.arc(cx, cy, 44, 0, Math.PI * 2);
  ctx.fillStyle = "#111827";
  ctx.fill();

  ctx.fillStyle = "#f1f5f9";
  ctx.font = "bold 16px Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(String(items.reduce((a, b) => a + b.count, 0)), cx, cy + 5);
  ctx.font = "10px Segoe UI, sans-serif";
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("TOTAL", cx, cy + 19);

  ctx.textAlign = "left";
  items.forEach((item, idx) => {
    const lx = 205;
    const ly = 72 + idx * 42;
    ctx.fillStyle = item.color;
    ctx.fillRect(lx, ly, 12, 12);
    ctx.fillStyle = "#f1f5f9";
    ctx.font = "bold 12px Segoe UI, sans-serif";
    ctx.fillText(`${item.label} Risk`, lx + 20, ly + 10);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Segoe UI, sans-serif";
    const pct = Math.round((item.count / total) * 100);
    ctx.fillText(`${item.count} (${pct}%)`, lx + 20, ly + 25);
  });
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    document.getElementById("system-status").textContent =
      `API Online • ${data.database_backend.toUpperCase()} • ${data.best_model}`;
  } catch {
    document.getElementById("system-status").textContent = "API Disconnected";
  }
}

async function loadDashboard() {
  const res = await fetch("/api/dashboard");
  const data = await res.json();
  state.dashboard = data;

  const k = data.kpis;
  const fraudRate = k.total_transactions > 0 ? ((k.suspicious_count / k.total_transactions) * 100).toFixed(2) : "0.00";
  document.getElementById("kpi-total").textContent = k.total_transactions;
  document.getElementById("kpi-volume").textContent = `Volume: ${fmtINR(k.total_volume)}`;
  document.getElementById("kpi-suspicious").textContent = k.suspicious_count;
  document.getElementById("kpi-flagged-vol").textContent = `Flagged Vol: ${fmtINR(k.flagged_volume)}`;
  document.getElementById("kpi-high-count").textContent = k.high_risk_count;
  document.getElementById("kpi-pending").textContent = `Pending Review: ${k.pending_reviews}`;
  document.getElementById("kpi-fraud-rate").textContent = `${fraudRate}%`;
  document.getElementById("kpi-avg-risk").textContent = `Avg Score: ${k.avg_risk_score} / 100`;

  drawTrendChart(data.hourly_trend);
  drawRiskChart(data.risk_distribution);

  if (data.benchmarks) {
    document.getElementById("best-model-badge").textContent = `Best: ${data.benchmarks.best_model}`;
    document.getElementById("benchmarks-body").innerHTML = data.benchmarks.models
      .map(
        (m) => `
        <tr>
          <td><strong>${m.model}</strong></td>
          <td class="muted">${m.paradigm}</td>
          <td>${(m.precision * 100).toFixed(1)}%</td>
          <td>${(m.recall * 100).toFixed(1)}%</td>
          <td>${(m.f1_score * 100).toFixed(1)}%</td>
          <td>${m.roc_auc.toFixed(3)}</td>
          <td><strong>${m.pr_auc.toFixed(3)}</strong></td>
        </tr>`
      )
      .join("");
  }

  document.getElementById("category-body").innerHTML = (data.category_breakdown || [])
    .slice(0, 8)
    .map(
      (c) => `
      <tr>
        <td>${c.category.replace("_", " ")}</td>
        <td>${c.total}</td>
        <td><span class="badge ${c.flagged > 0 ? "badge-High" : "badge-Low"}">${c.flagged}</span></td>
        <td>${fmtINR(c.volume)}</td>
      </tr>`
    )
    .join("");
}

async function loadRecentTransactions() {
  const res = await fetch("/api/transactions?limit=25");
  const data = await res.json();
  const rows = data.transactions || [];
  document.getElementById("recent-txns-body").innerHTML = rows.length
    ? rows
        .map(
          (t) => `
        <tr>
          <td><code>${t.transaction_ref}</code></td>
          <td>${t.user_id}</td>
          <td><strong>${fmtINR(t.amount)}</strong></td>
          <td>${t.transaction_type}</td>
          <td>${t.merchant_category}</td>
          <td><strong>${t.risk_score}</strong></td>
          <td><span class="badge badge-${t.risk_level}">${t.risk_level}</span></td>
          <td>${t.review_status}</td>
        </tr>`
        )
        .join("")
    : `<tr><td colspan="8" class="muted">No transactions recorded yet.</td></tr>`;
}

async function loadFlaggedAlerts() {
  const res = await fetch("/api/transactions?flagged_only=true&limit=100");
  const data = await res.json();
  const rows = data.transactions || [];
  document.getElementById("alerts-table-body").innerHTML = rows.length
    ? rows
        .map((t) => {
          const topDriver = (t.explanations && t.explanations[0]) ? `${t.explanations[0].label} (${t.explanations[0].impact >= 0 ? "+" : ""}${t.explanations[0].impact})` : "—";
          return `
            <tr>
              <td><code>${t.transaction_ref}</code></td>
              <td><strong>${fmtINR(t.amount)}</strong></td>
              <td>${t.transaction_type}</td>
              <td><strong>${t.risk_score}</strong></td>
              <td><span class="badge badge-${t.risk_level}">${t.risk_level}</span></td>
              <td>${t.review_status}</td>
              <td class="muted">${topDriver}</td>
            </tr>`;
        })
        .join("")
    : `<tr><td colspan="7" class="muted">No flagged alerts at this time.</td></tr>`;
}

async function quickReview(txnRef, newStatus) {
  const res = await fetch(`/api/admin/review/${encodeURIComponent(txnRef)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      review_status: newStatus,
      reviewer: "Admin Analyst",
      note: `Quick action: ${newStatus}`,
    }),
  });
  if (res.ok) {
    loadAdminTransactions();
    loadDashboard();
  }
}

async function loadAdminTransactions() {
  const search = document.getElementById("admin-search").value.trim();
  const risk = document.getElementById("admin-risk-filter").value;
  const status = document.getElementById("admin-status-filter").value;
  const flaggedOnly = document.getElementById("admin-flagged-only").checked;

  const params = new URLSearchParams({
    risk_level: risk,
    review_status: status,
    flagged_only: String(flaggedOnly),
    search,
    limit: "100",
  });
  const res = await fetch(`/api/transactions?${params.toString()}`);
  const data = await res.json();
  state.transactions = data.transactions || [];

  const tbody = document.getElementById("admin-table-body");
  if (!state.transactions.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted">No transactions match current filters.</td></tr>`;
    return;
  }

  tbody.innerHTML = state.transactions
    .map(
      (t) => `
      <tr>
        <td><code>${t.transaction_ref}</code></td>
        <td><strong>${fmtINR(t.amount)}</strong></td>
        <td>${t.transaction_type}</td>
        <td><strong>${Math.round(t.risk_score)}</strong></td>
        <td><span class="badge badge-${t.risk_level}">${t.risk_level}</span></td>
        <td>${t.review_status}</td>
        <td class="action-cell">
          <button class="btn btn-xs btn-outline quick-act-btn" data-ref="${t.transaction_ref}" data-status="Approved">Approve</button>
          <button class="btn btn-xs btn-danger-outline quick-act-btn" data-ref="${t.transaction_ref}" data-status="Confirmed Fraud">Mark as Fraud</button>
          <button class="btn btn-xs btn-outline quick-act-btn" data-ref="${t.transaction_ref}" data-status="Escalated">Escalate</button>
          <button class="btn btn-xs btn-primary review-open-btn" data-ref="${t.transaction_ref}">Inspect</button>
        </td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll(".quick-act-btn").forEach((btn) => {
    btn.addEventListener("click", () => quickReview(btn.dataset.ref, btn.dataset.status));
  });
  tbody.querySelectorAll(".review-open-btn").forEach((btn) => {
    btn.addEventListener("click", () => openReviewModal(btn.dataset.ref));
  });
}

function openReviewModal(txnRef) {
  const txn = state.transactions.find((t) => t.transaction_ref === txnRef);
  if (!txn) return;
  document.getElementById("modal-txn-title").textContent = `Inspect ${txn.transaction_ref}`;
  document.getElementById("modal-txn-ref").value = txn.transaction_ref;
  document.getElementById("modal-status").value = txn.review_status === "Pending" ? "Approved" : txn.review_status;
  document.getElementById("modal-note").value = txn.reviewer_note || "";
  document.getElementById("modal-txn-details").innerHTML = `
    <div><span class="muted">User:</span><br/><strong>${txn.user_id}</strong></div>
    <div><span class="muted">Amount:</span><br/><strong>${fmtINR(txn.amount)}</strong></div>
    <div><span class="muted">Risk Score:</span><br/><strong>${txn.risk_score} (${txn.risk_level})</strong></div>
    <div><span class="muted">Type:</span><br/><strong>${txn.transaction_type}</strong></div>
    <div><span class="muted">24h Frequency:</span><br/><strong>${txn.txn_frequency_24h}</strong></div>
    <div><span class="muted">Mismatches:</span><br/><strong>Loc:${txn.location_mismatch ? "Yes" : "No"} / Dev:${txn.device_mismatch ? "Yes" : "No"}</strong></div>
  `;
  renderXaiList(document.getElementById("modal-xai-bars"), txn.explanations);
  document.getElementById("review-modal").classList.remove("hidden");
}

function showSingleResult(txn) {
  document.getElementById("single-result-empty").classList.add("hidden");
  document.getElementById("single-result-body").classList.remove("hidden");

  document.getElementById("result-ref").textContent = txn.transaction_ref;
  document.getElementById("result-score").textContent = Math.round(txn.risk_score);
  document.getElementById("result-sup-prob").textContent = `${(txn.supervised_prob * 100).toFixed(1)}%`;
  document.getElementById("result-anom-score").textContent = `${(txn.anomaly_score * 100).toFixed(1)}%`;
  document.getElementById("result-model-meta").textContent = `Scored by ${txn.model_used}`;

  const badge = document.getElementById("result-badge");
  badge.textContent = `${txn.risk_level.toUpperCase()} RISK`;
  badge.className = `badge badge-${txn.risk_level}`;

  const colorMap = { Low: "#10b981", Medium: "#f59e0b", High: "#ef4444" };
  document.getElementById("score-circle").style.borderColor = colorMap[txn.risk_level] || "#10b981";

  renderXaiList(document.getElementById("xai-bars"), txn.explanations);
}

function setupEvents() {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.dataset.tab;
      document.getElementById(`tab-${tab}`).classList.add("active");
      document.getElementById("page-title").textContent = TAB_META[tab][0];
      document.getElementById("page-subtitle").textContent = TAB_META[tab][1];
      if (tab === "dashboard" || tab === "analytics") loadDashboard();
      if (tab === "transactions") loadRecentTransactions();
      if (tab === "alerts") loadFlaggedAlerts();
      if (tab === "admin") loadAdminTransactions();
    });
  });

  document.getElementById("preset-safe").addEventListener("click", () => {
    const f = document.getElementById("predict-form");
    f.user_id.value = "USR-1042";
    f.amount.value = "1850.00";
    f.avg_user_amount.value = "2200.00";
    f.transaction_type.value = "PAYMENT";
    f.merchant_category.value = "groceries";
    f.hour_of_day.value = "15";
    f.txn_frequency_24h.value = "2";
    f.location_mismatch.checked = false;
    f.device_mismatch.checked = false;
  });

  document.getElementById("preset-fraud").addEventListener("click", () => {
    const f = document.getElementById("predict-form");
    f.user_id.value = "USR-9081";
    f.amount.value = "245000.00";
    f.avg_user_amount.value = "3500.00";
    f.transaction_type.value = "TRANSFER";
    f.merchant_category.value = "crypto_exchange";
    f.hour_of_day.value = "2";
    f.txn_frequency_24h.value = "11";
    f.location_mismatch.checked = true;
    f.device_mismatch.checked = true;
  });

  document.getElementById("predict-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target;
    const payload = {
      user_id: f.user_id.value,
      amount: parseFloat(f.amount.value),
      avg_user_amount: parseFloat(f.avg_user_amount.value),
      transaction_type: f.transaction_type.value,
      merchant_category: f.merchant_category.value,
      hour_of_day: parseInt(f.hour_of_day.value, 10),
      txn_frequency_24h: parseInt(f.txn_frequency_24h.value, 10),
      location_mismatch: f.location_mismatch.checked ? 1 : 0,
      device_mismatch: f.device_mismatch.checked ? 1 : 0,
    };
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (res.ok) {
      showSingleResult(data.transaction);
      loadRecentTransactions();
      loadDashboard();
    } else {
      alert(data.error || "Failed to score transaction.");
    }
  });

  document.getElementById("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("csv-file-input");
    if (!fileInput.files.length) return;
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      alert(data.error || "Upload failed.");
      return;
    }

    document.getElementById("upload-summary").classList.remove("hidden");
    document.getElementById("up-total").textContent = data.summary.processed;
    document.getElementById("up-low").textContent = data.summary.low_risk;
    document.getElementById("up-med").textContent = data.summary.medium_risk;
    document.getElementById("up-high").textContent = data.summary.high_risk;

    const body = document.getElementById("upload-preview-body");
    const flagged = data.flagged_preview || [];
    body.innerHTML = flagged.length
      ? flagged
          .map(
            (r) => `
          <tr>
            <td><code>${r.transaction_ref}</code></td>
            <td>${r.user_id}</td>
            <td>${fmtINR(r.amount)}</td>
            <td>${r.transaction_type}</td>
            <td><strong>${r.risk_score}</strong></td>
            <td><span class="badge badge-${r.risk_level}">${r.risk_level}</span></td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="6" class="muted">No Medium or High risk transactions found in uploaded CSV.</td></tr>`;
    loadDashboard();
  });

  ["admin-search", "admin-risk-filter", "admin-status-filter", "admin-flagged-only"].forEach((id) => {
    document.getElementById(id).addEventListener("input", loadAdminTransactions);
    document.getElementById(id).addEventListener("change", loadAdminTransactions);
  });

  document.getElementById("modal-close").addEventListener("click", () => {
    document.getElementById("review-modal").classList.add("hidden");
  });

  document.getElementById("review-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const ref = document.getElementById("modal-txn-ref").value;
    const payload = {
      review_status: document.getElementById("modal-status").value,
      reviewer: document.getElementById("modal-reviewer").value,
      note: document.getElementById("modal-note").value,
    };
    const res = await fetch(`/api/admin/review/${encodeURIComponent(ref)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      document.getElementById("review-modal").classList.add("hidden");
      loadAdminTransactions();
      loadDashboard();
    } else {
      const data = await res.json();
      alert(data.error || "Update failed.");
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  setupEvents();
  loadHealth();
  loadDashboard();
});
