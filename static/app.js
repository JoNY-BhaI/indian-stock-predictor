const presetSelect = document.getElementById("presetSelect");
const symbolInput = document.getElementById("symbolInput");
const periodSelect = document.getElementById("periodSelect");
const horizonInput = document.getElementById("horizonInput");
const horizonValue = document.getElementById("horizonValue");
const maWindowSelect = document.getElementById("maWindowSelect");
const sampleToggle = document.getElementById("sampleToggle");
const predictForm = document.getElementById("predictForm");
const predictBtn = document.getElementById("predictBtn");

const alertBanner = document.getElementById("alertBanner");
const dataSourceBadge = document.getElementById("dataSourceBadge");
const chartFallback = document.getElementById("chartFallback");

let priceChart = null;

function formatINR(value) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 2,
  }).format(value);
}

function formatSignedPct(pct) {
  const sign = pct > 0 ? "+" : "";
  return `${sign}${pct.toFixed(2)}%`;
}

function showBanner(message, isError = false) {
  if (!message) {
    alertBanner.classList.add("hidden");
    alertBanner.classList.remove("alert-error");
    alertBanner.textContent = "";
    return;
  }
  alertBanner.textContent = message;
  alertBanner.classList.remove("hidden");
  alertBanner.classList.toggle("alert-error", isError);
}

function updateSourceBadge(source) {
  dataSourceBadge.className = "badge";
  if (source === "yfinance") {
    dataSourceBadge.classList.add("badge-live");
    dataSourceBadge.textContent = "Live Yahoo Finance (NSE/BSE)";
  } else if (source === "sample_fallback") {
    dataSourceBadge.classList.add("badge-sample");
    dataSourceBadge.textContent = "Offline Fallback Sample";
  } else {
    dataSourceBadge.classList.add("badge-sample");
    dataSourceBadge.textContent = "Deterministic Sample Mode";
  }
}

function renderSummary(data) {
  const { summary } = data;
  document.getElementById("latestDateLabel").textContent = summary.latest_date;
  document.getElementById("latestCloseValue").textContent = formatINR(summary.latest_close);
  document.getElementById("stockIdentityLabel").textContent = `${data.name} (${data.symbol})`;

  document.getElementById("lrTargetValue").textContent = formatINR(summary.predicted_end_lr);
  const lrEl = document.getElementById("lrChangeLabel");
  lrEl.textContent = `${formatSignedPct(summary.lr_change_pct)} in ${data.horizon} trading days`;
  lrEl.className = `kpi-sub ${summary.lr_change_pct >= 0 ? "positive" : "negative"}`;

  document.getElementById("maTargetValue").textContent = formatINR(summary.predicted_end_ma);
  const maEl = document.getElementById("maChangeLabel");
  maEl.textContent = `${formatSignedPct(summary.ma_change_pct)} (${summary.ma_forecast_window}-day SMA)`;
  maEl.className = `kpi-sub ${summary.ma_change_pct >= 0 ? "positive" : "negative"}`;

  const signalEl = document.getElementById("trendSignalValue");
  signalEl.textContent = summary.trend_signal;
  signalEl.className = "kpi-value ";
  if (summary.trend_signal === "Bullish") {
    signalEl.classList.add("positive");
  } else if (summary.trend_signal === "Bearish") {
    signalEl.classList.add("negative");
  } else {
    signalEl.classList.add("neutral-text");
  }

  const slopeSign = summary.lr_slope_per_day >= 0 ? "+" : "";
  document.getElementById("slopeLabel").textContent =
    `LR Slope: ${slopeSign}${formatINR(summary.lr_slope_per_day)} / day`;

  document.getElementById("chartTitle").textContent = `${data.name} (${data.symbol}) — ${data.exchange}`;
}

function renderTables(data) {
  const { metrics, forecast } = data;
  document.getElementById("testSizeLabel").textContent = metrics.test_size;

  const rows = [
    { name: "Linear Regression", m: metrics.linear_regression },
    { name: "Moving Average", m: metrics.moving_average },
  ];

  const metricsBody = document.getElementById("metricsBody");
  metricsBody.innerHTML = rows
    .map(
      ({ name, m }) => `
      <tr>
        <td><strong>${name}</strong></td>
        <td>${formatINR(m.mae)}</td>
        <td>${formatINR(m.rmse)}</td>
        <td>${m.mape.toFixed(2)}%</td>
        <td>${m.r2.toFixed(4)}</td>
      </tr>
    `
    )
    .join("");

  const forecastBody = document.getElementById("forecastBody");
  forecastBody.innerHTML = forecast
    .map((pt) => {
      const diff = pt.linear_regression - pt.moving_average;
      const diffClass = diff >= 0 ? "positive" : "negative";
      return `
        <tr>
          <td>${pt.date}</td>
          <td>${formatINR(pt.linear_regression)}</td>
          <td>${formatINR(pt.moving_average)}</td>
          <td class="${diffClass}">${diff >= 0 ? "+" : ""}${formatINR(diff)}</td>
        </tr>
      `;
    })
    .join("");
}

function renderChart(data) {
  const canvas = document.getElementById("stockChart");
  if (typeof window.Chart === "undefined") {
    canvas.classList.add("hidden");
    chartFallback.classList.remove("hidden");
    chartFallback.textContent =
      "Chart.js could not be loaded (offline CDN). All KPIs, metrics, and forecast tables below remain active.";
    return;
  }

  canvas.classList.remove("hidden");
  chartFallback.classList.add("hidden");

  const histDates = data.historical.map((p) => p.date);
  const fcDates = data.forecast.map((p) => p.date);
  const labels = [...histDates, ...fcDates];

  const closeSeries = [...data.historical.map((p) => p.close), ...fcDates.map(() => null)];
  const smaShortSeries = [...data.historical.map((p) => p.sma_short), ...fcDates.map(() => null)];
  const smaLongSeries = [...data.historical.map((p) => p.sma_long), ...fcDates.map(() => null)];

  const bridgePad = new Array(Math.max(0, histDates.length - 1)).fill(null);
  const lastClose = data.historical[data.historical.length - 1].close;

  const lrSeries = [...bridgePad, lastClose, ...data.forecast.map((p) => p.linear_regression)];
  const maSeries = [...bridgePad, lastClose, ...data.forecast.map((p) => p.moving_average)];

  if (priceChart) {
    priceChart.destroy();
  }

  priceChart = new window.Chart(canvas.getContext("2d"), {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Close Price (₹)",
          data: closeSeries,
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.1)",
          borderWidth: 2.2,
          pointRadius: 0,
          tension: 0.15,
        },
        {
          label: `SMA ${data.summary.sma_short_window}`,
          data: smaShortSeries,
          borderColor: "#f59e0b",
          borderWidth: 1.5,
          borderDash: [5, 4],
          pointRadius: 0,
          tension: 0.15,
        },
        {
          label: `SMA ${data.summary.sma_long_window}`,
          data: smaLongSeries,
          borderColor: "#a78bfa",
          borderWidth: 1.5,
          borderDash: [3, 3],
          pointRadius: 0,
          tension: 0.15,
        },
        {
          label: "Linear Regression Forecast",
          data: lrSeries,
          borderColor: "#22c55e",
          backgroundColor: "#22c55e",
          borderWidth: 2.5,
          pointRadius: 2.5,
          tension: 0.1,
        },
        {
          label: "Moving Average Forecast",
          data: maSeries,
          borderColor: "#fb7185",
          backgroundColor: "#fb7185",
          borderWidth: 2.2,
          borderDash: [6, 4],
          pointRadius: 2,
          tension: 0.15,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: { color: "#cbd5e1", usePointStyle: true },
        },
        tooltip: {
          callbacks: {
            label(ctx) {
              if (ctx.parsed.y === null || ctx.parsed.y === undefined) return null;
              return `${ctx.dataset.label}: ${formatINR(ctx.parsed.y)}`;
            },
          },
        },
      },
      scales: {
        x: {
          ticks: { color: "#94a3b8", maxTicksLimit: 12 },
          grid: { color: "rgba(148, 163, 184, 0.08)" },
        },
        y: {
          ticks: {
            color: "#94a3b8",
            callback(value) {
              return `₹${Number(value).toLocaleString("en-IN")}`;
            },
          },
          grid: { color: "rgba(148, 163, 184, 0.1)" },
        },
      },
    },
  });
}

async function loadStocksCatalog() {
  const res = await fetch("/api/stocks");
  const stocks = await res.json();
  presetSelect.innerHTML = stocks
    .map((s) => `<option value="${s.symbol}">${s.symbol} — ${s.name}</option>`)
    .join("");
  presetSelect.value = "RELIANCE.NS";
}

async function runPrediction() {
  predictBtn.disabled = true;
  predictBtn.textContent = "Forecasting...";
  showBanner("");

  const params = new URLSearchParams({
    symbol: symbolInput.value.trim() || "RELIANCE.NS",
    period: periodSelect.value,
    horizon: horizonInput.value,
    ma_window: maWindowSelect.value,
    use_sample: String(sampleToggle.checked),
  });

  try {
    const res = await fetch(`/api/predict?${params.toString()}`);
    const payload = await res.json();
    if (!res.ok) {
      showBanner(payload.detail || "Failed to generate stock prediction.", true);
      return;
    }

    updateSourceBadge(payload.data_source);
    if (payload.warning) {
      showBanner(payload.warning, false);
    }
    symbolInput.value = payload.symbol;
    renderSummary(payload);
    renderTables(payload);
    renderChart(payload);
  } catch (err) {
    showBanner(`Network error while reaching localhost API: ${err.message}`, true);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Run Prediction";
  }
}

presetSelect.addEventListener("change", () => {
  symbolInput.value = presetSelect.value;
  runPrediction();
});

horizonInput.addEventListener("input", () => {
  horizonValue.textContent = horizonInput.value;
});

predictForm.addEventListener("submit", (event) => {
  event.preventDefault();
  runPrediction();
});

window.addEventListener("DOMContentLoaded", async () => {
  await loadStocksCatalog();
  await runPrediction();
});
