/* Model Comparison Studio — metrics.json + charts.json interactive analytics */
(function () {
  "use strict";

  const { readJsonScript, apiFetch, renderCallout, renderEmptyState, formatMetric, escapeHtml } =
    window.MLStudio;
  const { PALETTE, baseOptions, zoomPluginConfig, mount, destroy, renderConfusionMatrixHTML } =
    window.MLCharts;

  function init() {
    const catalog = readJsonScript("comparisonCatalogData");
    const initialTask = readJsonScript("comparisonInitialTask", "regression");
    if (!catalog) return;

    let currentTask = catalog[initialTask] ? initialTask : "regression";
    let metricsPayload = null;
    let chartsPayload = null;
    let enabledModels = new Set();

    const metricSelect = document.getElementById("compMetricSelect");
    const refreshBtn = document.getElementById("compRefreshBtn");
    const statusBanner = document.getElementById("compStatusBanner");
    const togglesWrap = document.getElementById("compModelToggles");
    const selectAllBtn = document.getElementById("compSelectAllBtn");
    const clearBtn = document.getElementById("compClearBtn");
    const explorerLink = document.getElementById("compExplorerLink");

    const bestModelEl = document.getElementById("compBestModel");
    const bestScoreEl = document.getElementById("compBestScore");
    const bestScoreLabel = document.getElementById("compBestScoreLabel");
    const testCountEl = document.getElementById("compTestCount");
    const basisEl = document.getElementById("compSelectionBasis");
    const sourceBadge = document.getElementById("compSourceBadge");

    const barWrap = document.getElementById("compBarWrap");
    const barEmpty = document.getElementById("compBarEmpty");
    const tuningWrap = document.getElementById("compTuningWrap");
    const tuningEmpty = document.getElementById("compTuningEmpty");

    const regDiag = document.getElementById("compRegDiag");
    const regDiagSelect = document.getElementById("regDiagModelSelect");
    const avpWrap = document.getElementById("compAvpWrap");
    const avpEmpty = document.getElementById("compAvpEmpty");
    const resWrap = document.getElementById("compResWrap");
    const resEmpty = document.getElementById("compResEmpty");

    const cmDiag = document.getElementById("compCmDiag");
    const cmGrid = document.getElementById("compCmGrid");
    const cmEmpty = document.getElementById("compCmEmpty");

    const learningWrap = document.getElementById("compLearningWrap");
    const learningEmpty = document.getElementById("compLearningEmpty");

    const lbHead = document.getElementById("compLeaderboardHead");
    const lbBody = document.getElementById("compLeaderboardBody");
    const descsGrid = document.getElementById("compModelDescs");

    function taskSpec() {
      return catalog[currentTask];
    }

    function activeMetricSpec() {
      const spec = taskSpec();
      return spec.metric_options.find((m) => m.id === metricSelect.value) || spec.metric_options[0];
    }

    function toggleVis(showChart, chartWrap, emptyEl, emptyOpts) {
      chartWrap.classList.toggle("hidden", !showChart);
      emptyEl.classList.toggle("hidden", showChart);
      if (!showChart && emptyOpts) renderEmptyState(emptyEl, emptyOpts);
    }

    function renderDescriptions() {
      const spec = taskSpec();
      descsGrid.innerHTML = spec.models
        .map(
          (m) => `
          <article class="model-desc-card">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
              <h4>${escapeHtml(m.name)}</h4>
              <span class="badge badge-neutral">${escapeHtml(m.id)}</span>
            </div>
            <span class="mono text-muted" style="font-size:0.72rem;">${escapeHtml(m.family)}</span>
            <p>${escapeHtml(m.description)}</p>
          </article>`
        )
        .join("");
    }

    function populateMetricOptions() {
      const spec = taskSpec();
      metricSelect.innerHTML = spec.metric_options
        .map((m) => `<option value="${escapeHtml(m.id)}" ${m.id === spec.default_metric ? "selected" : ""}>${escapeHtml(m.label)}</option>`)
        .join("");
    }

    function renderToggles() {
      const spec = taskSpec();
      togglesWrap.innerHTML = spec.models
        .map((m, idx) => {
          const active = enabledModels.has(m.id);
          const color = PALETTE[idx % PALETTE.length];
          return `
            <button type="button" class="chip-btn ${active ? "is-active" : ""}" data-toggle-model="${escapeHtml(m.id)}" aria-pressed="${active}">
              <span class="chip-swatch" style="background:${color};"></span>
              ${escapeHtml(m.name)}
            </button>`;
        })
        .join("");
    }

    function findTuningSeries(models) {
      const chartsData = chartsPayload && chartsPayload.ready ? chartsPayload.charts : {};
      const chartTuning = chartsData.tuning_comparison || chartsData.before_after || null;
      const metricId = activeMetricSpec().id;

      // Option 1: explicit charts.json tuning_comparison array or object
      if (chartTuning && Array.isArray(chartTuning.models || chartTuning)) {
        const list = chartTuning.models || chartTuning;
        const rows = list
          .filter((item) => item && enabledModels.has(item.id || item.model_id))
          .map((item) => {
            const bObj = item.before || item.baseline || {};
            const aObj = item.after || item.tuned || {};
            const beforeVal = typeof bObj === "number" ? bObj : bObj[metricId];
            const afterVal = typeof aObj === "number" ? aObj : aObj[metricId];
            return {
              label: item.name || item.id || item.model_id,
              before: beforeVal !== undefined && beforeVal !== null ? Number(beforeVal) : null,
              after: afterVal !== undefined && afterVal !== null ? Number(afterVal) : null,
            };
          })
          .filter((r) => Number.isFinite(r.before) || Number.isFinite(r.after));
        if (rows.length) return rows;
      }

      // Option 2: inline before/after inside metrics.json models
      const inlineRows = (models || [])
        .filter((m) => enabledModels.has(m.id))
        .map((m) => {
          const b = (m.baseline_metrics || m.before_tuning || {})[metricId];
          const a = (m.metrics || m.after_tuning || {})[metricId];
          return {
            label: m.name || m.id,
            before: b !== undefined && b !== null ? Number(b) : null,
            after: a !== undefined && a !== null ? Number(a) : null,
          };
        })
        .filter((r) => Number.isFinite(r.before));
      return inlineRows;
    }

    function renderMetricsAndCharts() {
      const spec = taskSpec();
      const metric = activeMetricSpec();
      const ready = Boolean(metricsPayload && metricsPayload.ready && Array.isArray(metricsPayload.models) && metricsPayload.models.length);

      bestScoreLabel.textContent = `Top ${metric.label}`;
      document.getElementById("compBarTitle").textContent = `${spec.short_title} — ${metric.label}`;
      document.getElementById("compBarSub").textContent = metric.higher_is_better
        ? "Higher values indicate stronger test performance."
        : "Lower values indicate smaller prediction error.";

      if (!ready) {
        bestModelEl.textContent = "—";
        bestScoreEl.textContent = "—";
        testCountEl.textContent = "—";
        basisEl.textContent = "Not ready";
        sourceBadge.textContent = `Awaiting ${spec.metrics_path}`;
        destroy("compBarChart");
        destroy("compTuningChart");
        toggleVis(false, barWrap, barEmpty, {
          title: `No ${spec.short_title} metrics yet`,
          message: `Waiting for track ${spec.track} to generate ${spec.metrics_path}. No placeholder scores are displayed.`,
        });
        toggleVis(false, tuningWrap, tuningEmpty, {
          title: "No tuning comparison supplied",
          message: `Will render automatically once before/after tuning scores are included by track ${spec.track}.`,
        });
        lbHead.innerHTML = `<th>Rank</th><th>Model</th>${spec.metric_options.map((m) => `<th>${escapeHtml(m.label)}</th>`).join("")}`;
        lbBody.innerHTML = `<tr><td colspan="${spec.metric_options.length + 2}" class="text-muted" style="text-align:center; padding:28px;">Artifact <code>${escapeHtml(spec.metrics_path)}</code> is not yet available.</td></tr>`;
        return;
      }

      const allModels = metricsPayload.models;
      const visibleModels = allModels.filter((m) => enabledModels.has(m.id));
      sourceBadge.textContent = `Source: ${metricsPayload.source || spec.metrics_path}`;
      testCountEl.textContent = metricsPayload.test_count ?? "—";
      basisEl.textContent = metricsPayload.selection_basis || "Validation / CV";

      const bestObj = allModels.find((m) => m.id === metricsPayload.best_model_id);
      bestModelEl.textContent = bestObj ? bestObj.name || bestObj.id : metricsPayload.best_model_id || "—";
      const bestVal = bestObj && bestObj.metrics ? bestObj.metrics[metric.id] : null;
      bestScoreEl.textContent = formatMetric(bestVal, metric.format);

      // Bar chart
      if (!visibleModels.length) {
        destroy("compBarChart");
        toggleVis(false, barWrap, barEmpty, {
          title: "No models selected",
          message: "Enable one or more model chips above to plot test performance.",
        });
      } else {
        toggleVis(true, barWrap, barEmpty);
        mount("compBarChart", "compBarCanvas", (t) => ({
          type: "bar",
          data: {
            labels: visibleModels.map((m) => m.name || m.id),
            datasets: [
              {
                label: metric.label,
                data: visibleModels.map((m) => {
                  const v = m.metrics ? m.metrics[metric.id] : null;
                  return v !== null && v !== undefined && Number.isFinite(Number(v)) ? Number(v) : null;
                }),
                backgroundColor: visibleModels.map((m) => {
                  const idx = spec.models.findIndex((s) => s.id === m.id);
                  return PALETTE[(idx >= 0 ? idx : 0) % PALETTE.length];
                }),
                borderRadius: 10,
                maxBarThickness: 56,
              },
            ],
          },
          options: {
            ...baseOptions({
              scales: {
                x: { grid: { display: false }, ticks: { color: t.tick, maxRotation: 25 } },
                y: {
                  beginAtZero: true,
                  grid: { color: t.grid },
                  ticks: {
                    color: t.tick,
                    callback: (v) => (metric.format === "percent" ? `${(v * 100).toFixed(0)}%` : v),
                  },
                },
              },
              plugins: {
                legend: { display: false },
                tooltip: {
                  callbacks: {
                    label: (ctx) => `${metric.label}: ${formatMetric(ctx.raw, metric.format)}`,
                  },
                },
              },
            }),
          },
        }));
      }

      // Before / After tuning chart
      const tuningRows = findTuningSeries(allModels);
      if (!tuningRows.length) {
        destroy("compTuningChart");
        toggleVis(false, tuningWrap, tuningEmpty, {
          title: "Before/after tuning not supplied",
          message: `Current ${spec.track} artifacts do not include baseline vs. tuned ${metric.label} values.`,
        });
      } else {
        toggleVis(true, tuningWrap, tuningEmpty);
        mount("compTuningChart", "compTuningCanvas", (t) => ({
          type: "bar",
          data: {
            labels: tuningRows.map((r) => r.label),
            datasets: [
              { label: "Before Tuning", data: tuningRows.map((r) => r.before), backgroundColor: "rgba(139,108,255,0.55)", borderColor: t.violet, borderWidth: 1, borderRadius: 8 },
              { label: "After Tuning", data: tuningRows.map((r) => r.after), backgroundColor: "rgba(20,216,206,0.78)", borderColor: t.teal, borderWidth: 1, borderRadius: 8 },
            ],
          },
          options: baseOptions({
            scales: {
              x: { grid: { display: false }, ticks: { color: t.tick, maxRotation: 25 } },
              y: { beginAtZero: true, grid: { color: t.grid }, ticks: { color: t.tick } },
            },
          }),
        }));
      }

      // Leaderboard table sorted by selected metric
      const sorted = [...allModels].sort((a, b) => {
        const av = a.metrics && Number.isFinite(Number(a.metrics[metric.id])) ? Number(a.metrics[metric.id]) : null;
        const bv = b.metrics && Number.isFinite(Number(b.metrics[metric.id])) ? Number(b.metrics[metric.id]) : null;
        if (av === null && bv === null) return 0;
        if (av === null) return 1;
        if (bv === null) return -1;
        return metric.higher_is_better ? bv - av : av - bv;
      });
      lbHead.innerHTML = `<th>Rank</th><th>Model</th><th>ID</th>${spec.metric_options.map((m) => `<th>${escapeHtml(m.label)}</th>`).join("")}`;
      lbBody.innerHTML = sorted
        .map((m, idx) => {
          const isBest = m.id === metricsPayload.best_model_id;
          const cells = spec.metric_options
            .map((mo) => `<td class="num">${formatMetric(m.metrics ? m.metrics[mo.id] : null, mo.format)}</td>`)
            .join("");
          return `<tr class="${isBest ? "is-best" : ""}">
            <td class="num">#${idx + 1}</td>
            <td><strong>${escapeHtml(m.name || m.id)}</strong> ${isBest ? '<span class="badge badge-emerald">Best</span>' : ""}</td>
            <td class="mono text-muted">${escapeHtml(m.id)}</td>
            ${cells}
          </tr>`;
        })
        .join("");
    }

    function renderRegressionDiagnostics(charts) {
      let avpMap = charts.actual_vs_predicted || charts.predictions || {};
      let resMap = charts.residuals || {};
      if (avpMap && (Array.isArray(avpMap.actual) || Array.isArray(avpMap))) {
        avpMap = { best_model: avpMap };
      }
      if (resMap && (Array.isArray(resMap.residuals) || Array.isArray(resMap))) {
        resMap = { best_model: resMap };
      }
      const modelKeys = Array.from(new Set([...Object.keys(avpMap), ...Object.keys(resMap)]));

      if (!modelKeys.length) {
        regDiagSelect.innerHTML = '<option value="">None</option>';
        destroy("compAvpChart");
        destroy("compResChart");
        toggleVis(false, avpWrap, avpEmpty, {
          title: "Actual vs. Predicted not ready",
          message: "Waiting for reports/regression/charts.json actual_vs_predicted data from A1.",
        });
        toggleVis(false, resWrap, resEmpty, {
          title: "Residual plot not ready",
          message: "Waiting for reports/regression/charts.json residuals data from A1.",
        });
        return;
      }

      if (!modelKeys.includes(regDiagSelect.value)) {
        regDiagSelect.innerHTML = modelKeys.map((k) => `<option value="${escapeHtml(k)}">${escapeHtml(k)}</option>`).join("");
      }
      const chosen = regDiagSelect.value || modelKeys[0];

      // Normalize actual vs predicted payload
      const rawAvp = avpMap[chosen] || [];
      let pts = [];
      if (Array.isArray(rawAvp)) {
        pts = rawAvp
          .map((d) => ({ x: Number(d.actual ?? d.y_true), y: Number(d.predicted ?? d.y_pred) }))
          .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
      } else if (rawAvp && Array.isArray(rawAvp.actual) && Array.isArray(rawAvp.predicted)) {
        pts = rawAvp.actual
          .map((a, i) => ({ x: Number(a), y: Number(rawAvp.predicted[i]) }))
          .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
      }

      if (pts.length) {
        const vals = pts.flatMap((p) => [p.x, p.y]);
        const lo = Math.floor(Math.min(...vals) - 2);
        const hi = Math.ceil(Math.max(...vals) + 2);
        toggleVis(true, avpWrap, avpEmpty);
        mount("compAvpChart", "compAvpCanvas", (t) => ({
          type: "scatter",
          data: {
            datasets: [
              { label: `${chosen} predictions`, data: pts, backgroundColor: "rgba(20,216,206,0.72)", pointRadius: 4.5, pointHoverRadius: 7 },
              { label: "Ideal (y = x)", type: "line", data: [{ x: lo, y: lo }, { x: hi, y: hi }], borderColor: t.violet, borderDash: [6, 5], borderWidth: 2, pointRadius: 0 },
            ],
          },
          options: baseOptions({
            plugins: { zoom: zoomPluginConfig("xy") },
            scales: {
              x: { title: { display: true, text: "Actual MPG", color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
              y: { title: { display: true, text: "Predicted MPG", color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
            },
          }),
        }));
      } else {
        destroy("compAvpChart");
        toggleVis(false, avpWrap, avpEmpty, { title: "No actual vs predicted points", message: `No points found for '${chosen}'.` });
      }

      // Residuals: use explicit residuals or derive actual - predicted
      const rawRes = resMap[chosen];
      let resPts = [];
      if (Array.isArray(rawRes)) {
        resPts = rawRes
          .map((d) => ({ x: Number(d.predicted ?? d.y_pred), y: Number(d.residual ?? d.error) }))
          .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
      } else if (rawRes && Array.isArray(rawRes.predicted) && Array.isArray(rawRes.residuals)) {
        resPts = rawRes.predicted
          .map((pv, i) => ({ x: Number(pv), y: Number(rawRes.residuals[i]) }))
          .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
      } else if (pts.length) {
        resPts = pts.map((p) => ({ x: p.y, y: Number((p.x - p.y).toFixed(4)) }));
      }

      if (resPts.length) {
        const xs = resPts.map((p) => p.x);
        toggleVis(true, resWrap, resEmpty);
        mount("compResChart", "compResCanvas", (t) => ({
          type: "scatter",
          data: {
            datasets: [
              { label: "Residual (Actual − Pred)", data: resPts, backgroundColor: "rgba(139,108,255,0.72)", pointRadius: 4.5, pointHoverRadius: 7 },
              { label: "Zero error", type: "line", data: [{ x: Math.min(...xs), y: 0 }, { x: Math.max(...xs), y: 0 }], borderColor: t.rose, borderDash: [6, 5], borderWidth: 2, pointRadius: 0 },
            ],
          },
          options: baseOptions({
            plugins: { zoom: zoomPluginConfig("xy") },
            scales: {
              x: { title: { display: true, text: "Predicted MPG", color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
              y: { title: { display: true, text: "Residual (MPG)", color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
            },
          }),
        }));
      } else {
        destroy("compResChart");
        toggleVis(false, resWrap, resEmpty, { title: "No residual points", message: `No residuals found for '${chosen}'.` });
      }
    }

    function renderConfusionMatrices(charts) {
      const matrices = charts.confusion_matrices || (charts.confusion_matrix ? { default: charts.confusion_matrix } : {});
      const entries = Object.entries(matrices).filter(([k, val]) => val && (k === "default" || enabledModels.has(k) || Object.keys(matrices).length === 1));
      if (!entries.length) {
        cmGrid.innerHTML = "";
        cmEmpty.classList.remove("hidden");
        renderEmptyState(cmEmpty, {
          title: "Confusion matrices not ready",
          message: `Waiting for ${taskSpec().charts_path} confusion_matrices artifact from track ${taskSpec().track}.`,
        });
        return;
      }
      cmEmpty.classList.add("hidden");
      cmGrid.innerHTML = entries.map((_, i) => `<div id="cmSlot-${i}"></div>`).join("");
      entries.forEach(([key, obj], i) => {
        const slot = document.getElementById(`cmSlot-${i}`);
        const modelInfo = taskSpec().models.find((m) => m.id === key);
        const title = key === "default" ? "Confusion Matrix" : modelInfo ? modelInfo.name : key;
        if (slot) renderConfusionMatrixHTML(slot, obj, title);
      });
    }

    function renderLearningCurves(charts) {
      const lc = charts.learning_curves || charts.training_history || null;
      if (!lc) {
        destroy("compLearningChart");
        toggleVis(false, learningWrap, learningEmpty, {
          title: "Learning curves not supplied",
          message: `Current ${taskSpec().track} charts.json does not contain learning_curves or training_history data. Displayed only when supplied.`,
        });
        return;
      }

      // Accept either {epochs: [...], train_accuracy: [...], val_accuracy: [...]} OR {series: [{label, data}]}
      let labels = lc.epochs || lc.train_sizes || lc.labels || [];
      let datasets = [];

      if (Array.isArray(lc.series)) {
        datasets = lc.series.map((s, idx) => ({
          label: s.label || `Series ${idx + 1}`,
          data: s.data || s.values || [],
          borderColor: PALETTE[idx % PALETTE.length],
          backgroundColor: PALETTE[idx % PALETTE.length],
          tension: 0.3,
          pointRadius: 3,
        }));
      } else {
        const candidates = [
          ["train_accuracy", "Train Accuracy"],
          ["val_accuracy", "Val Accuracy"],
          ["train_loss", "Train Loss"],
          ["val_loss", "Val Loss"],
          ["train_score", "Train Score"],
          ["val_score", "Validation Score"],
        ];
        candidates.forEach(([key, label], idx) => {
          if (Array.isArray(lc[key])) {
            datasets.push({
              label,
              data: lc[key],
              borderColor: PALETTE[idx % PALETTE.length],
              backgroundColor: PALETTE[idx % PALETTE.length],
              tension: 0.3,
              pointRadius: 3,
            });
          }
        });
      }

      if (!datasets.length) {
        destroy("compLearningChart");
        toggleVis(false, learningWrap, learningEmpty, {
          title: "Learning curves format empty",
          message: "No plottable series were found in learning_curves.",
        });
        return;
      }
      if (!labels.length) {
        labels = datasets[0].data.map((_, i) => i + 1);
      }

      toggleVis(true, learningWrap, learningEmpty);
      mount("compLearningChart", "compLearningCanvas", (t) => ({
        type: "line",
        data: { labels, datasets },
        options: baseOptions({
          plugins: { zoom: zoomPluginConfig("x") },
          scales: {
            x: { title: { display: true, text: lc.x_label || "Epoch / Step", color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
            y: { title: { display: true, text: lc.y_label || "Score / Loss", color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
          },
        }),
      }));
    }

    function renderDiagnostics() {
      const charts = chartsPayload && chartsPayload.ready ? chartsPayload.charts : {};
      if (currentTask === "regression") {
        regDiag.classList.remove("hidden");
        cmDiag.classList.add("hidden");
        renderRegressionDiagnostics(charts);
      } else {
        regDiag.classList.add("hidden");
        cmDiag.classList.remove("hidden");
        renderConfusionMatrices(charts);
      }
      renderLearningCurves(charts);
    }

    async function loadTask(taskId) {
      currentTask = catalog[taskId] ? taskId : "regression";
      const spec = taskSpec();
      enabledModels = new Set(spec.models.map((m) => m.id));
      explorerLink.href = `/explorer?task=${encodeURIComponent(currentTask)}`;

      document.querySelectorAll("[data-task-tab]").forEach((btn) => {
        const active = btn.dataset.taskTab === currentTask;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", String(active));
      });

      populateMetricOptions();
      renderToggles();
      renderDescriptions();
      statusBanner.innerHTML = "";

      const [mRes, cRes] = await Promise.all([
        apiFetch(`/api/metrics/${currentTask}`),
        apiFetch(`/api/charts/${currentTask}`),
      ]);

      metricsPayload = mRes.data;
      chartsPayload = cRes.data;

      if (!metricsPayload || !metricsPayload.ready) {
        renderCallout(statusBanner, {
          tone: "warn",
          title: `Track ${spec.track} metrics are not ready yet`,
          message:
            (metricsPayload && metricsPayload.message) ||
            `Expected ${spec.metrics_path} and ${spec.charts_path}. No synthetic scores or curves are shown.`,
        });
      } else {
        renderCallout(statusBanner, {
          tone: "ok",
          title: `Loaded verified ${spec.dataset_name} test results`,
          message: `Showing real evaluation artifacts from ${spec.metrics_path}${chartsPayload && chartsPayload.ready ? ` and ${spec.charts_path}` : ""}.`,
        });
      }

      renderMetricsAndCharts();
      renderDiagnostics();
    }

    // Listeners
    document.querySelectorAll("[data-task-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.taskTab;
        const url = new URL(window.location.href);
        url.searchParams.set("task", target);
        window.history.replaceState({}, "", url);
        loadTask(target);
      });
    });

    metricSelect.addEventListener("change", renderMetricsAndCharts);
    refreshBtn.addEventListener("click", () => loadTask(currentTask));
    regDiagSelect.addEventListener("change", renderDiagnostics);

    togglesWrap.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-toggle-model]");
      if (!btn) return;
      const id = btn.dataset.toggleModel;
      if (enabledModels.has(id)) enabledModels.delete(id);
      else enabledModels.add(id);
      renderToggles();
      renderMetricsAndCharts();
      if (currentTask !== "regression") renderDiagnostics();
    });

    selectAllBtn.addEventListener("click", () => {
      enabledModels = new Set(taskSpec().models.map((m) => m.id));
      renderToggles();
      renderMetricsAndCharts();
      if (currentTask !== "regression") renderDiagnostics();
    });
    clearBtn.addEventListener("click", () => {
      enabledModels.clear();
      renderToggles();
      renderMetricsAndCharts();
      if (currentTask !== "regression") renderDiagnostics();
    });

    loadTask(currentTask);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
