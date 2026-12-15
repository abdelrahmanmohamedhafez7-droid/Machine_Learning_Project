/* Dataset Explorer — CSV search/filter/sort + Scatter, Histogram, Box, Correlation, Dist, Gallery */
(function () {
  "use strict";

  const { readJsonScript, apiFetch, renderCallout, renderEmptyState, setSliderFill, toFiniteNumber, escapeHtml } =
    window.MLStudio;
  const { PALETTE, baseOptions, zoomPluginConfig, mount, destroy, corrColor } = window.MLCharts;

  // -------------------------------------------------------------------------
  // Pure adapters for the Oxford-IIIT Pet explorer (exported for adapter tests)
  // -------------------------------------------------------------------------
  const IMAGE_SPLIT_ORDER = [
    ["train", "Training"],
    ["validation", "Validation"],
    ["test", "Testing"],
  ];

  function imageSplitsAvailable(data) {
    const classBySplit = (data && data.class_distribution_by_split) || {};
    const breedBySplit = (data && data.breed_distribution_by_split) || {};
    const ids = new Set([...Object.keys(classBySplit), ...Object.keys(breedBySplit)]);
    const ordered = IMAGE_SPLIT_ORDER.filter(([id]) => ids.has(id)).map(([id, label]) => ({ id, label }));
    ids.forEach((id) => {
      if (!IMAGE_SPLIT_ORDER.some(([known]) => known === id)) {
        ordered.push({ id, label: id.replace(/_/g, " ") });
      }
    });
    return ordered;
  }

  function combineSplitCounts(bySplit) {
    const totals = new Map();
    Object.values(bySplit || {}).forEach((counts) => {
      Object.entries(counts || {}).forEach(([key, value]) => {
        const num = toFiniteNumber(value);
        if (num === null) return;
        totals.set(key, (totals.get(key) || 0) + num);
      });
    });
    return Object.fromEntries(totals);
  }

  function countsForScope(bySplit, scope) {
    if (!bySplit || !Object.keys(bySplit).length) return null;
    if (scope === "all") return combineSplitCounts(bySplit);
    return bySplit[scope] && Object.keys(bySplit[scope]).length ? bySplit[scope] : null;
  }

  function scopeLabelFor(splits, scope) {
    const match = splits.find((split) => split.id === scope);
    return match ? match.label : scope === "all" ? "All retained splits" : scope;
  }

  function sumCounts(counts) {
    return Object.values(counts || {}).reduce((total, value) => total + (toFiniteNumber(value) || 0), 0);
  }

  if (typeof window !== "undefined") {
    window.MLExplorerAdapters = {
      imageSplitsAvailable,
      combineSplitCounts,
      countsForScope,
      scopeLabelFor,
      sumCounts,
    };
  }

  if (typeof document === "undefined") {
    return;
  }

  function init() {
    const catalog = readJsonScript("explorerCatalogData");
    const initialTask = readJsonScript("explorerInitialTask", "regression");
    if (!catalog) return;

    let currentTask = catalog[initialTask] ? initialTask : "regression";
    let state = {
      search: "",
      filterCol: "",
      filterVal: "",
      sortCol: "",
      sortDir: "asc",
      offset: 0,
      limit: 15,
      bins: 12,
      feature: "",
      groupCol: "",
      xAxis: "",
      yAxis: "",
      colorCol: "",
      distCol: "",
      distType: "bar",
      primaryChartType: "scatter",
      imgLabel: "",
      imgClassSplit: "all",
      imgBreedSplit: "all",
    };
    let lastDataset = null;
    let lastImageDataset = null;
    let searchTimer = null;

    // Elements
    const dsNameEl = document.getElementById("dsName");
    const dsSourceLink = document.getElementById("dsSourceLink");
    const dsLicenseEl = document.getElementById("dsLicense");
    const dsRowCountEl = document.getElementById("dsRowCount");
    const dsRowLabelEl = document.getElementById("dsRowLabel");
    const dsColCountEl = document.getElementById("dsColCount");
    const dsColLabelEl = document.getElementById("dsColLabel");
    const statusBanner = document.getElementById("dsStatusBanner");

    const tabularWrap = document.getElementById("tabularExplorerWrap");
    const imageWrap = document.getElementById("imageExplorerWrap");

    const searchInput = document.getElementById("dsSearchInput");
    const filterColSel = document.getElementById("dsFilterCol");
    const filterValSel = document.getElementById("dsFilterVal");
    const resetFiltersBtn = document.getElementById("dsResetFiltersBtn");

    const chartTypeSel = document.getElementById("dsChartTypeSelect");
    const xAxisSel = document.getElementById("dsXAxis");
    const yAxisSel = document.getElementById("dsYAxis");
    const colorColSel = document.getElementById("dsColorCol");

    const featureSel = document.getElementById("dsFeatureSelect");
    const binSlider = document.getElementById("dsBinSlider");
    const binValue = document.getElementById("dsBinValue");
    const boxGroupSel = document.getElementById("dsBoxGroupSelect");
    const distColSel = document.getElementById("dsDistColSelect");
    const distTypeSel = document.getElementById("dsDistChartType");

    const tableMeta = document.getElementById("dsTableMeta");
    const tableHead = document.getElementById("dsTableHead");
    const tableBody = document.getElementById("dsTableBody");
    const pageInfo = document.getElementById("dsPageInfo");
    const prevBtn = document.getElementById("dsPrevPageBtn");
    const nextBtn = document.getElementById("dsNextPageBtn");

    function updateMetaHeader(taskId, data) {
      const spec = catalog[taskId];
      dsNameEl.textContent = spec.dataset_name;
      dsSourceLink.href = spec.dataset_url;
      dsLicenseEl.textContent = spec.license;
      if (taskId === "images") {
        dsRowLabelEl.textContent = "Sample Items";
        dsColLabelEl.textContent = "Total Dataset Images";
        dsRowCountEl.textContent = data && data.ready ? String((data.items || []).length) : "—";
        const totalImages =
          data && data.total_images != null
            ? data.total_images
            : data && data.dataset_summary
            ? data.dataset_summary.total_retained
            : null;
        dsColCountEl.textContent = totalImages != null ? String(totalImages) : "—";
      } else {
        dsRowLabelEl.textContent = "Filtered / Total Rows";
        dsColLabelEl.textContent = "Columns";
        dsRowCountEl.textContent = data && data.ready ? `${data.filtered_rows}/${data.total_rows}` : "—";
        dsColCountEl.textContent = data && data.ready ? String(data.columns.length) : "—";
      }
    }

    function setSelectOptions(el, items, selected, placeholder = null) {
      const parts = [];
      if (placeholder !== null) parts.push(`<option value="">${escapeHtml(placeholder)}</option>`);
      items.forEach((item) => {
        const val = typeof item === "string" ? item : item.value;
        const lbl = typeof item === "string" ? item : item.label;
        parts.push(`<option value="${escapeHtml(val)}" ${String(val) === String(selected) ? "selected" : ""}>${escapeHtml(lbl)}</option>`);
      });
      el.innerHTML = parts.join("");
    }

    function syncFilterValues(data) {
      const col = state.filterCol;
      const vals = col && data.filter_options && data.filter_options[col] ? data.filter_options[col] : [];
      setSelectOptions(filterValSel, vals, state.filterVal, "All values");
      filterValSel.disabled = !vals.length;
    }

    function renderScatter(data) {
      const rows = data.plot_rows || [];
      const xCol = state.xAxis;
      const yCol = state.yAxis;
      const gCol = state.colorCol;
      if (!rows.length || !xCol || !yCol) {
        destroy("dsScatterChart");
        return;
      }

      const groups = new Map();
      rows.forEach((r) => {
        const xv = r[xCol];
        const yv = r[yCol];
        if (typeof xv !== "number" || typeof yv !== "number") return;
        const gKey = gCol ? String(r[gCol] ?? "Missing") : "All Records";
        if (!groups.has(gKey)) groups.set(gKey, []);
        groups.get(gKey).push({ x: xv, y: yv });
      });

      const isLine = state.primaryChartType === "line";
      const datasets = Array.from(groups.entries()).map(([label, pts], idx) => {
        const sortedPts = isLine ? [...pts].sort((a, b) => a.x - b.x) : pts;
        const color = PALETTE[idx % PALETTE.length];
        return {
          label,
          data: sortedPts,
          backgroundColor: `${color}b3`,
          borderColor: color,
          borderWidth: isLine ? 2 : 0,
          pointRadius: isLine ? 2.5 : 4.5,
          pointHoverRadius: 7,
          showLine: isLine,
          tension: 0.25,
        };
      });

      mount("dsScatterChart", "dsScatterCanvas", (t) => ({
        type: "scatter",
        data: { datasets },
        options: baseOptions({
          plugins: { zoom: zoomPluginConfig("xy") },
          scales: {
            x: { title: { display: true, text: xCol, color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
            y: { title: { display: true, text: yCol, color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
          },
        }),
      }));
    }

    function renderHistogram(data) {
      const hist = data.histogram || { labels: [], counts: [] };
      if (!hist.labels.length) {
        destroy("dsHistChart");
        return;
      }
      mount("dsHistChart", "dsHistCanvas", (t) => ({
        type: "bar",
        data: {
          labels: hist.labels,
          datasets: [
            {
              label: `${data.active_feature} count`,
              data: hist.counts,
              backgroundColor: "rgba(139,108,255,0.72)",
              borderColor: t.violet,
              borderWidth: 1,
              borderRadius: 6,
            },
          ],
        },
        options: baseOptions({
          plugins: { legend: { display: false }, zoom: zoomPluginConfig("x") },
          scales: {
            x: { grid: { display: false }, ticks: { color: t.tick, maxRotation: 38, autoSkip: true } },
            y: { beginAtZero: true, title: { display: true, text: "Frequency", color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
          },
        }),
      }));
    }

    function renderBoxPlot(data) {
      const bp = data.grouped_boxplot;
      if (!bp || !bp.groups || !bp.groups.length) {
        destroy("dsBoxChart");
        return;
      }
      let hasBoxplotPlugin = false;
      try {
        hasBoxplotPlugin = Boolean(window.Chart && window.Chart.registry.getController("boxplot"));
      } catch (_) {
        hasBoxplotPlugin = false;
      }
      if (hasBoxplotPlugin) {
        mount("dsBoxChart", "dsBoxCanvas", (t) => ({
          type: "boxplot",
          data: {
            labels: bp.groups.map((g) => g.label),
            datasets: [
              {
                label: `${bp.feature} by ${bp.group_col}`,
                backgroundColor: "rgba(20,216,206,0.34)",
                borderColor: t.teal,
                borderWidth: 2,
                outlierBackgroundColor: t.rose,
                itemRadius: 2.5,
                data: bp.groups.map((g) => g.values),
              },
            ],
          },
          options: baseOptions({
            plugins: { legend: { display: false } },
            scales: {
              x: { grid: { display: false }, ticks: { color: t.tick } },
              y: { title: { display: true, text: bp.feature, color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
            },
          }),
        }));
      } else {
        // Fallback: Median + IQR bar summary if boxplot plugin unavailable
        mount("dsBoxChart", "dsBoxCanvas", (t) => ({
          type: "bar",
          data: {
            labels: bp.groups.map((g) => g.label),
            datasets: [{ label: `Median ${bp.feature}`, data: bp.groups.map((g) => g.stats?.median ?? null), backgroundColor: t.teal, borderRadius: 8 }],
          },
          options: baseOptions({
            scales: {
              x: { grid: { display: false }, ticks: { color: t.tick } },
              y: { grid: { color: t.grid }, ticks: { color: t.tick } },
            },
          }),
        }));
      }
    }

    function renderDistribution(data) {
      const col = state.distCol;
      const dist = col && data.distributions ? data.distributions[col] : null;
      if (!dist || !Object.keys(dist).length) {
        destroy("dsDistChart");
        return;
      }
      const labels = Object.keys(dist);
      const counts = Object.values(dist);
      const isDoughnut = state.distType === "doughnut";
      mount("dsDistChart", "dsDistCanvas", (t) => ({
        type: isDoughnut ? "doughnut" : "bar",
        data: {
          labels,
          datasets: [
            {
              label: col,
              data: counts,
              backgroundColor: labels.map((_, i) => PALETTE[i % PALETTE.length]),
              borderColor: isDoughnut ? t.bg : "transparent",
              borderWidth: isDoughnut ? 2 : 0,
              borderRadius: isDoughnut ? 0 : 8,
            },
          ],
        },
        options: baseOptions({
          plugins: { legend: { display: isDoughnut, position: "right" } },
          scales: isDoughnut
            ? undefined
            : {
                x: { grid: { display: false }, ticks: { color: t.tick } },
                y: { beginAtZero: true, grid: { color: t.grid }, ticks: { color: t.tick } },
              },
        }),
      }));
    }

    function renderCorrelation(data) {
      const corr = data.correlation;
      if (!corr || !corr.labels || corr.labels.length < 2) {
        destroy("dsCorrChart");
        return;
      }
      const labels = corr.labels;
      const matrixData = corr.cells.map((c) => ({ x: c.x, y: c.y, v: c.v }));
      mount("dsCorrChart", "dsCorrCanvas", (t) => ({
        type: "matrix",
        data: {
          datasets: [
            {
              label: "Pearson r",
              data: matrixData,
              backgroundColor(ctx) {
                const raw = ctx.dataset.data[ctx.dataIndex];
                return corrColor(raw ? raw.v : null, t.isLight);
              },
              borderColor: t.bg,
              borderWidth: 2,
              width: ({ chart }) => (chart.chartArea || { width: 400 }).width / labels.length - 2,
              height: ({ chart }) => (chart.chartArea || { height: 320 }).height / labels.length - 2,
            },
          ],
        },
        options: {
          ...baseOptions({
            plugins: {
              legend: { display: false },
              tooltip: {
                callbacks: {
                  title: (items) => {
                    const d = items[0].raw;
                    return `${d.x} × ${d.y}`;
                  },
                  label: (ctx) => `Pearson r: ${ctx.raw.v !== null ? Number(ctx.raw.v).toFixed(3) : "N/A"}`,
                },
              },
            },
            scales: {
              x: { type: "category", labels, offset: true, grid: { display: false }, ticks: { color: t.tick, maxRotation: 35 } },
              y: { type: "category", labels: [...labels].reverse(), offset: true, grid: { display: false }, ticks: { color: t.tick } },
            },
          }),
        },
      }));
    }

    function renderTable(data) {
      tableMeta.textContent = `${data.filtered_rows} rows`;
      tableHead.innerHTML = data.columns
        .map((c) => {
          const arrow = state.sortCol === c ? (state.sortDir === "asc" ? " ▲" : " ▼") : "";
          return `<th class="is-sortable" data-sort-col="${escapeHtml(c)}">${escapeHtml(c)}${arrow}</th>`;
        })
        .join("");

      if (!data.rows.length) {
        tableBody.innerHTML = `<tr><td colspan="${data.columns.length}" class="text-muted" style="text-align:center; padding:26px;">No rows match the current filter criteria.</td></tr>`;
      } else {
        tableBody.innerHTML = data.rows
          .map(
            (r) =>
              `<tr>${data.columns
                .map((c) => {
                  const v = r[c];
                  const isNum = typeof v === "number";
                  return `<td class="${isNum ? "num" : ""}">${v === null || v === undefined ? '<span class="text-muted">null</span>' : escapeHtml(v)}</td>`;
                })
                .join("")}</tr>`
          )
          .join("");
      }

      const start = data.filtered_rows ? data.offset + 1 : 0;
      const end = Math.min(data.offset + data.rows.length, data.filtered_rows);
      pageInfo.textContent = `Showing ${start}–${end} of ${data.filtered_rows}`;
      prevBtn.disabled = data.offset <= 0;
      nextBtn.disabled = data.offset + data.limit >= data.filtered_rows;
    }

    async function loadTabular(preserveSelectors = false) {
      tabularWrap.classList.remove("hidden");
      imageWrap.classList.add("hidden");

      const qs = new URLSearchParams({
        include_plot_data: "1",
        limit: String(state.limit),
        offset: String(state.offset),
        bins: String(state.bins),
      });
      if (state.search) qs.set("search", state.search);
      if (state.filterCol && state.filterVal) {
        qs.set("filter_col", state.filterCol);
        qs.set("filter_val", state.filterVal);
      }
      if (state.sortCol) {
        qs.set("sort_col", state.sortCol);
        qs.set("sort_dir", state.sortDir);
      }
      if (state.feature) qs.set("feature", state.feature);
      if (state.groupCol) qs.set("group_col", state.groupCol);

      const { ok, data } = await apiFetch(`/api/dataset/${currentTask}?${qs.toString()}`);
      lastDataset = data;
      updateMetaHeader(currentTask, data);

      if (!ok || !data || !data.ready) {
        renderCallout(statusBanner, {
          tone: "warn",
          title: `${catalog[currentTask].dataset_name} CSV not yet integrated`,
          message:
            (data && data.message) ||
            `Expected ${catalog[currentTask].csv_path}. Charts and table will populate automatically once generated by track ${catalog[currentTask].track}.`,
        });
        tabularWrap.classList.add("hidden");
        ["dsScatterChart", "dsHistChart", "dsBoxChart", "dsDistChart", "dsCorrChart"].forEach(destroy);
        return;
      }

      renderCallout(statusBanner, {
        tone: "ok",
        title: `Exploring ${data.dataset_name} (${data.total_rows} records)`,
        message: `Loaded normalized CSV from ${data.source}. Hover charts for exact values, scroll to zoom, or export as PNG.`,
      });

      if (!preserveSelectors) {
        const nums = data.numeric_columns || [];
        const dists = data.distribution_columns || [];
        state.feature = data.active_feature || nums[0] || "";
        state.xAxis = nums.includes(state.xAxis) ? state.xAxis : (nums[0] || "");
        state.yAxis = nums.includes(state.yAxis) ? state.yAxis : (nums[1] || nums[0] || "");
        state.colorCol = dists.includes(state.colorCol) ? state.colorCol : (dists[0] || "");
        state.groupCol = data.grouped_boxplot ? data.grouped_boxplot.group_col : (dists[0] || "");
        state.distCol = dists.includes(state.distCol) ? state.distCol : (dists[0] || "");

        setSelectOptions(filterColSel, Object.keys(data.filter_options || {}), state.filterCol, "None");
        setSelectOptions(xAxisSel, nums, state.xAxis);
        setSelectOptions(yAxisSel, nums, state.yAxis);
        setSelectOptions(colorColSel, dists, state.colorCol, "None");
        setSelectOptions(featureSel, nums, state.feature);
        setSelectOptions(boxGroupSel, dists, state.groupCol);
        setSelectOptions(distColSel, dists, state.distCol);
      }
      syncFilterValues(data);

      renderScatter(data);
      renderHistogram(data);
      renderBoxPlot(data);
      renderDistribution(data);
      renderCorrelation(data);
      renderTable(data);
    }

    function setImageSplitOptions(el, splits, selected, allLabel) {
      const parts = [`<option value="all" ${selected === "all" ? "selected" : ""}>${escapeHtml(allLabel)}</option>`];
      splits.forEach((split) => {
        parts.push(
          `<option value="${escapeHtml(split.id)}" ${String(split.id) === String(selected) ? "selected" : ""}>${escapeHtml(split.label)}</option>`
        );
      });
      el.innerHTML = parts.join("");
    }

    function exampleCard(it) {
      return `
        <article class="gallery-card">
          ${it.url ? `<img src="${escapeHtml(it.url)}" alt="${escapeHtml(it.title)}" loading="lazy" />` : `<div style="aspect-ratio:4/3;display:grid;place-items:center;color:var(--text-muted);font-size:0.76rem;">No preview path</div>`}
          <div class="gallery-card-body">
            <strong>${escapeHtml(it.title)}</strong>
            <span class="text-muted">True: ${escapeHtml(it.label)}${it.predicted_label ? ` → Predicted: ${escapeHtml(it.predicted_label)}` : ""}</span>
            ${it.model_id ? `<span class="badge badge-rose">${escapeHtml(it.model_id)}</span>` : ""}
          </div>
        </article>`;
    }

    function renderImageExamples(data) {
      const grid = document.getElementById("dsImgMistakesGrid");
      const empty = document.getElementById("dsImgMistakesEmpty");
      const correctGrid = document.getElementById("dsImgCorrectGrid");
      const correctEmpty = document.getElementById("dsImgCorrectEmpty");
      const select = document.getElementById("dsImgExampleModel");
      const sub = document.getElementById("dsImgExampleSub");
      const models = data.example_models || [];

      if (models.length) {
        const previous = select.value || data.example_default_model || models[0].id;
        select.innerHTML = models
          .map(
            (m) =>
              `<option value="${escapeHtml(m.id)}" ${m.id === previous ? "selected" : ""}>${escapeHtml(m.id)}</option>`
          )
          .join("");
        select.classList.remove("hidden");
        const chosen = models.find((m) => m.id === select.value) || models[0];
        const incorrect = chosen.incorrect || [];
        const correct = chosen.correct || [];
        grid.innerHTML = incorrect.map(exampleCard).join("");
        empty.classList.toggle("hidden", incorrect.length > 0);
        if (!incorrect.length) {
          renderEmptyState(empty, {
            title: "No incorrect predictions recorded",
            message: `Every recorded test prediction from '${chosen.id}' was correct.`,
            icon: "image",
          });
        }
        correctGrid.innerHTML = correct.map(exampleCard).join("");
        correctEmpty.classList.toggle("hidden", correct.length > 0);
        if (!correct.length) {
          renderEmptyState(correctEmpty, {
            title: "No correct predictions recorded",
            message: `Track A3 did not include correct examples for '${chosen.id}'.`,
            icon: "image",
          });
        }
        sub.textContent = `Genuine held-out test predictions for '${chosen.id}' recorded in reports/images/charts.json.`;
        return;
      }

      select.classList.add("hidden");
      select.innerHTML = "";
      correctGrid.innerHTML = "";
      correctEmpty.classList.add("hidden");
      const mistakes = data.mistakes || [];
      grid.innerHTML = mistakes.map(exampleCard).join("");
      empty.classList.toggle("hidden", mistakes.length > 0);
      if (!mistakes.length) {
        renderEmptyState(empty, {
          title: "No sample mistakes supplied",
          message: "Misclassified evaluation samples will display here if provided by A3.",
          icon: "image",
        });
      }
      sub.textContent = "Genuine held-out test predictions recorded in reports/images/charts.json.";
    }

    function renderImageSplitSummary(data) {
      const box = document.getElementById("dsImgSplitSummary");
      const empty = document.getElementById("dsImgSplitEmpty");
      const summary = data.dataset_summary || null;
      const rows = [];

      if (summary && summary.splits && summary.splits.length) {
        summary.splits.forEach((split) => {
          const retained = split.retained !== null && split.retained !== undefined ? split.retained : "—";
          const official = split.official !== null && split.official !== undefined ? ` (official ${split.official})` : "";
          rows.push(
            `<div class="status-row"><span>${escapeHtml(split.label)}</span><strong class="mono">${escapeHtml(retained)}${escapeHtml(official)}</strong></div>`
          );
        });
        if (summary.total_retained !== null && summary.total_retained !== undefined) {
          rows.push(
            `<div class="status-row"><span><strong>Total retained</strong></span><strong class="mono">${escapeHtml(summary.total_retained)}</strong></div>`
          );
        }
        const splitIds = new Set((summary.splits || []).map((split) => split.id));
        Object.entries(summary.official_annotation_counts || {}).forEach(([key, value]) => {
          if (splitIds.has(key)) return;
          rows.push(
            `<div class="status-row"><span>Official ${escapeHtml(key)} annotations</span><strong class="mono">${escapeHtml(value)}</strong></div>`
          );
        });
        if (summary.exclusion_count !== null && summary.exclusion_count !== undefined) {
          const reasons = Object.entries(summary.exclusions_by_reason || {})
            .map(([reason, count]) => `${count} ${reason}`)
            .join(", ");
          rows.push(
            `<div class="status-row"><span>Excluded images</span><strong class="mono">${escapeHtml(summary.exclusion_count)}${reasons ? ` · ${escapeHtml(reasons)}` : ""}</strong></div>`
          );
        }
      } else if (data.split_counts && typeof data.split_counts === "object") {
        Object.entries(data.split_counts).forEach(([key, value]) => {
          rows.push(`<div class="status-row"><span>${escapeHtml(key)}</span><strong class="mono">${escapeHtml(value)}</strong></div>`);
        });
      }

      box.innerHTML = rows.join("") || '<p class="text-muted" style="font-size:0.86rem;">No split counts supplied by track A3.</p>';
      empty.classList.add("hidden");

      const exclusions = (summary && summary.exclusions) || [];
      if (exclusions.length) {
        const preview = exclusions
          .slice(0, 5)
          .map((item) => `${escapeHtml(item.name || "unknown")} (${escapeHtml(item.partition || "?")}: ${escapeHtml(item.reason || "unspecified")})`)
          .join(" · ");
        box.insertAdjacentHTML(
          "beforeend",
          `<p class="text-muted" style="font-size:0.8rem; margin-top:10px;">Excluded before splitting: ${preview}${exclusions.length > 5 ? " …" : ""}</p>`
        );
      }
    }

    function renderImageDimensions(data) {
      const head = document.getElementById("dsImgDimensionsHead");
      const body = document.getElementById("dsImgDimensionsBody");
      const empty = document.getElementById("dsImgDimensionsEmpty");
      const dims = data.image_dimensions || {};
      const keys = Object.keys(dims);
      if (!keys.length) {
        head.innerHTML = "";
        body.innerHTML = "";
        empty.classList.remove("hidden");
        renderEmptyState(empty, {
          title: "Dimension statistics not supplied",
          message: "reports/images/dataset.json must include per-split width and height statistics.",
          icon: "image",
        });
        return;
      }
      empty.classList.add("hidden");
      head.innerHTML = `<th>Split</th><th>Width min</th><th>Width median</th><th>Width max</th><th>Height min</th><th>Height median</th><th>Height max</th>`;
      body.innerHTML = keys
        .map((key) => {
          const stats = dims[key] || {};
          const cell = (field) => {
            const value = toFiniteNumber(stats[field]);
            return `<td class="num">${value === null ? "—" : value.toFixed(1)}</td>`;
          };
          const label = (IMAGE_SPLIT_ORDER.find(([id]) => id === key) || [key, key])[1];
          return `<tr><td><strong>${escapeHtml(label)}</strong></td>${cell("width_min")}${cell("width_median")}${cell("width_max")}${cell("height_min")}${cell("height_median")}${cell("height_max")}</tr>`;
        })
        .join("");
    }

    async function loadImageDataset() {
      tabularWrap.classList.add("hidden");
      imageWrap.classList.remove("hidden");

      const qs = state.imgLabel ? `?label=${encodeURIComponent(state.imgLabel)}` : "";
      const { data } = await apiFetch(`/api/dataset/images${qs}`);
      lastImageDataset = data;
      updateMetaHeader("images", data);

      const distWrap = document.getElementById("dsImgDistWrap");
      const distEmpty = document.getElementById("dsImgDistEmpty");
      const distSub = document.getElementById("dsImgDistSub");
      const distSplitSel = document.getElementById("dsImgClassSplit");
      const breedWrap = document.getElementById("dsImgBreedWrap");
      const breedEmpty = document.getElementById("dsImgBreedEmpty");
      const breedSub = document.getElementById("dsImgBreedSub");
      const breedSplitSel = document.getElementById("dsImgBreedSplit");
      const galleryGrid = document.getElementById("dsImgGalleryGrid");
      const galleryEmpty = document.getElementById("dsImgGalleryEmpty");

      if (!data || !data.ready) {
        renderCallout(statusBanner, {
          tone: "warn",
          title: "Oxford-IIIT Pet metadata not yet integrated",
          message:
            (data && data.message) ||
            "Waiting for track A3 to generate reports/images/charts.json and reports/images/dataset.json.",
        });
        destroy("dsImgDistChart");
        destroy("dsImgBreedChart");
        distWrap.classList.add("hidden");
        distEmpty.classList.remove("hidden");
        renderEmptyState(distEmpty, {
          title: "Class counts unavailable",
          message: "Will appear once A3 supplies class_distribution in reports/images/dataset.json.",
          icon: "image",
        });
        breedWrap.classList.add("hidden");
        breedEmpty.classList.remove("hidden");
        renderEmptyState(breedEmpty, {
          title: "Breed counts unavailable",
          message: "Will appear once A3 supplies breed_distribution in reports/images/dataset.json.",
          icon: "image",
        });
        document.getElementById("dsImgSplitSummary").innerHTML =
          '<p class="text-muted" style="font-size:0.86rem;">No split summary available yet.</p>';
        renderImageDimensions({});
        galleryGrid.innerHTML = "";
        galleryEmpty.classList.remove("hidden");
        renderEmptyState(galleryEmpty, {
          title: "No dataset gallery images yet",
          message: "To try interactive uploads now, visit Image Lab for external demo samples.",
          icon: "image",
        });
        document.getElementById("dsImgMistakesGrid").innerHTML = "";
        document.getElementById("dsImgCorrectGrid").innerHTML = "";
        document.getElementById("dsImgMistakesEmpty").classList.remove("hidden");
        renderEmptyState(document.getElementById("dsImgMistakesEmpty"), {
          title: "No error-analysis examples yet",
          message: "Prediction examples appear here once A3 completes evaluation.",
          icon: "image",
        });
        document.getElementById("dsImgExampleModel").classList.add("hidden");
        return;
      }

      const summary = data.dataset_summary || null;
      renderCallout(statusBanner, {
        tone: "ok",
        title: "Loaded Oxford-IIIT Pet artifacts",
        message: summary
          ? `Displaying ${summary.total_retained ?? "—"} retained images across ${(summary.splits || []).length} splits, ${summary.exclusion_count ?? 0} exclusions, and verified gallery entries from reports/images/.`
          : "Displaying verified class counts and gallery entries from reports/images/charts.json.",
      });

      const splits = imageSplitsAvailable(data);

      // Class distribution with an explicit, selectable scope
      const classBySplit = data.class_distribution_by_split || {};
      const legacyClass = data.class_counts && typeof data.class_counts === "object" ? { train: data.class_counts } : {};
      const effectiveClassBySplit = Object.keys(classBySplit).length ? classBySplit : legacyClass;
      if (!effectiveClassBySplit[state.imgClassSplit] && state.imgClassSplit !== "all") {
        state.imgClassSplit = "all";
      }
      setImageSplitOptions(distSplitSel, splits, state.imgClassSplit, "All retained");
      const classCounts = countsForScope(effectiveClassBySplit, state.imgClassSplit);
      if (classCounts && Object.keys(classCounts).length) {
        distWrap.classList.remove("hidden");
        distEmpty.classList.add("hidden");
        const labels = Object.keys(classCounts);
        const vals = Object.values(classCounts).map(toFiniteNumber);
        const scopeLabel = scopeLabelFor(splits, state.imgClassSplit);
        distSub.textContent = `Scope: ${scopeLabel} · ${sumCounts(classCounts)} images. Counts read from reports/images/dataset.json.`;
        mount("dsImgDistChart", "dsImgDistCanvas", (t) => ({
          type: "bar",
          data: {
            labels,
            datasets: [{ label: `Images (${scopeLabel})`, data: vals, backgroundColor: [t.violet, t.teal], borderRadius: 10, maxBarThickness: 72 }],
          },
          options: baseOptions({
            plugins: {
              legend: { display: false },
              tooltip: {
                callbacks: {
                  label: (ctx) => `${scopeLabel}: ${ctx.raw} images`,
                },
              },
            },
            scales: {
              x: { grid: { display: false }, ticks: { color: t.tick } },
              y: { beginAtZero: true, grid: { color: t.grid }, ticks: { color: t.tick } },
            },
          }),
        }));
      } else {
        destroy("dsImgDistChart");
        distWrap.classList.add("hidden");
        distEmpty.classList.remove("hidden");
        distSub.textContent = "Class counts are not supplied for this scope.";
        renderEmptyState(distEmpty, { title: "Class counts not provided", message: "No class_distribution key found for this split.", icon: "image" });
      }

      renderImageSplitSummary(data);
      renderImageDimensions(data);

      // Breed distribution per split; breed IDs are shown honestly when names are absent
      const breedBySplit = data.breed_distribution_by_split || {};
      const legacyBreed = data.breed_counts && typeof data.breed_counts === "object" ? { train: data.breed_counts } : {};
      const effectiveBreedBySplit = Object.keys(breedBySplit).length ? breedBySplit : legacyBreed;
      const breedOptions = splits.filter((split) => effectiveBreedBySplit[split.id]);
      if (state.imgBreedSplit !== "all" && !effectiveBreedBySplit[state.imgBreedSplit]) {
        state.imgBreedSplit = breedOptions.length > 1 ? "all" : breedOptions.length ? breedOptions[0].id : "all";
      }
      setImageSplitOptions(breedSplitSel, breedOptions, state.imgBreedSplit, "All retained");
      const breedCounts = countsForScope(effectiveBreedBySplit, state.imgBreedSplit);
      const breedEntries = Object.entries(breedCounts || {})
        .map(([key, value]) => [key, toFiniteNumber(value)])
        .filter(([, value]) => value !== null)
        .sort((a, b) => b[1] - a[1]);
      if (breedEntries.length) {
        const top = breedEntries.slice(0, 20);
        const scopeLabel = scopeLabelFor(splits, state.imgBreedSplit);
        breedWrap.classList.remove("hidden");
        breedEmpty.classList.add("hidden");
        breedSub.textContent =
          `Scope: ${scopeLabel} · ${breedEntries.length} breed IDs, top ${top.length} shown. ` +
          "Breed IDs are the official Oxford-IIIT Pet annotation IDs; verified breed names are not recorded in the A3 reports.";
        mount("dsImgBreedChart", "dsImgBreedCanvas", (t) => ({
          type: "bar",
          data: {
            labels: top.map(([k]) => `Breed #${k}`),
            datasets: [
              {
                label: `Images per breed (${scopeLabel})`,
                data: top.map(([, v]) => v),
                backgroundColor: top.map((_, i) => PALETTE[i % PALETTE.length]),
                borderRadius: 6,
              },
            ],
          },
          options: baseOptions({
            plugins: {
              legend: { display: false },
              zoom: zoomPluginConfig("x"),
              tooltip: {
                callbacks: {
                  title: (items) => (items.length ? `Breed ID ${top[items[0].dataIndex][0]}` : ""),
                  label: (ctx) => `${scopeLabel}: ${ctx.raw} images`,
                },
              },
            },
            scales: {
              x: { grid: { display: false }, ticks: { color: t.tick, maxRotation: 55, autoSkip: false, font: { size: 10 } } },
              y: { beginAtZero: true, grid: { color: t.grid }, ticks: { color: t.tick } },
            },
          }),
        }));
      } else {
        destroy("dsImgBreedChart");
        breedWrap.classList.add("hidden");
        breedEmpty.classList.remove("hidden");
        renderEmptyState(breedEmpty, {
          title: "Breed counts not supplied",
          message: "Will render when A3 provides breed_distribution in reports/images/dataset.json.",
          icon: "image",
        });
      }

      // Gallery
      const items = data.items || [];
      if (!items.length) {
        galleryGrid.innerHTML = "";
        galleryEmpty.classList.remove("hidden");
        renderEmptyState(galleryEmpty, {
          title: state.imgLabel ? `No '${state.imgLabel}' samples match filter` : "No gallery items supplied",
          message: "Gallery entries appear when provided in reports/images/charts.json.",
          icon: "image",
        });
      } else {
        galleryEmpty.classList.add("hidden");
        galleryGrid.innerHTML = items
          .map(
            (it) => `
            <article class="gallery-card">
              ${it.url ? `<img src="${escapeHtml(it.url)}" alt="${escapeHtml(it.title)}" loading="lazy" />` : `<div style="aspect-ratio:4/3;display:grid;place-items:center;color:var(--text-muted);font-size:0.76rem;">No preview path</div>`}
              <div class="gallery-card-body">
                <strong>${escapeHtml(it.title)}</strong>
                <div style="display:flex;gap:6px;flex-wrap:wrap;">
                  <span class="badge ${String(it.label).toLowerCase() === "dog" ? "badge-teal" : "badge-violet"}">${escapeHtml(it.label)}</span>
                  ${it.split ? `<span class="badge badge-neutral">${escapeHtml(it.split)}</span>` : ""}
                </div>
              </div>
            </article>`
          )
          .join("");
      }

      renderImageExamples(data);
    }

    function switchTask(taskId) {
      currentTask = catalog[taskId] ? taskId : "regression";
      state.search = "";
      state.filterCol = "";
      state.filterVal = "";
      state.sortCol = "";
      state.sortDir = "asc";
      state.offset = 0;
      state.feature = "";
      state.groupCol = "";
      state.xAxis = "";
      state.yAxis = "";
      state.colorCol = "";
      state.distCol = "";
      state.imgLabel = "";
      state.imgClassSplit = "all";
      state.imgBreedSplit = "all";
      searchInput.value = "";
      document.querySelectorAll("[data-ds-tab]").forEach((btn) => {
        btn.classList.toggle("is-active", btn.dataset.dsTab === currentTask);
      });
      const url = new URL(window.location.href);
      url.searchParams.set("task", currentTask);
      window.history.replaceState({}, "", url);

      if (currentTask === "images") loadImageDataset();
      else loadTabular(false);
    }

    // Event wiring
    document.querySelectorAll("[data-ds-tab]").forEach((btn) => {
      btn.addEventListener("click", () => switchTask(btn.dataset.dsTab));
    });

    searchInput.addEventListener("input", () => {
      window.clearTimeout(searchTimer);
      searchTimer = window.setTimeout(() => {
        state.search = searchInput.value.trim();
        state.offset = 0;
        loadTabular(true);
      }, 220);
    });

    filterColSel.addEventListener("change", () => {
      state.filterCol = filterColSel.value;
      state.filterVal = "";
      state.offset = 0;
      if (lastDataset) syncFilterValues(lastDataset);
      loadTabular(true);
    });
    filterValSel.addEventListener("change", () => {
      state.filterVal = filterValSel.value;
      state.offset = 0;
      loadTabular(true);
    });
    resetFiltersBtn.addEventListener("click", () => {
      state.search = "";
      state.filterCol = "";
      state.filterVal = "";
      state.sortCol = "";
      state.offset = 0;
      searchInput.value = "";
      filterColSel.value = "";
      filterValSel.value = "";
      loadTabular(false);
    });

    xAxisSel.addEventListener("change", () => { state.xAxis = xAxisSel.value; if (lastDataset) renderScatter(lastDataset); });
    yAxisSel.addEventListener("change", () => { state.yAxis = yAxisSel.value; if (lastDataset) renderScatter(lastDataset); });
    colorColSel.addEventListener("change", () => { state.colorCol = colorColSel.value; if (lastDataset) renderScatter(lastDataset); });
    chartTypeSel.addEventListener("change", () => { state.primaryChartType = chartTypeSel.value; if (lastDataset) renderScatter(lastDataset); });

    featureSel.addEventListener("change", () => { state.feature = featureSel.value; loadTabular(true); });
    boxGroupSel.addEventListener("change", () => { state.groupCol = boxGroupSel.value; loadTabular(true); });
    distColSel.addEventListener("change", () => { state.distCol = distColSel.value; if (lastDataset) renderDistribution(lastDataset); });
    distTypeSel.addEventListener("change", () => { state.distType = distTypeSel.value; if (lastDataset) renderDistribution(lastDataset); });

    setSliderFill(binSlider);
    binSlider.addEventListener("input", () => {
      state.bins = Number(binSlider.value);
      binValue.textContent = String(state.bins);
      setSliderFill(binSlider);
    });
    binSlider.addEventListener("change", () => loadTabular(true));

    tableHead.addEventListener("click", (e) => {
      const th = e.target.closest("[data-sort-col]");
      if (!th) return;
      const col = th.dataset.sortCol;
      if (state.sortCol === col) state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
      else {
        state.sortCol = col;
        state.sortDir = "asc";
      }
      state.offset = 0;
      loadTabular(true);
    });

    prevBtn.addEventListener("click", () => {
      state.offset = Math.max(0, state.offset - state.limit);
      loadTabular(true);
    });
    nextBtn.addEventListener("click", () => {
      state.offset += state.limit;
      loadTabular(true);
    });

    document.getElementById("imgGalleryFilters").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-img-filter]");
      if (!btn) return;
      state.imgLabel = btn.dataset.imgFilter;
      document.querySelectorAll("#imgGalleryFilters [data-img-filter]").forEach((b) => {
        b.classList.toggle("is-active", b === btn);
      });
      loadImageDataset();
    });

    document.getElementById("dsImgClassSplit").addEventListener("change", (e) => {
      state.imgClassSplit = e.target.value;
      loadImageDataset();
    });
    document.getElementById("dsImgBreedSplit").addEventListener("change", (e) => {
      state.imgBreedSplit = e.target.value;
      loadImageDataset();
    });
    document.getElementById("dsImgExampleModel").addEventListener("change", () => {
      if (lastImageDataset) renderImageExamples(lastImageDataset);
    });

    switchTask(currentTask);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
