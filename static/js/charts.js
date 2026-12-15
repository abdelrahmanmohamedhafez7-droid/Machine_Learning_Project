/* ==========================================================================
   ML Studio — Shared Chart.js Builders, Theme Sync, Zoom & PNG Export
   Uses local bundled Chart.js 4 + Zoom + BoxPlot + Matrix plugins (offline).
   ========================================================================== */

(function () {
  "use strict";

  const PALETTE = [
    "#8b6cff", // Violet
    "#14d8ce", // Teal
    "#f5b041", // Amber
    "#38bdf8", // Cyan
    "#fb7185", // Rose
    "#34d399", // Emerald
    "#a78bfa", // Light Violet
    "#fb923c", // Orange
  ];

  const instances = new Map();
  const configs = new Map();

  function cssVar(name, fallback) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  }

  function themeTokens() {
    const isLight = document.documentElement.getAttribute("data-theme") === "light";
    return {
      isLight,
      grid: cssVar("--chart-grid", isLight ? "rgba(15,23,56,0.09)" : "rgba(148,163,224,0.12)"),
      tick: cssVar("--chart-tick", isLight ? "#4b5980" : "#94a3c7"),
      text: cssVar("--text-primary", isLight ? "#0f1736" : "#f1f5fe"),
      bg: cssVar("--bg-elevated", isLight ? "#ffffff" : "#0b1226"),
      tooltipBg: cssVar("--chart-tooltip-bg", "rgba(9,14,30,0.94)"),
      tooltipText: cssVar("--chart-tooltip-text", "#f1f5fe"),
      violet: cssVar("--accent-violet", "#8b6cff"),
      teal: cssVar("--accent-teal", "#14d8ce"),
      amber: cssVar("--accent-amber", "#f5b041"),
      rose: cssVar("--accent-rose", "#fb7185"),
    };
  }

  function baseOptions(extra = {}) {
    const t = themeTokens();
    const anim = window.MLStudio.prefersReducedMotion() ? false : { duration: 480, easing: "easeOutQuart" };
    const extraPlugins = extra.plugins || {};
    const mergedPlugins = {
      ...extraPlugins,
      legend: {
        labels: {
          color: t.tick,
          font: { family: "Inter, sans-serif", size: 12, weight: "500" },
          usePointStyle: true,
          boxWidth: 8,
          padding: 14,
        },
        ...(extraPlugins.legend || {}),
      },
      tooltip: {
        backgroundColor: t.tooltipBg,
        titleColor: t.tooltipText,
        bodyColor: t.tooltipText,
        borderColor: "rgba(139,108,255,0.35)",
        borderWidth: 1,
        padding: 11,
        cornerRadius: 10,
        titleFont: { family: "Space Grotesk, sans-serif", weight: "600", size: 13 },
        bodyFont: { family: "JetBrains Mono, monospace", size: 12 },
        ...(extraPlugins.tooltip || {}),
      },
    };
    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: anim,
      interaction: { mode: "nearest", intersect: false },
      plugins: mergedPlugins,
      scales: extra.scales,
    };
  }

  function zoomPluginConfig(mode = "xy") {
    return {
      zoom: {
        wheel: { enabled: true },
        pinch: { enabled: true },
        mode,
      },
      pan: {
        enabled: true,
        mode,
      },
    };
  }

  function destroy(key) {
    const existing = instances.get(key);
    if (existing) {
      existing.destroy();
      instances.delete(key);
    }
    configs.delete(key);
  }

  function mount(key, canvasId, builderFn) {
    if (typeof window.Chart === "undefined") {
      console.error("Chart.js failed to load from /static/vendor/chart.umd.js");
      return null;
    }
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    const prev = instances.get(key);
    if (prev) prev.destroy();
    const cfg = builderFn(themeTokens());
    const chart = new window.Chart(canvas, cfg);
    instances.set(key, chart);
    configs.set(key, { canvasId, builderFn });
    return chart;
  }

  function resetZoom(key) {
    const chart = instances.get(key);
    if (chart && typeof chart.resetZoom === "function") {
      chart.resetZoom();
      window.MLStudio.toast("Chart zoom reset", "info", 1800);
    }
  }

  function exportPNG(key, filenamePrefix = "ml-studio-chart") {
    const chart = instances.get(key);
    if (!chart) {
      window.MLStudio.toast("No chart rendered to export yet.", "warn");
      return;
    }
    const srcCanvas = chart.canvas;
    const exportCanvas = document.createElement("canvas");
    exportCanvas.width = srcCanvas.width;
    exportCanvas.height = srcCanvas.height;
    const ctx = exportCanvas.getContext("2d");
    const t = themeTokens();
    ctx.fillStyle = t.bg;
    ctx.fillRect(0, 0, exportCanvas.width, exportCanvas.height);
    ctx.drawImage(srcCanvas, 0, 0);

    const link = document.createElement("a");
    link.download = `${filenamePrefix}-${key}.png`;
    link.href = exportCanvas.toDataURL("image/png");
    link.click();
    window.MLStudio.toast(`Exported ${link.download}`, "success", 2200);
  }

  function rethemeAll() {
    configs.forEach((entry, key) => {
      const canvas = document.getElementById(entry.canvasId);
      if (!canvas) return;
      const old = instances.get(key);
      if (old) old.destroy();
      const chart = new window.Chart(canvas, entry.builderFn(themeTokens()));
      instances.set(key, chart);
    });
  }

  function corrColor(val, isLight) {
    if (val === null || val === undefined || !Number.isFinite(val)) {
      return isLight ? "rgba(15,23,56,0.06)" : "rgba(148,163,224,0.08)";
    }
    const clamped = Math.max(-1, Math.min(1, val));
    if (clamped >= 0) {
      const a = 0.14 + clamped * 0.72;
      return `rgba(20, 216, 206, ${a.toFixed(3)})`;
    }
    const a = 0.14 + Math.abs(clamped) * 0.72;
    return `rgba(139, 108, 255, ${a.toFixed(3)})`;
  }

  function renderConfusionMatrixHTML(container, matrixObj, title = "") {
    const esc = window.MLStudio.escapeHtml;
    const labels = matrixObj.labels || matrixObj.classes || [];
    const rows = matrixObj.matrix || matrixObj.values || [];
    if (!labels.length || !rows.length) {
      window.MLStudio.renderEmptyState(container, {
        title: "Empty matrix",
        message: "Confusion matrix payload did not contain labels and counts.",
      });
      return;
    }
    const flat = rows.flat().map((v) => Number(v) || 0);
    const maxVal = Math.max(1, ...flat);
    const total = flat.reduce((a, b) => a + b, 0) || 1;
    const isLight = themeTokens().isLight;

    const headCols = labels.map((l) => `<th>${esc(l)}</th>`).join("");
    const bodyRows = rows
      .map((row, ri) => {
        const rowSum = row.reduce((a, b) => a + (Number(b) || 0), 0) || 1;
        const cells = row
          .map((raw, ci) => {
            const v = Number(raw) || 0;
            const alpha = (0.12 + (v / maxVal) * 0.68).toFixed(3);
            const isDiag = ri === ci;
            const bg = isDiag ? `rgba(20, 216, 206, ${alpha})` : `rgba(251, 113, 133, ${Math.min(0.65, Number(alpha)).toFixed(3)})`;
            const pct = ((v / rowSum) * 100).toFixed(1);
            const fg = isLight && Number(alpha) < 0.48 ? "#0f1736" : isLight ? "#06101c" : "#f8fafc";
            return `<td class="cm-cell" style="background:${bg}; color:${fg};" title="True: ${esc(labels[ri])} → Predicted: ${esc(labels[ci])}: ${v} (${pct}% of row, ${((v / total) * 100).toFixed(1)}% total)">${v}<small>${pct}%</small></td>`;
          })
          .join("");
        return `<tr><th class="cm-row-head">${esc(labels[ri])}</th>${cells}</tr>`;
      })
      .join("");

    const heading = title ? `<h4 style="font-size:0.94rem; margin-bottom:8px;">${esc(title)}</h4>` : "";
    container.innerHTML = `
      <div class="glass-panel" style="padding:16px; border-radius:var(--radius-md); background:var(--bg-input);">
        ${heading}
        <div class="cm-wrapper">
          <table class="cm-table" aria-label="Confusion matrix ${esc(title)}">
            <thead><tr><th></th>${headCols}</tr></thead>
            <tbody>${bodyRows}</tbody>
          </table>
        </div>
        <p class="cm-axis-label">Rows: True label · Columns: Predicted label</p>
      </div>`;
  }

  function wireChartButtons() {
    document.addEventListener("click", (e) => {
      const exportBtn = e.target.closest("[data-export-chart]");
      if (exportBtn) {
        exportPNG(exportBtn.getAttribute("data-export-chart"));
        return;
      }
      const resetBtn = e.target.closest("[data-reset-zoom]");
      if (resetBtn) {
        resetZoom(resetBtn.getAttribute("data-reset-zoom"));
      }
    });
  }

  window.addEventListener("mlstudio:themechange", () => {
    rethemeAll();
  });

  wireChartButtons();

  window.MLCharts = {
    PALETTE,
    themeTokens,
    baseOptions,
    zoomPluginConfig,
    mount,
    destroy,
    resetZoom,
    exportPNG,
    rethemeAll,
    corrColor,
    renderConfusionMatrixHTML,
  };
})();
