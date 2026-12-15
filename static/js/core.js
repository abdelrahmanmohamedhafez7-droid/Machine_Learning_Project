/* ==========================================================================
   ML Studio — Core Utilities, Theme Engine, Status Popover & Micro-Interactions
   ========================================================================== */

(function () {
  "use strict";

  const THEME_KEY = "mlstudio-theme";
  const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

  function prefersReducedMotion() {
    return Boolean(reducedMotionQuery && reducedMotionQuery.matches);
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function readJsonScript(id, fallback = null) {
    const el = document.getElementById(id);
    if (!el) return fallback;
    try {
      return JSON.parse(el.textContent || "null");
    } catch (err) {
      console.error("Failed parsing JSON script:", id, err);
      return fallback;
    }
  }

  function getTheme() {
    return document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
  }

  function setTheme(theme) {
    const normalized = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", normalized);
    try {
      localStorage.setItem(THEME_KEY, normalized);
    } catch (_) {
      /* ignore storage errors */
    }
    const toggleBtn = document.getElementById("themeToggleBtn");
    if (toggleBtn) {
      toggleBtn.setAttribute(
        "aria-label",
        normalized === "dark" ? "Switch to light mode" : "Switch to dark mode"
      );
    }
    window.dispatchEvent(new CustomEvent("mlstudio:themechange", { detail: { theme: normalized } }));
  }

  function toast(message, kind = "info", duration = 3800) {
    const container = document.getElementById("toastContainer");
    if (!container) return;
    const node = document.createElement("div");
    node.className = `toast toast--${kind}`;
    node.setAttribute("role", kind === "error" ? "alert" : "status");
    node.textContent = String(message);
    container.appendChild(node);
    window.setTimeout(() => {
      node.style.opacity = "0";
      node.style.transform = "translateY(8px)";
      window.setTimeout(() => node.remove(), 240);
    }, duration);
  }

  function setSliderFill(slider) {
    if (!slider) return;
    const min = parseFloat(slider.min || "0");
    const max = parseFloat(slider.max || "100");
    const val = parseFloat(slider.value || "0");
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    slider.style.setProperty("--pct", `${Math.max(0, Math.min(100, pct))}%`);
  }

  function animateCounter(el, target, decimals = 0, suffix = "", duration = 700) {
    if (!el || !Number.isFinite(Number(target))) return;
    const end = Number(target);
    if (prefersReducedMotion()) {
      el.textContent = `${end.toFixed(decimals)}${suffix}`;
      return;
    }
    const startTime = performance.now();
    const startVal = 0;
    function step(now) {
      const progress = Math.min(1, (now - startTime) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      const current = startVal + (end - startVal) * eased;
      el.textContent = `${current.toFixed(decimals)}${suffix}`;
      if (progress < 1) {
        requestAnimationFrame(step);
      } else {
        el.textContent = `${end.toFixed(decimals)}${suffix}`;
      }
    }
    requestAnimationFrame(step);
  }

  function renderCallout(container, { tone = "warn", title, message }) {
    if (!container) return;
    container.innerHTML = `
      <div class="callout callout--${escapeHtml(tone)}" role="${tone === "error" ? "alert" : "status"}">
        <div class="callout-icon" aria-hidden="true">
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            ${
              tone === "ok"
                ? '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>'
                : '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>'
            }
          </svg>
        </div>
        <div>
          <strong>${escapeHtml(title)}</strong>
          <span>${escapeHtml(message)}</span>
        </div>
      </div>`;
  }

  function renderEmptyState(container, { title, message, icon = "chart" }) {
    if (!container) return;
    const svgPath =
      icon === "image"
        ? '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>'
        : '<path d="M3 3v18h18"/><path d="m7 14 4-4 4 4 5-6"/>';
    container.innerHTML = `
      <div class="empty-state">
        <div class="empty-state-icon" aria-hidden="true">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${svgPath}</svg>
        </div>
        <h3>${escapeHtml(title)}</h3>
        <p>${escapeHtml(message)}</p>
      </div>`;
  }

  async function apiFetch(url, options = {}) {
    const response = await fetch(url, options);
    let data = null;
    try {
      data = await response.json();
    } catch (_) {
      data = null;
    }
    return { ok: response.ok, status: response.status, data };
  }

  function toFiniteNumber(value) {
    if (value === null || value === undefined || value === "" || typeof value === "boolean") {
      return null;
    }
    const num = Number(value);
    return Number.isFinite(num) ? num : null;
  }

  function formatMetric(value, format = "fixed3") {
    const num = toFiniteNumber(value);
    if (num === null) return "—";
    if (format === "percent") return `${(num * 100).toFixed(2)}%`;
    if (format === "fixed4") return num.toFixed(4);
    if (format === "fixed2") return num.toFixed(2);
    return num.toFixed(3);
  }

  function readinessBadgeClass(state) {
    if (state === "verified_ready") return "badge-emerald";
    if (state === "artifacts_present") return "badge-teal";
    if (state === "partially_ready") return "badge-amber";
    return "badge-neutral";
  }

  function readinessShortLabel(state) {
    if (state === "verified_ready") return "Verified";
    if (state === "artifacts_present") return "Artifacts";
    if (state === "partially_ready") return "Partial";
    return "Not ready";
  }

  function syncCardSheen() {
    if (prefersReducedMotion()) return;
    document.querySelectorAll(".glass-panel--interactive").forEach((card) => {
      card.addEventListener("pointermove", (e) => {
        const rect = card.getBoundingClientRect();
        card.style.setProperty("--mx", `${((e.clientX - rect.left) / rect.width) * 100}%`);
        card.style.setProperty("--my", `${((e.clientY - rect.top) / rect.height) * 100}%`);
      });
    });
  }

  function initRevealObserver() {
    const nodes = document.querySelectorAll(".reveal");
    if (!nodes.length) return;
    if (prefersReducedMotion() || !("IntersectionObserver" in window)) {
      nodes.forEach((n) => n.classList.add("is-visible"));
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            io.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );
    nodes.forEach((n) => io.observe(n));
  }

  async function refreshGlobalStatus() {
    const dot = document.getElementById("globalStatusDot");
    const label = document.getElementById("globalStatusLabel");
    const body = document.getElementById("statusPopoverBody");
    try {
      const { ok, data } = await apiFetch("/api/status");
      if (!ok || !data || !data.tasks) throw new Error("status unavailable");
      const tasks = Object.values(data.tasks);
      const verifiedCount = tasks.filter((t) => t.readiness_state === "verified_ready").length;
      const artifactReadyCount = tasks.filter(
        (t) => t.readiness_state === "artifacts_present" || t.readiness_state === "verified_ready"
      ).length;
      const partialCount = tasks.filter((t) => t.readiness_state === "partially_ready").length;
      const metricsCount = tasks.filter((t) => t.metrics_ready).length;

      if (dot) {
        dot.classList.remove("is-ready", "is-partial");
        if (verifiedCount === 3) dot.classList.add("is-ready");
        else if (artifactReadyCount > 0 || partialCount > 0 || metricsCount > 0) dot.classList.add("is-partial");
      }
      if (label) {
        if (verifiedCount === 3) label.textContent = "All Verified Ready";
        else if (artifactReadyCount > 0) label.textContent = `${artifactReadyCount}/3 Artifacts Ready`;
        else if (partialCount > 0) label.textContent = `${partialCount}/3 Partially Ready`;
        else label.textContent = "0/3 Ready";
      }
      if (body) {
        body.innerHTML = tasks
          .map((t) => {
            const state = t.readiness_state || "not_ready";
            const predBadge = `<span class="badge ${readinessBadgeClass(state)}" title="${escapeHtml(t.readiness_label || state)}">${escapeHtml(readinessShortLabel(state))}</span>`;
            const repBadge = t.metrics_ready
              ? '<span class="badge badge-teal">Metrics</span>'
              : '<span class="badge badge-neutral">Pending</span>';
            const artNote = `${t.artifact_ready_count ?? 0}/${t.model_count} artifacts`;
            const verNote = t.verified_count ? ` · ${t.verified_count} verified` : "";
            const csvNote =
              t.csv_rows !== null && t.csv_rows !== undefined
                ? ` · CSV ${t.csv_rows} rows`
                : t.charts_ready
                ? " · charts.json ready"
                : "";
            return `
              <div class="status-row">
                <div class="status-row-meta">
                  <strong>${escapeHtml(t.track)} · ${escapeHtml(t.dataset_name)}</strong>
                  <span class="status-row-sub">${escapeHtml(artNote)}${escapeHtml(verNote)}${escapeHtml(csvNote)}</span>
                </div>
                <div style="display:flex; gap:4px;">${predBadge}${repBadge}</div>
              </div>`;
          })
          .join("");
      }
      window.dispatchEvent(new CustomEvent("mlstudio:status", { detail: data.tasks }));
    } catch (_) {
      if (label) label.textContent = "Status Offline";
      if (body) {
        body.innerHTML = '<p class="status-row-sub">Could not reach /api/status.</p>';
      }
    }
  }

  function initChrome() {
    const themeBtn = document.getElementById("themeToggleBtn");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        setTheme(getTheme() === "dark" ? "light" : "dark");
      });
    }

    const mobileBtn = document.getElementById("mobileMenuBtn");
    const mobileDrawer = document.getElementById("mobileDrawer");
    if (mobileBtn && mobileDrawer) {
      mobileBtn.addEventListener("click", () => {
        const open = mobileDrawer.classList.toggle("is-open");
        mobileBtn.setAttribute("aria-expanded", String(open));
      });
    }

    const statusBtn = document.getElementById("statusToggleBtn");
    const statusPopover = document.getElementById("statusPopover");
    if (statusBtn && statusPopover) {
      statusBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const open = statusPopover.classList.toggle("is-open");
        statusBtn.setAttribute("aria-expanded", String(open));
      });
      document.addEventListener("click", (e) => {
        if (!statusPopover.contains(e.target) && e.target !== statusBtn) {
          statusPopover.classList.remove("is-open");
          statusBtn.setAttribute("aria-expanded", "false");
        }
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
          statusPopover.classList.remove("is-open");
          statusBtn.setAttribute("aria-expanded", "false");
          if (mobileDrawer) {
            mobileDrawer.classList.remove("is-open");
            if (mobileBtn) mobileBtn.setAttribute("aria-expanded", "false");
          }
        }
      });
    }

    syncCardSheen();
    initRevealObserver();
    refreshGlobalStatus();
  }

  window.MLStudio = {
    prefersReducedMotion,
    escapeHtml,
    readJsonScript,
    getTheme,
    setTheme,
    toast,
    setSliderFill,
    animateCounter,
    renderCallout,
    renderEmptyState,
    apiFetch,
    toFiniteNumber,
    formatMetric,
    readinessBadgeClass,
    readinessShortLabel,
    refreshGlobalStatus,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initChrome);
  } else {
    initChrome();
  }
})();
