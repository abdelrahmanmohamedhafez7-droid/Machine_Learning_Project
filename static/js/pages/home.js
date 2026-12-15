/* Home page — animated overview counters and live readiness badges */
(function () {
  "use strict";

  const { animateCounter } = window.MLStudio;

  function initHome() {
    document.querySelectorAll("[data-count-to]").forEach((el) => {
      const target = Number(el.getAttribute("data-count-to"));
      if (Number.isFinite(target)) {
        animateCounter(el, target, 0, "", 650);
      }
    });

    window.addEventListener("mlstudio:status", (e) => {
      const tasks = e.detail || {};
      const entries = Object.values(tasks);
      const ready = entries.filter((t) => t.predictor_ready).length;
      const countEl = document.getElementById("homeReadyCount");
      if (countEl) {
        countEl.textContent = `${ready}/${entries.length || 3}`;
      }
      ["regression", "classification", "images"].forEach((id) => {
        const badge = document.getElementById(`homeBadge-${id}`);
        const st = tasks[id];
        if (!badge || !st) return;
        badge.className = st.predictor_ready ? "badge badge-emerald" : "badge badge-amber";
        badge.textContent = st.predictor_ready ? "Model Ready" : `Awaiting ${st.track}`;
      });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initHome);
  } else {
    initHome();
  }
})();
