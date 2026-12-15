/* Regression Lab — 7 vehicle inputs, animated MPG gauge, 6-model comparison */
(function () {
  "use strict";

  const { readJsonScript, setSliderFill, animateCounter, renderCallout, apiFetch, toast, escapeHtml } =
    window.MLStudio;

  const GAUGE_MIN = 5;
  const GAUGE_MAX = 50;
  const ARC_LENGTH = 351.86; // pi * r (112)

  function updateGauge(mpg, subtitle = "MPG · PREDICTED") {
    const arc = document.getElementById("mpgGaugeArc");
    const needle = document.getElementById("mpgGaugeNeedle");
    const valEl = document.getElementById("mpgGaugeValue");
    const subEl = document.getElementById("mpgGaugeSub");

    if (mpg === null || mpg === undefined || !Number.isFinite(Number(mpg))) {
      if (arc) arc.style.strokeDashoffset = String(ARC_LENGTH);
      if (needle) needle.style.transform = "rotate(-90deg)";
      if (valEl) valEl.textContent = "—";
      if (subEl) subEl.textContent = subtitle;
      return;
    }

    const numeric = Number(mpg);
    const ratio = Math.max(0, Math.min(1, (numeric - GAUGE_MIN) / (GAUGE_MAX - GAUGE_MIN)));
    if (arc) arc.style.strokeDashoffset = String((ARC_LENGTH * (1 - ratio)).toFixed(2));
    if (needle) needle.style.transform = `rotate(${(-90 + ratio * 180).toFixed(1)}deg)`;
    if (valEl) animateCounter(valEl, numeric, 2, "", 620);
    if (subEl) {
      const band = numeric >= 32 ? "HIGH EFFICIENCY" : numeric >= 22 ? "BALANCED" : "HEAVY CONSUMPTION";
      subEl.textContent = `MPG · ${band}`;
    }
  }

  function init() {
    const task = readJsonScript("regressionTaskData");
    if (!task) return;

    const modelSelect = document.getElementById("regModelSelect");
    const modelFamily = document.getElementById("regModelFamily");
    const modelDesc = document.getElementById("regModelDesc");
    const form = document.getElementById("regressionForm");
    const predictBtn = document.getElementById("regPredictBtn");
    const compareBtn = document.getElementById("regCompareBtn");
    const resetBtn = document.getElementById("regResetBtn");
    const feedback = document.getElementById("regFeedback");
    const resultBadge = document.getElementById("regResultModelBadge");
    const compareStatus = document.getElementById("regCompareStatus");

    const modelMap = Object.fromEntries(task.models.map((m) => [m.id, m]));
    const defaults = Object.fromEntries(task.features.map((f) => [f.key, f.default]));

    function syncModelMeta() {
      const m = modelMap[modelSelect.value];
      if (!m) return;
      modelFamily.textContent = m.family;
      modelDesc.textContent = m.description;
      document.querySelectorAll("#regCompareGrid .compare-item").forEach((card) => {
        card.classList.toggle("is-selected-model", card.dataset.modelCard === m.id);
      });
    }

    function setOriginValue(val) {
      const hidden = document.getElementById("feat_origin");
      if (hidden) hidden.value = String(val);
      document.querySelectorAll("#originSegmented .seg-btn").forEach((btn) => {
        const active = String(btn.dataset.originVal) === String(val);
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-checked", String(active));
      });
    }

    function applyFeatures(values) {
      task.features.forEach((f) => {
        if (!(f.key in values)) return;
        if (f.type === "enum") {
          setOriginValue(values[f.key]);
          return;
        }
        const rng = document.getElementById(`rng_${f.key}`);
        const num = document.getElementById(`num_${f.key}`);
        if (rng) {
          rng.value = String(values[f.key]);
          setSliderFill(rng);
        }
        if (num) {
          num.value = String(values[f.key]);
          num.classList.remove("is-invalid");
        }
      });
    }

    function collectFeatures() {
      const features = {};
      const invalid = [];
      task.features.forEach((f) => {
        if (f.type === "enum") {
          features[f.key] = Number(document.getElementById("feat_origin").value);
          return;
        }
        const num = document.getElementById(`num_${f.key}`);
        const raw = num.value.trim();
        const parsed = raw === "" ? NaN : Number(raw);
        const bad =
          !Number.isFinite(parsed) ||
          parsed < f.min ||
          parsed > f.max ||
          (f.type === "int" && !Number.isInteger(parsed));
        num.classList.toggle("is-invalid", bad);
        if (bad) invalid.push(`${f.label} (${f.min}–${f.max})`);
        features[f.key] = parsed;
      });
      return { features, invalid };
    }

    // A preset chip only describes the values it loaded: any manual edit clears the marker.
    function clearPresetIndicators() {
      document.querySelectorAll("#regPresets .chip-btn").forEach((c) => c.classList.remove("is-active"));
    }

    // Bind sliders <-> numeric inputs
    task.features.forEach((f) => {
      if (f.type === "enum") return;
      const rng = document.getElementById(`rng_${f.key}`);
      const num = document.getElementById(`num_${f.key}`);
      setSliderFill(rng);
      rng.addEventListener("input", () => {
        num.value = rng.value;
        num.classList.remove("is-invalid");
        setSliderFill(rng);
        clearPresetIndicators();
      });
      num.addEventListener("input", () => {
        const v = Number(num.value);
        if (Number.isFinite(v)) {
          rng.value = String(Math.max(f.min, Math.min(f.max, v)));
          setSliderFill(rng);
        }
        const bad =
          num.value.trim() === "" || !Number.isFinite(v) || v < f.min || v > f.max || (f.type === "int" && !Number.isInteger(v));
        num.classList.toggle("is-invalid", bad);
        clearPresetIndicators();
      });
    });

    // Origin segmented radio
    document.querySelectorAll("#originSegmented .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setOriginValue(btn.dataset.originVal);
        clearPresetIndicators();
      });
    });

    // Presets
    document.querySelectorAll("#regPresets [data-preset-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = task.presets.find((p) => p.id === btn.dataset.presetId);
        if (!preset) return;
        applyFeatures(preset.features);
        document.querySelectorAll("#regPresets .chip-btn").forEach((c) => c.classList.remove("is-active"));
        btn.classList.add("is-active");
        toast(`Loaded preset: ${preset.label}`, "info", 2000);
      });
    });

    modelSelect.addEventListener("change", syncModelMeta);
    syncModelMeta();

    function setCompareCard(modelId, text, subText, muted = false) {
      const card = document.querySelector(`#regCompareGrid [data-model-card="${modelId}"]`);
      if (!card) return;
      const valEl = card.querySelector(".compare-item-val");
      const subEl = card.querySelector(".compare-item-sub");
      if (valEl) {
        valEl.textContent = text;
        valEl.classList.toggle("text-muted", muted);
      }
      if (subEl && subText) subEl.textContent = subText;
    }

    async function runSinglePrediction() {
      const { features, invalid } = collectFeatures();
      if (invalid.length) {
        renderCallout(feedback, {
          tone: "error",
          title: "Please fix invalid feature values",
          message: `Out of range or invalid: ${invalid.join(", ")}.`,
        });
        return;
      }
      const modelId = modelSelect.value;
      const origHtml = predictBtn.innerHTML;
      predictBtn.disabled = true;
      predictBtn.innerHTML = '<span class="spinner" aria-hidden="true"></span> Predicting…';
      feedback.innerHTML = "";

      try {
        const { ok, status, data } = await apiFetch("/api/predict/regression", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_id: modelId, features }),
        });

        if (ok && data && data.status === "ok" && Number.isFinite(Number(data.prediction))) {
          const val = Number(data.prediction);
          updateGauge(val);
          resultBadge.className = "badge badge-emerald";
          resultBadge.textContent = `${modelMap[modelId]?.name || modelId}`;
          setCompareCard(modelId, `${val.toFixed(2)} MPG`, modelMap[modelId]?.family || "", false);
          renderCallout(feedback, {
            tone: "ok",
            title: `Predicted ${val.toFixed(2)} MPG`,
            message: `Returned by live Python model '${modelId}' via POST /api/predict/regression.`,
          });
        } else if (status === 503 || (data && data.status === "not_ready")) {
          updateGauge(null, "MPG · NOT READY");
          resultBadge.className = "badge badge-amber";
          resultBadge.textContent = "Model Not Ready";
          renderCallout(feedback, {
            tone: "warn",
            title: "Model artifact not ready (HTTP 503)",
            message: (data && data.error) || "Upstream A1 model artifact is missing. No fake prediction was generated.",
          });
        } else {
          updateGauge(null, "MPG · ERROR");
          resultBadge.className = "badge badge-rose";
          resultBadge.textContent = "Request Rejected";
          renderCallout(feedback, {
            tone: "error",
            title: `Prediction error (HTTP ${status})`,
            message: (data && data.error) || "Unable to complete prediction.",
          });
        }
      } catch (_) {
        renderCallout(feedback, {
          tone: "error",
          title: "Network error",
          message: "Could not reach /api/predict/regression. Check that Flask is running.",
        });
      } finally {
        predictBtn.disabled = false;
        predictBtn.innerHTML = origHtml;
      }
    }

    async function runCompareAll() {
      const { features, invalid } = collectFeatures();
      if (invalid.length) {
        renderCallout(feedback, {
          tone: "error",
          title: "Please fix invalid feature values",
          message: `Out of range or invalid: ${invalid.join(", ")}.`,
        });
        return;
      }
      compareBtn.disabled = true;
      compareStatus.className = "badge badge-teal";
      compareStatus.textContent = "Querying…";
      task.models.forEach((m) => setCompareCard(m.id, "…", "Running", true));

      let readyCount = 0;
      let notReadyMsg = "";

      await Promise.all(
        task.models.map(async (m) => {
          try {
            const { ok, status, data } = await apiFetch("/api/predict/regression", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ model_id: m.id, features }),
            });
            if (ok && data && Number.isFinite(Number(data.prediction))) {
              readyCount += 1;
              const v = Number(data.prediction);
              setCompareCard(m.id, `${v.toFixed(2)} MPG`, m.family, false);
              if (m.id === modelSelect.value) {
                updateGauge(v);
                resultBadge.className = "badge badge-emerald";
                resultBadge.textContent = m.name;
              }
            } else if (status === 503) {
              setCompareCard(m.id, "Not ready", "Awaiting A1 artifact", true);
              if (!notReadyMsg && data && data.error) notReadyMsg = data.error;
            } else {
              setCompareCard(m.id, "Error", (data && data.error) || `HTTP ${status}`, true);
            }
          } catch (_) {
            setCompareCard(m.id, "Offline", "Network error", true);
          }
        })
      );

      compareBtn.disabled = false;
      if (readyCount === task.models.length) {
        compareStatus.className = "badge badge-emerald";
        compareStatus.textContent = `${readyCount}/${task.models.length} Ready`;
        toast("All 6 regression models predicted successfully.", "success");
      } else if (readyCount > 0) {
        compareStatus.className = "badge badge-teal";
        compareStatus.textContent = `${readyCount}/${task.models.length} Ready`;
      } else {
        compareStatus.className = "badge badge-amber";
        compareStatus.textContent = "Awaiting A1";
        renderCallout(feedback, {
          tone: "warn",
          title: "No regression models ready yet",
          message: notReadyMsg || "Integrate track A1 pipelines into models/regression/ to enable live comparisons.",
        });
      }
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      runSinglePrediction();
    });
    compareBtn.addEventListener("click", runCompareAll);
    resetBtn.addEventListener("click", () => {
      applyFeatures(defaults);
      document.querySelectorAll("#regPresets .chip-btn").forEach((c) => c.classList.remove("is-active"));
      updateGauge(null, "MPG · AWAITING MODEL");
      resultBadge.className = "badge badge-neutral";
      resultBadge.textContent = "No prediction yet";
      feedback.innerHTML = "";
      compareStatus.className = "badge badge-neutral";
      compareStatus.textContent = "Idle";
      task.models.forEach((m) => setCompareCard(m.id, "—", m.family, true));
      toast("Inputs reset to defaults", "info", 1800);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
