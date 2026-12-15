/* Classification Lab — Palmer Penguins 4 measurements, probabilities & 6-model compare */
(function () {
  "use strict";

  const { readJsonScript, setSliderFill, renderCallout, apiFetch, toast } = window.MLStudio;

  function init() {
    const task = readJsonScript("classificationTaskData");
    if (!task) return;

    const modelSelect = document.getElementById("clsModelSelect");
    const modelFamily = document.getElementById("clsModelFamily");
    const modelDesc = document.getElementById("clsModelDesc");
    const form = document.getElementById("classificationForm");
    const predictBtn = document.getElementById("clsPredictBtn");
    const compareBtn = document.getElementById("clsCompareBtn");
    const resetBtn = document.getElementById("clsResetBtn");
    const feedback = document.getElementById("clsFeedback");
    const resultBadge = document.getElementById("clsResultModelBadge");
    const speciesBadge = document.getElementById("clsSpeciesBadge");
    const speciesSub = document.getElementById("clsSpeciesSub");
    const probNote = document.getElementById("clsProbNote");
    const compareStatus = document.getElementById("clsCompareStatus");

    const modelMap = Object.fromEntries(task.models.map((m) => [m.id, m]));
    const defaults = Object.fromEntries(task.features.map((f) => [f.key, f.default]));

    function syncModelMeta() {
      const m = modelMap[modelSelect.value];
      if (!m) return;
      modelFamily.textContent = m.family;
      modelDesc.textContent = m.description;
      document.querySelectorAll("#clsCompareGrid .compare-item").forEach((card) => {
        card.classList.toggle("is-selected-model", card.dataset.modelCard === m.id);
      });
    }

    function applyFeatures(values) {
      task.features.forEach((f) => {
        if (!(f.key in values)) return;
        const rng = document.getElementById(`crng_${f.key}`);
        const num = document.getElementById(`cnum_${f.key}`);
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
        const num = document.getElementById(`cnum_${f.key}`);
        const raw = num.value.trim();
        const parsed = raw === "" ? NaN : Number(raw);
        const bad = !Number.isFinite(parsed) || parsed < f.min || parsed > f.max;
        num.classList.toggle("is-invalid", bad);
        if (bad) invalid.push(`${f.label} (${f.min}–${f.max})`);
        features[f.key] = parsed;
      });
      return { features, invalid };
    }

    function updateSpeciesDisplay(species, subtitle, tone = "") {
      speciesBadge.textContent = species;
      speciesBadge.className = "result-badge-lg";
      if (tone === "teal") speciesBadge.classList.add("result-badge-lg--teal");
      if (tone === "amber") speciesBadge.classList.add("result-badge-lg--amber");
      speciesSub.textContent = subtitle;
    }

    function speciesTone(name) {
      const lower = String(name || "").toLowerCase();
      if (lower.includes("gentoo")) return "teal";
      if (lower.includes("chinstrap")) return "amber";
      return "";
    }

    function renderProbabilities(probs) {
      const rows = document.querySelectorAll("#clsProbList [data-prob-species]");
      if (!probs || typeof probs !== "object" || !Object.keys(probs).length) {
        probNote.textContent = "Unavailable for this model (not fabricated)";
        rows.forEach((row) => {
          row.querySelector(".prob-pct").textContent = "N/A";
          row.querySelector(".prob-fill").style.width = "0%";
        });
        return;
      }
      probNote.textContent = "Model-supplied class probabilities";
      rows.forEach((row) => {
        const sp = row.dataset.probSpecies;
        const val = sp in probs ? Number(probs[sp]) : null;
        if (val !== null && Number.isFinite(val)) {
          const pct = Math.max(0, Math.min(100, val * 100));
          row.querySelector(".prob-pct").textContent = `${pct.toFixed(1)}%`;
          requestAnimationFrame(() => {
            row.querySelector(".prob-fill").style.width = `${pct.toFixed(2)}%`;
          });
        } else {
          row.querySelector(".prob-pct").textContent = "—";
          row.querySelector(".prob-fill").style.width = "0%";
        }
      });
    }

    function resetProbBars() {
      probNote.textContent = "Shown only when supplied by model";
      document.querySelectorAll("#clsProbList [data-prob-species]").forEach((row) => {
        row.querySelector(".prob-pct").textContent = "—";
        row.querySelector(".prob-fill").style.width = "0%";
      });
    }

    function setCompareCard(modelId, text, subText, muted = false) {
      const card = document.querySelector(`#clsCompareGrid [data-model-card="${modelId}"]`);
      if (!card) return;
      const valEl = card.querySelector(".compare-item-val");
      const subEl = card.querySelector(".compare-item-sub");
      if (valEl) {
        valEl.textContent = text;
        valEl.classList.toggle("text-muted", muted);
      }
      if (subEl && subText) subEl.textContent = subText;
    }

    // A preset chip only describes the values it loaded: any manual edit clears the marker.
    function clearPresetIndicators() {
      document.querySelectorAll("#clsPresets .chip-btn").forEach((c) => c.classList.remove("is-active"));
    }

    // Bind sliders
    task.features.forEach((f) => {
      const rng = document.getElementById(`crng_${f.key}`);
      const num = document.getElementById(`cnum_${f.key}`);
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
        const bad = num.value.trim() === "" || !Number.isFinite(v) || v < f.min || v > f.max;
        num.classList.toggle("is-invalid", bad);
        clearPresetIndicators();
      });
    });

    // Presets
    document.querySelectorAll("#clsPresets [data-preset-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = task.presets.find((p) => p.id === btn.dataset.presetId);
        if (!preset) return;
        applyFeatures(preset.features);
        document.querySelectorAll("#clsPresets .chip-btn").forEach((c) => c.classList.remove("is-active"));
        btn.classList.add("is-active");
        toast(`Loaded preset: ${preset.label}`, "info", 2000);
      });
    });

    modelSelect.addEventListener("change", syncModelMeta);
    syncModelMeta();

    async function runSingle() {
      const { features, invalid } = collectFeatures();
      if (invalid.length) {
        renderCallout(feedback, {
          tone: "error",
          title: "Please fix invalid measurements",
          message: `Out of range or invalid: ${invalid.join(", ")}.`,
        });
        return;
      }
      const modelId = modelSelect.value;
      const origHtml = predictBtn.innerHTML;
      predictBtn.disabled = true;
      predictBtn.innerHTML = '<span class="spinner" aria-hidden="true"></span> Classifying…';
      feedback.innerHTML = "";

      try {
        const { ok, status, data } = await apiFetch("/api/predict/classification", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_id: modelId, features }),
        });
        if (ok && data && data.status === "ok") {
          const sp = data.prediction;
          updateSpeciesDisplay(
            sp,
            `Predicted by ${modelMap[modelId]?.name || modelId}`,
            speciesTone(sp)
          );
          renderProbabilities(data.probabilities);
          resultBadge.className = "badge badge-emerald";
          resultBadge.textContent = modelMap[modelId]?.name || modelId;
          const probSub =
            data.probabilities && sp in data.probabilities
              ? `${(Number(data.probabilities[sp]) * 100).toFixed(1)}% confidence`
              : "No probabilities exposed";
          setCompareCard(modelId, sp, probSub, false);
          renderCallout(feedback, {
            tone: "ok",
            title: `Predicted species: ${sp}`,
            message: data.probabilities
              ? "Class probability bars reflect exact model-returned scores."
              : "This classifier did not supply probabilities; none were fabricated.",
          });
        } else if (status === 503 || (data && data.status === "not_ready")) {
          updateSpeciesDisplay("Not Ready", "Awaiting track A2 model artifacts.");
          resetProbBars();
          resultBadge.className = "badge badge-amber";
          resultBadge.textContent = "Model Not Ready";
          renderCallout(feedback, {
            tone: "warn",
            title: "Model artifact not ready (HTTP 503)",
            message: (data && data.error) || "Upstream A2 artifact is missing.",
          });
        } else {
          updateSpeciesDisplay("Invalid Input", "Review the error message below.");
          resetProbBars();
          resultBadge.className = "badge badge-rose";
          resultBadge.textContent = "Request Rejected";
          renderCallout(feedback, {
            tone: "error",
            title: `Classification error (HTTP ${status})`,
            message: (data && data.error) || "Unable to complete prediction.",
          });
        }
      } catch (_) {
        renderCallout(feedback, {
          tone: "error",
          title: "Network error",
          message: "Could not reach /api/predict/classification.",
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
          title: "Please fix invalid measurements",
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
            const { ok, status, data } = await apiFetch("/api/predict/classification", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ model_id: m.id, features }),
            });
            if (ok && data && data.status === "ok") {
              readyCount += 1;
              const sp = data.prediction;
              const sub =
                data.probabilities && sp in data.probabilities
                  ? `${(Number(data.probabilities[sp]) * 100).toFixed(1)}% prob`
                  : "Label only";
              setCompareCard(m.id, sp, sub, false);
              if (m.id === modelSelect.value) {
                updateSpeciesDisplay(sp, `Predicted by ${m.name}`, speciesTone(sp));
                renderProbabilities(data.probabilities);
                resultBadge.className = "badge badge-emerald";
                resultBadge.textContent = m.name;
              }
            } else if (status === 503) {
              setCompareCard(m.id, "Not ready", "Awaiting A2 artifact", true);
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
        toast("All 6 classifiers returned predictions.", "success");
      } else if (readyCount > 0) {
        compareStatus.className = "badge badge-teal";
        compareStatus.textContent = `${readyCount}/${task.models.length} Ready`;
      } else {
        compareStatus.className = "badge badge-amber";
        compareStatus.textContent = "Awaiting A2";
        renderCallout(feedback, {
          tone: "warn",
          title: "No classification models ready yet",
          message: notReadyMsg || "Integrate track A2 pipelines into models/classification/.",
        });
      }
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      runSingle();
    });
    compareBtn.addEventListener("click", runCompareAll);
    resetBtn.addEventListener("click", () => {
      applyFeatures(defaults);
      document.querySelectorAll("#clsPresets .chip-btn").forEach((c) => c.classList.remove("is-active"));
      updateSpeciesDisplay("Awaiting Model", "Run a prediction to query the trained classifier pipeline.");
      resetProbBars();
      resultBadge.className = "badge badge-neutral";
      resultBadge.textContent = "No prediction yet";
      feedback.innerHTML = "";
      compareStatus.className = "badge badge-neutral";
      compareStatus.textContent = "Idle";
      task.models.forEach((m) => setCompareCard(m.id, "—", m.family, true));
      toast("Measurements reset to defaults", "info", 1800);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
