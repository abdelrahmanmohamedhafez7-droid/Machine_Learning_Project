/* Image Lab — Drag & Drop, Validation, Scanning Overlay, 3-Model Comparison */
(function () {
  "use strict";

  const { readJsonScript, renderCallout, apiFetch, toast, escapeHtml } = window.MLStudio;
  const MAX_BYTES = 8 * 1024 * 1024;
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
  const ALLOWED_EXT = /\.(jpe?g|png|webp)$/i;

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function init() {
    const task = readJsonScript("imagesTaskData");
    if (!task) return;

    const fileInput = document.getElementById("imageFileInput");
    const dropzone = document.getElementById("imageDropzone");
    const previewWrap = document.getElementById("imagePreviewWrap");
    const previewStage = document.getElementById("previewStage");
    const previewEl = document.getElementById("imagePreviewEl");
    const metaStrip = document.getElementById("imageMetaStrip");
    const replaceBtn = document.getElementById("imgReplaceBtn");
    const removeBtn = document.getElementById("imgRemoveBtn");
    const modelSelect = document.getElementById("imgModelSelect");
    const modelFamily = document.getElementById("imgModelFamily");
    const modelDesc = document.getElementById("imgModelDesc");
    const valError = document.getElementById("imgValidationError");
    const predictBtn = document.getElementById("imgPredictBtn");
    const compareBtn = document.getElementById("imgCompareBtn");
    const feedback = document.getElementById("imgFeedback");
    const resultBadge = document.getElementById("imgResultModelBadge");
    const predBadge = document.getElementById("imgPredBadge");
    const predSub = document.getElementById("imgPredSub");
    const compareStatus = document.getElementById("imgCompareStatus");

    const modelMap = Object.fromEntries(task.models.map((m) => [m.id, m]));
    let selectedFile = null;
    let objectUrl = null;

    function syncModelMeta() {
      const m = modelMap[modelSelect.value];
      if (!m) return;
      modelFamily.textContent = m.family;
      modelDesc.textContent = m.description;
      document.querySelectorAll("#imgCompareGrid .compare-item").forEach((card) => {
        card.classList.toggle("is-selected-model", card.dataset.modelCard === m.id);
      });
    }

    function resetProbBars() {
      document.querySelectorAll("#imgProbList [data-prob-label]").forEach((row) => {
        row.querySelector(".prob-pct").textContent = "—";
        row.querySelector(".prob-fill").style.width = "0%";
      });
    }

    function renderProbabilities(probs) {
      const rows = document.querySelectorAll("#imgProbList [data-prob-label]");
      if (!probs || typeof probs !== "object" || !Object.keys(probs).length) {
        rows.forEach((row) => {
          row.querySelector(".prob-pct").textContent = "N/A";
          row.querySelector(".prob-fill").style.width = "0%";
        });
        return;
      }
      rows.forEach((row) => {
        const label = row.dataset.probLabel;
        const matchKey = Object.keys(probs).find((k) => k.toLowerCase() === label.toLowerCase());
        if (matchKey !== undefined && Number.isFinite(Number(probs[matchKey]))) {
          const pct = Math.max(0, Math.min(100, Number(probs[matchKey]) * 100));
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

    function setCompareCard(modelId, text, subText, muted = false) {
      const card = document.querySelector(`#imgCompareGrid [data-model-card="${modelId}"]`);
      if (!card) return;
      const valEl = card.querySelector(".compare-item-val");
      const subEl = card.querySelector(".compare-item-sub");
      if (valEl) {
        valEl.textContent = text;
        valEl.classList.toggle("text-muted", muted);
      }
      if (subEl && subText) subEl.textContent = subText;
    }

    function clearSelection() {
      selectedFile = null;
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = null;
      }
      fileInput.value = "";
      previewEl.src = "";
      previewWrap.classList.add("hidden");
      dropzone.classList.remove("hidden");
      predictBtn.disabled = true;
      compareBtn.disabled = true;
      valError.innerHTML = "";
      feedback.innerHTML = "";
      predBadge.className = "result-badge-lg";
      predBadge.textContent = "Awaiting Image";
      predSub.textContent = "Upload a Cat or Dog image and run one of the three vision pipelines.";
      resultBadge.className = "badge badge-neutral";
      resultBadge.textContent = "No prediction yet";
      resetProbBars();
      document.querySelectorAll("#demoSampleGrid .sample-card").forEach((c) => c.classList.remove("is-selected"));
      task.models.forEach((m) => setCompareCard(m.id, "—", m.family, true));
      compareStatus.className = "badge badge-neutral";
      compareStatus.textContent = "Idle";
    }

    function acceptFile(file, sourceTag = "Local upload") {
      valError.innerHTML = "";
      feedback.innerHTML = "";

      const typeOk = ALLOWED_TYPES.has(file.type) || ALLOWED_EXT.test(file.name || "");
      if (!typeOk) {
        renderCallout(valError, {
          tone: "error",
          title: "Unsupported file format",
          message: "Please choose a JPG, JPEG, PNG, or WebP image file.",
        });
        return;
      }
      if (file.size === 0) {
        renderCallout(valError, {
          tone: "error",
          title: "Empty file",
          message: "The selected image file is empty.",
        });
        return;
      }
      if (file.size > MAX_BYTES) {
        renderCallout(valError, {
          tone: "error",
          title: "File too large",
          message: `File is ${formatBytes(file.size)}. Maximum allowed size is 8 MB.`,
        });
        return;
      }

      if (objectUrl) URL.revokeObjectURL(objectUrl);
      selectedFile = file;
      objectUrl = URL.createObjectURL(file);
      previewEl.src = objectUrl;
      previewWrap.classList.remove("hidden");
      dropzone.classList.add("hidden");
      predictBtn.disabled = false;
      compareBtn.disabled = false;
      predBadge.className = "result-badge-lg";
      predBadge.textContent = "Ready to Classify";
      predSub.textContent = `Loaded '${file.name}' — click Classify Image or Compare All 3 Models.`;
      resetProbBars();

      metaStrip.innerHTML = `
        <span class="badge badge-neutral">${escapeHtml(file.name)}</span>
        <span class="badge badge-teal">${escapeHtml(formatBytes(file.size))}</span>
        <span class="badge badge-violet">${escapeHtml(sourceTag)}</span>`;
      previewEl.onload = () => {
        const dims = document.createElement("span");
        dims.className = "badge badge-neutral";
        dims.textContent = `${previewEl.naturalWidth}×${previewEl.naturalHeight} px`;
        metaStrip.appendChild(dims);
      };
    }

    // Drag & Drop handlers
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    ["dragenter", "dragover"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dropzone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("is-dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) {
        document.querySelectorAll("#demoSampleGrid .sample-card").forEach((c) => c.classList.remove("is-selected"));
        acceptFile(file, "Local drop");
      }
    });
    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (file) {
        document.querySelectorAll("#demoSampleGrid .sample-card").forEach((c) => c.classList.remove("is-selected"));
        acceptFile(file, "Local upload");
      }
    });
    replaceBtn.addEventListener("click", () => fileInput.click());
    removeBtn.addEventListener("click", clearSelection);

    // Demo sample cards
    document.querySelectorAll("#demoSampleGrid .sample-card").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const url = btn.dataset.sampleUrl;
        const name = btn.dataset.sampleName || "sample.jpg";
        const title = btn.dataset.sampleTitle || name;
        try {
          const resp = await fetch(url);
          if (!resp.ok) throw new Error("fetch failed");
          const blob = await resp.blob();
          const file = new File([blob], name, { type: blob.type || "image/jpeg" });
          document.querySelectorAll("#demoSampleGrid .sample-card").forEach((c) => c.classList.remove("is-selected"));
          btn.classList.add("is-selected");
          acceptFile(file, "External demo sample");
          toast(`Loaded demo sample: ${title}`, "info", 2000);
        } catch (_) {
          toast("Could not load demo sample image.", "error");
        }
      });
    });

    modelSelect.addEventListener("change", syncModelMeta);
    syncModelMeta();

    async function callPredict(modelId) {
      const formData = new FormData();
      formData.append("image", selectedFile);
      formData.append("model_id", modelId);
      return apiFetch("/api/predict/images", { method: "POST", body: formData });
    }

    async function runSingle() {
      if (!selectedFile) return;
      const modelId = modelSelect.value;
      const origHtml = predictBtn.innerHTML;
      predictBtn.disabled = true;
      compareBtn.disabled = true;
      predictBtn.innerHTML = '<span class="spinner" aria-hidden="true"></span> Scanning…';
      previewStage.classList.add("is-scanning");
      feedback.innerHTML = "";

      try {
        const { ok, status, data } = await callPredict(modelId);
        if (ok && data && data.status === "ok") {
          const pred = data.prediction;
          predBadge.textContent = pred;
          predBadge.className = pred === "Dog" ? "result-badge-lg result-badge-lg--teal" : "result-badge-lg";
          predSub.textContent = `Classified by ${modelMap[modelId]?.name || modelId} (RGB ${data.image_meta?.width}×${data.image_meta?.height})`;
          renderProbabilities(data.probabilities);
          resultBadge.className = "badge badge-emerald";
          resultBadge.textContent = modelMap[modelId]?.name || modelId;
          const probSub =
            data.probabilities && pred in data.probabilities
              ? `${(Number(data.probabilities[pred]) * 100).toFixed(1)}% prob`
              : "Label only";
          setCompareCard(modelId, pred, probSub, false);
          renderCallout(feedback, {
            tone: "ok",
            title: `Predicted: ${pred}`,
            message: data.probabilities
              ? "Probabilities came directly from the image model. Binary Cat vs. Dog scope applies."
              : "This model returned a class label without probabilities; none were fabricated.",
          });
        } else if (status === 503 || (data && data.status === "not_ready")) {
          predBadge.className = "result-badge-lg result-badge-lg--amber";
          predBadge.textContent = "Not Ready";
          predSub.textContent = "Image passed validation, but track A3 model artifacts are missing.";
          resetProbBars();
          resultBadge.className = "badge badge-amber";
          resultBadge.textContent = "Model Not Ready";
          renderCallout(feedback, {
            tone: "warn",
            title: "Image model not ready (HTTP 503)",
            message: (data && data.error) || "Upstream A3 model artifact is missing. No fake prediction was generated.",
          });
        } else {
          predBadge.className = "result-badge-lg";
          predBadge.textContent = "Upload Rejected";
          predSub.textContent = "See validation message below.";
          resetProbBars();
          resultBadge.className = "badge badge-rose";
          resultBadge.textContent = "Error";
          renderCallout(feedback, {
            tone: "error",
            title: `Image rejected (HTTP ${status})`,
            message: (data && data.error) || "Unable to classify this image.",
          });
        }
      } catch (_) {
        renderCallout(feedback, {
          tone: "error",
          title: "Network error",
          message: "Could not reach /api/predict/images.",
        });
      } finally {
        previewStage.classList.remove("is-scanning");
        predictBtn.disabled = false;
        compareBtn.disabled = false;
        predictBtn.innerHTML = origHtml;
      }
    }

    async function runCompareAll() {
      if (!selectedFile) return;
      predictBtn.disabled = true;
      compareBtn.disabled = true;
      previewStage.classList.add("is-scanning");
      compareStatus.className = "badge badge-teal";
      compareStatus.textContent = "Scanning…";
      task.models.forEach((m) => setCompareCard(m.id, "…", "Running", true));

      let readyCount = 0;
      let notReadyMsg = "";

      await Promise.all(
        task.models.map(async (m) => {
          try {
            const { ok, status, data } = await callPredict(m.id);
            if (ok && data && data.status === "ok") {
              readyCount += 1;
              const p = data.prediction;
              const sub =
                data.probabilities && p in data.probabilities
                  ? `${(Number(data.probabilities[p]) * 100).toFixed(1)}% prob`
                  : "Label only";
              setCompareCard(m.id, p, sub, false);
              if (m.id === modelSelect.value) {
                predBadge.textContent = p;
                predBadge.className = p === "Dog" ? "result-badge-lg result-badge-lg--teal" : "result-badge-lg";
                predSub.textContent = `Classified by ${m.name}`;
                renderProbabilities(data.probabilities);
                resultBadge.className = "badge badge-emerald";
                resultBadge.textContent = m.name;
              }
            } else if (status === 503) {
              setCompareCard(m.id, "Not ready", "Awaiting A3 artifact", true);
              if (!notReadyMsg && data && data.error) notReadyMsg = data.error;
            } else {
              setCompareCard(m.id, "Error", (data && data.error) || `HTTP ${status}`, true);
            }
          } catch (_) {
            setCompareCard(m.id, "Offline", "Network error", true);
          }
        })
      );

      previewStage.classList.remove("is-scanning");
      predictBtn.disabled = false;
      compareBtn.disabled = false;

      if (readyCount === task.models.length) {
        compareStatus.className = "badge badge-emerald";
        compareStatus.textContent = `${readyCount}/${task.models.length} Ready`;
        toast("All 3 image models finished classification.", "success");
      } else if (readyCount > 0) {
        compareStatus.className = "badge badge-teal";
        compareStatus.textContent = `${readyCount}/${task.models.length} Ready`;
      } else {
        compareStatus.className = "badge badge-amber";
        compareStatus.textContent = "Awaiting A3";
        renderCallout(feedback, {
          tone: "warn",
          title: "No image models ready yet",
          message: notReadyMsg || "Integrate track A3 models into models/images/ to enable predictions.",
        });
      }
    }

    predictBtn.addEventListener("click", runSingle);
    compareBtn.addEventListener("click", runCompareAll);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
