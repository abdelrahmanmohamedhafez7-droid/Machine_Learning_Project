/* Model Comparison Studio — metrics.json + charts.json interactive analytics */
(function () {
  "use strict";

  // -------------------------------------------------------------------------
  // Pure adapter helpers (also exported on window.MLStudioAdapters for testing)
  // -------------------------------------------------------------------------

  function toFiniteNumber(value) {
    if (value === null || value === undefined || value === "" || typeof value === "boolean") {
      return null;
    }
    const num = Number(value);
    return Number.isFinite(num) ? num : null;
  }

  function normalizePartition(raw) {
    if (typeof raw !== "string" || !raw.trim()) return null;
    const s = raw.trim().toLowerCase().replace(/[\s-]+/g, "_");
    if (s.includes("test") || s === "held_out" || s === "holdout_test") return "test";
    if (s.includes("val") && !s.includes("cross")) return "validation";
    if (s === "cv" || s.includes("cross_val") || s.includes("fold") || s.includes("train_cv")) return "cv";
    if (s === "train" || s === "training") return "train";
    return s;
  }

  function partitionDisplayLabel(raw, canonical) {
    if (canonical === "cv") return raw && String(raw).trim() ? String(raw).trim() : "Cross-Validation";
    if (canonical === "validation") return raw && String(raw).trim() ? String(raw).trim() : "Validation Split";
    if (canonical === "test") return raw && String(raw).trim() ? String(raw).trim() : "Held-out Test";
    if (canonical === "train") return "Training Split";
    return raw ? String(raw).trim() : "Unspecified Partition";
  }

  function normalizeProtocol(raw) {
    if (typeof raw !== "string" || !raw.trim()) return null;
    return raw.trim().toLowerCase().replace(/\s+/g, " ");
  }

  function isEpochRecordArray(val) {
    return (
      Array.isArray(val) &&
      val.length > 0 &&
      val.every((item) => item && typeof item === "object" && !Array.isArray(item))
    );
  }

  function isHistoryDict(obj) {
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) return false;
    const historyKeys = [
      "epochs",
      "epoch",
      "train_sizes",
      "labels",
      "steps",
      "accuracy",
      "train_accuracy",
      "val_accuracy",
      "loss",
      "train_loss",
      "val_loss",
      "train_score",
      "val_score",
      "score",
      "series",
    ];
    return historyKeys.some((k) => k in obj && (Array.isArray(obj[k]) || k === "series"));
  }

  function extractSingleHistory(rawInput) {
    const empty = {
      labels: [],
      xLabel: "Epoch",
      accuracyLabel: "Accuracy / Score",
      lossLabel: "Loss",
      accuracySeries: [],
      lossSeries: [],
    };
    if (!rawInput) return empty;

    // Unwrap nested .history dict if provided
    const src =
      rawInput && typeof rawInput === "object" && !Array.isArray(rawInput) && rawInput.history && typeof rawInput.history === "object"
        ? { ...rawInput.history, x_label: rawInput.x_label || rawInput.history.x_label, y_label: rawInput.y_label || rawInput.history.y_label }
        : rawInput;

    // Format A: Array of epoch records ([{epoch, accuracy/train_accuracy, val_accuracy, loss/train_loss, val_loss}])
    if (isEpochRecordArray(src)) {
      const labels = src.map((rec, i) => (rec.epoch !== undefined && rec.epoch !== null ? rec.epoch : rec.step !== undefined && rec.step !== null ? rec.step : i + 1));
      const keyDefs = [
        { key: "accuracy", label: "Accuracy", group: "accuracy" },
        { key: "train_accuracy", label: "Train Accuracy", group: "accuracy" },
        { key: "val_accuracy", label: "Val Accuracy", group: "accuracy" },
        { key: "train_score", label: "Train Score", group: "accuracy" },
        { key: "val_score", label: "Val Score", group: "accuracy" },
        { key: "score", label: "Score", group: "accuracy" },
        { key: "loss", label: "Loss", group: "loss" },
        { key: "train_loss", label: "Train Loss", group: "loss" },
        { key: "val_loss", label: "Val Loss", group: "loss" },
      ];
      const accuracySeries = [];
      const lossSeries = [];
      keyDefs.forEach((def) => {
        if (src.some((rec) => def.key in rec)) {
          const data = src.map((rec) => toFiniteNumber(rec[def.key]));
          if (data.some((v) => v !== null)) {
            const target = def.group === "loss" ? lossSeries : accuracySeries;
            target.push({ label: def.label, data });
          }
        }
      });
      return { ...empty, labels, accuracySeries, lossSeries };
    }

    if (typeof src !== "object" || Array.isArray(src)) return empty;

    // Format D: Generic { labels, series: [{ label, data, kind? }] }
    if (Array.isArray(src.series)) {
      const accuracySeries = [];
      const lossSeries = [];
      src.series.forEach((s, idx) => {
        if (!s || typeof s !== "object") return;
        const arr = Array.isArray(s.data) ? s.data : Array.isArray(s.values) ? s.values : null;
        if (!arr) return;
        const data = arr.map(toFiniteNumber);
        if (!data.some((v) => v !== null)) return;
        const label = s.label || `Series ${idx + 1}`;
        const kindHint = String(s.kind || s.metric || s.group || "").toLowerCase();
        const isLoss =
          kindHint === "loss" ||
          kindHint === "error" ||
          (!kindHint && /\b(loss|error|mse|mae|rmse|cross.?entropy)\b/i.test(label));
        if (isLoss) lossSeries.push({ label, data });
        else accuracySeries.push({ label, data });
      });
      const longest = Math.max(
        0,
        ...accuracySeries.map((s) => s.data.length),
        ...lossSeries.map((s) => s.data.length)
      );
      const rawLabels = src.labels || src.epochs || src.epoch || src.train_sizes || src.steps || [];
      const labels = rawLabels.length ? rawLabels : Array.from({ length: longest }, (_, i) => i + 1);
      return {
        labels,
        xLabel: src.x_label || (src.train_sizes ? "Training Set Size" : "Epoch / Step"),
        accuracyLabel: src.accuracy_label || src.y_label || "Accuracy / Score",
        lossLabel: src.loss_label || "Loss",
        accuracySeries,
        lossSeries,
      };
    }

    // Format C (or inside Format B): History dictionary with parallel arrays
    const accDefs = [
      ["accuracy", "Accuracy"],
      ["train_accuracy", "Train Accuracy"],
      ["val_accuracy", "Val Accuracy"],
      ["train_score", "Train Score"],
      ["val_score", "Val Score"],
      ["score", "Score"],
    ];
    const lossDefs = [
      ["loss", "Loss"],
      ["train_loss", "Train Loss"],
      ["val_loss", "Val Loss"],
    ];
    const accuracySeries = [];
    const lossSeries = [];

    accDefs.forEach(([key, label]) => {
      if (Array.isArray(src[key])) {
        const data = src[key].map(toFiniteNumber);
        if (data.some((v) => v !== null)) accuracySeries.push({ label, data });
      }
    });
    lossDefs.forEach(([key, label]) => {
      if (Array.isArray(src[key])) {
        const data = src[key].map(toFiniteNumber);
        if (data.some((v) => v !== null)) lossSeries.push({ label, data });
      }
    });

    const rawLabels = src.epochs || src.epoch || src.train_sizes || src.labels || src.steps || [];
    const longest = Math.max(
      0,
      ...accuracySeries.map((s) => s.data.length),
      ...lossSeries.map((s) => s.data.length)
    );
    const labels = Array.isArray(rawLabels) && rawLabels.length
      ? rawLabels
      : Array.from({ length: longest }, (_, i) => i + 1);

    return {
      labels,
      xLabel: src.x_label || (Array.isArray(src.train_sizes) && src.train_sizes.length ? "Training Set Size" : "Epoch"),
      accuracyLabel: src.accuracy_label || src.y_label || "Accuracy / Score",
      lossLabel: src.loss_label || "Loss",
      accuracySeries,
      lossSeries,
    };
  }

  function normalizeLearningCurves(charts) {
    const raw = (charts && (charts.learning_curves || charts.training_history)) || null;
    if (!raw) return { modelIds: [], histories: {} };

    const histories = {};

    // Flat array of epoch records
    if (isEpochRecordArray(raw)) {
      const parsed = extractSingleHistory(raw);
      if (parsed.accuracySeries.length || parsed.lossSeries.length) {
        histories.default = parsed;
      }
      return { modelIds: Object.keys(histories), histories };
    }

    if (typeof raw !== "object") return { modelIds: [], histories: {} };

    // Flat history dict or generic { labels, series }
    if (isHistoryDict(raw)) {
      const parsed = extractSingleHistory(raw);
      if (parsed.accuracySeries.length || parsed.lossSeries.length) {
        histories.default = parsed;
        return { modelIds: ["default"], histories };
      }
    }

    // Model-keyed map: { mobilenetv2: [...epoch records] | {...history dict} }
    Object.entries(raw).forEach(([key, val]) => {
      if (!val || typeof val !== "object") return;
      const parsed = extractSingleHistory(val);
      if (parsed.accuracySeries.length || parsed.lossSeries.length) {
        histories[key] = parsed;
      }
    });

    return { modelIds: Object.keys(histories), histories };
  }

  function describeCvProtocol(metricsPayload) {
    // A1 metrics.json declares cv_folds/random_state; /api/metrics keeps them under "extra",
    // so read both places. The label is built from the data rather than hardcoded.
    const extra = (metricsPayload && metricsPayload.extra) || {};
    const folds = toFiniteNumber((metricsPayload && metricsPayload.cv_folds) ?? extra.cv_folds);
    const seed = toFiniteNumber((metricsPayload && metricsPayload.random_state) ?? extra.random_state);
    if (folds === null) return "Cross-Validation";
    return `${folds}-fold cross-validation${seed !== null ? `, seed ${seed}` : ""}`;
  }

  function summarizeTuningParameters(params) {
    if (!params || typeof params !== "object") return "";
    return Object.entries(params)
      .map(([key, value]) => `${String(key).replace(/^[a-z]+__/, "")}=${value}`)
      .join(" · ");
  }

  function isCandidateRecordList(value) {
    return (
      Array.isArray(value) &&
      value.length > 0 &&
      value.every(
        (record) =>
          record &&
          typeof record === "object" &&
          (Object.prototype.hasOwnProperty.call(record, "mean_cv_f1_macro") ||
            Object.prototype.hasOwnProperty.call(record, "parameters"))
      )
    );
  }

  function extractComparableTuning(charts, models, metricId, metricsPayload, enabledSet) {
    const chartsData = charts || {};
    const chartTuning = chartsData.tuning_comparison || chartsData.before_after || null;
    const isEnabled = (id) => !enabledSet || enabledSet.has(id);

    const rejectedReasons = [];
    const rows = [];
    const seenPartitions = new Set();
    const seenProtocols = new Set();
    let displayPartition = null;
    let displayProtocol = null;

    if (chartTuning) {
      const topMeta = !Array.isArray(chartTuning) && typeof chartTuning === "object" ? chartTuning : {};
      let list = Array.isArray(chartTuning)
        ? chartTuning
        : Array.isArray(chartTuning.models)
        ? chartTuning.models
        : Array.isArray(chartTuning.items)
        ? chartTuning.items
        : [];

      // A3 schema: {model_id: [{parameters, mean_cv_f1_macro, std_cv_f1_macro}, ...]}.
      // These are candidate tuning runs with no matched baseline, so they are reported as
      // candidates instead of being turned into an invented before/after pair.
      if (!list.length && !Array.isArray(chartTuning)) {
        const candidateEntries = Object.entries(chartTuning).filter(([, value]) =>
          isCandidateRecordList(value)
        );
        if (candidateEntries.length) {
          if (metricId !== "f1_macro") {
            return {
              status: "candidates_unavailable",
              rows: [],
              metricId: "f1_macro",
              partitionLabel: null,
              protocolLabel: null,
              rejectedReasons: [],
              message:
                "A3 tuning records only supply mean CV macro F1. Select Macro F1 to see the candidate search results.",
            };
          }
          const candidateRows = [];
          candidateEntries.forEach(([modelId, records]) => {
            if (!isEnabled(modelId)) return;
            const info = (models || []).find((m) => m && m.id === modelId);
            records.forEach((record, index) => {
              const score = toFiniteNumber(record.mean_cv_f1_macro);
              if (score === null) return;
              candidateRows.push({
                id: `${modelId}-${index}`,
                modelId,
                modelLabel: (info && (info.name || info.id)) || modelId,
                label: summarizeTuningParameters(record.parameters) || `candidate ${index + 1}`,
                parameters: record.parameters || null,
                score,
                std: toFiniteNumber(record.std_cv_f1_macro),
              });
            });
          });
          if (!candidateRows.length) {
            return {
              status: "unavailable",
              rows: [],
              partitionLabel: null,
              protocolLabel: null,
              rejectedReasons: [],
            };
          }
          candidateRows.sort((a, b) => b.score - a.score);
          const maxCandidates = 12;
          return {
            status: "candidates",
            rows: candidateRows.slice(0, maxCandidates),
            totalCandidates: candidateRows.length,
            truncated: candidateRows.length > maxCandidates,
            metricId: "f1_macro",
            partitionLabel: "Training CV",
            protocolLabel: "mean CV macro F1 (as recorded)",
            rejectedReasons: [],
          };
        }
      }

      // A2 schema: {model_id: {metric, partition, protocol, seed, before: {...}, after: {...}}}
      if (!list.length && !Array.isArray(chartTuning)) {
        const recordEntries = Object.entries(chartTuning).filter(
          ([, value]) =>
            value &&
            typeof value === "object" &&
            !Array.isArray(value) &&
            (value.before !== undefined || value.after !== undefined || value.baseline_cv_score !== undefined)
        );
        if (recordEntries.length) {
          list = recordEntries.map(([id, record]) => {
            const info = (models || []).find((m) => m && m.id === id);
            return { id, name: (info && info.name) || id, ...record };
          });
        }
      }

      const topPartition = topMeta.partition || topMeta.split || topMeta.evaluation_partition || null;
      const topProtocol = topMeta.protocol || topMeta.cv_protocol || topMeta.basis || null;
      const topMetric = topMeta.metric || null;

      list.forEach((item) => {
        if (!item || typeof item !== "object") return;
        const mid = item.id || item.model_id;
        if (mid && !isEnabled(mid)) return;

        // before/after must be objects: A1 records also carry a boolean "tuned" flag, which
        // must never be mistaken for a tuned-score payload.
        const asObject = (value) => (value && typeof value === "object" && !Array.isArray(value) ? value : null);
        const bObj = asObject(item.before) || asObject(item.baseline);
        const aObj = asObject(item.after) || asObject(item.tuned);
        if (bObj === null && aObj === null) {
          // A1 schema: flat training-CV records (before_rmse/after_rmse, before_r2/after_r2, ...).
          const flatBefore = toFiniteNumber(item[`before_${metricId}`]);
          const flatAfter = toFiniteNumber(item[`after_${metricId}`]);
          if (flatBefore === null && flatAfter === null) return;

          // The charts carry no partition field, so the partition is only claimed when the
          // numbers are proven to be metrics.json's training-CV scores. Test scores can
          // therefore never be relabelled as cross-validation (or the reverse).
          const model = (models || []).find((m) => m && m.id === mid) || null;
          const cvBefore = model && model.baseline_cv_metrics ? toFiniteNumber(model.baseline_cv_metrics[metricId]) : null;
          const cvAfter = model && model.cv_metrics ? toFiniteNumber(model.cv_metrics[metricId]) : null;
          const closeEnough = (a, b) => a !== null && b !== null && Math.abs(a - b) <= 1e-3;
          if (!closeEnough(flatBefore, cvBefore) || !closeEnough(flatAfter, cvAfter)) {
            rejectedReasons.push(
              `${item.name || mid || "model"}: charts.json tuning values do not match the declared training-CV scores in metrics.json, so their partition cannot be verified.`
            );
            return;
          }
          const protocol = describeCvProtocol(metricsPayload);
          rows.push({ id: mid || item.name, label: item.name || mid || "Model", before: flatBefore, after: flatAfter });
          seenPartitions.add("cv");
          displayPartition = partitionDisplayLabel("Training cross-validation", "cv");
          seenProtocols.add(normalizeProtocol(protocol));
          displayProtocol = protocol;
          return;
        }

        // Check declared metric match when scalar values are paired with explicit metric key
        const bMetric = item.before_metric || (bObj && typeof bObj === "object" ? bObj.metric : null) || item.metric || topMetric;
        const aMetric = item.after_metric || (aObj && typeof aObj === "object" ? aObj.metric : null) || item.metric || topMetric;
        if (bMetric && aMetric && String(bMetric).toLowerCase() !== String(aMetric).toLowerCase()) {
          rejectedReasons.push(`${mid || "model"}: mismatched metrics (${bMetric} vs ${aMetric}).`);
          return;
        }
        if (bMetric && typeof bObj !== "object" && String(bMetric).toLowerCase() !== metricId.toLowerCase()) {
          // Scalar entry is for a different metric than currently selected
          return;
        }

        // Check declared partition match (e.g., never compare CV vs Test!)
        const rawBPart = item.before_partition || item.before_split || (bObj && typeof bObj === "object" ? bObj.partition || bObj.split : null) || item.partition || item.split || topPartition;
        const rawAPart = item.after_partition || item.after_split || (aObj && typeof aObj === "object" ? aObj.partition || aObj.split : null) || item.partition || item.split || topPartition;
        const bPart = normalizePartition(rawBPart);
        const aPart = normalizePartition(rawAPart);
        if (bPart && aPart && bPart !== aPart) {
          rejectedReasons.push(`${mid || "model"}: mismatched partitions (${partitionDisplayLabel(rawBPart, bPart)} vs ${partitionDisplayLabel(rawAPart, aPart)}).`);
          return;
        }
        if ((bPart && !aPart) || (!bPart && aPart)) {
          rejectedReasons.push(`${mid || "model"}: partition is declared for only one side of the tuning comparison.`);
          return;
        }

        // Check declared protocol match (e.g., 5-fold CV vs 3-fold CV or single split)
        const rawBProto = item.before_protocol || (bObj && typeof bObj === "object" ? bObj.protocol || bObj.cv_protocol : null) || item.protocol || item.cv_protocol || topProtocol;
        const rawAProto = item.after_protocol || (aObj && typeof aObj === "object" ? aObj.protocol || aObj.cv_protocol : null) || item.protocol || item.cv_protocol || topProtocol;
        const bProto = normalizeProtocol(rawBProto);
        const aProto = normalizeProtocol(rawAProto);
        if (bProto && aProto && bProto !== aProto) {
          rejectedReasons.push(`${mid || "model"}: mismatched CV/validation protocols (${rawBProto} vs ${rawAProto}).`);
          return;
        }
        if ((bProto && !aProto) || (!bProto && aProto)) {
          rejectedReasons.push(`${mid || "model"}: evaluation protocol is declared for only one side.`);
          return;
        }

        const beforeVal = typeof bObj === "object" && bObj !== null ? toFiniteNumber(bObj[metricId] ?? bObj.value) : toFiniteNumber(bObj);
        const afterVal = typeof aObj === "object" && aObj !== null ? toFiniteNumber(aObj[metricId] ?? aObj.value) : toFiniteNumber(aObj);
        if (beforeVal === null && afterVal === null) return;

        rows.push({
          id: mid || item.name,
          label: item.name || mid || "Model",
          before: beforeVal,
          after: afterVal,
        });
        if (bPart) {
          seenPartitions.add(bPart);
          displayPartition = partitionDisplayLabel(rawBPart, bPart);
        }
        if (bProto) {
          seenProtocols.add(bProto);
          displayProtocol = String(rawBProto).trim();
        }
      });

      if (rows.length) {
        if (seenPartitions.size > 1 || seenProtocols.size > 1) {
          return {
            status: "incompatible",
            rows: [],
            partitionLabel: null,
            protocolLabel: null,
            rejectedReasons: ["Tuning entries span inconsistent partitions or protocols and cannot be plotted on the same baseline."],
          };
        }
        return {
          status: "comparable",
          rows,
          partitionKey: seenPartitions.size === 1 ? [...seenPartitions][0] : null,
          partitionLabel: displayPartition || "Declared partition",
          protocolLabel: displayProtocol || "Matching protocol",
          rejectedReasons,
        };
      }
      if (rejectedReasons.length) {
        return {
          status: "incompatible",
          rows: [],
          partitionLabel: null,
          protocolLabel: null,
          rejectedReasons,
        };
      }
    }

    // Inline fallback inside metrics.json:
    // ONLY plot when both sides explicitly declare matching partition AND protocol (or dedicated CV-vs-CV pairs).
    const testPart = normalizePartition((metricsPayload && metricsPayload.partition) || "test");
    const testProto = normalizeProtocol(metricsPayload && metricsPayload.protocol);

    (models || []).forEach((m) => {
      if (!m || !isEnabled(m.id)) return;

      // Preferred safe inline pair: baseline_cv_metrics vs tuned_cv_metrics
      const afterCv = m.tuned_cv_metrics || m.cv_metrics;
      if (m.baseline_cv_metrics && afterCv) {
        const bv = toFiniteNumber(m.baseline_cv_metrics[metricId]);
        const av = toFiniteNumber(afterCv[metricId]);
        if (bv !== null || av !== null) {
          rows.push({ id: m.id, label: m.name || m.id, before: bv, after: av });
          seenPartitions.add("cv");
          displayPartition = "Cross-Validation";
          const proto = m.cv_protocol || (metricsPayload && metricsPayload.protocol) || "Matching CV";
          seenProtocols.add(normalizeProtocol(proto));
          displayProtocol = String(proto);
        }
        return;
      }

      // Legacy inline pair: baseline_metrics/before_tuning vs metrics/after_tuning
      const beforeDict = m.baseline_metrics || m.before_tuning || null;
      if (!beforeDict) return;
      const bv = toFiniteNumber(beforeDict[metricId]);
      const av = toFiniteNumber((m.after_tuning || m.metrics || {})[metricId]);
      if (bv === null && av === null) return;

      const rawBPart = m.baseline_partition || beforeDict.partition || beforeDict.split || null;
      const rawAPart = m.after_partition || (m.after_tuning && (m.after_tuning.partition || m.after_tuning.split)) || m.metrics_partition || (metricsPayload && metricsPayload.partition) || "test";
      const bPart = normalizePartition(rawBPart);
      const aPart = normalizePartition(rawAPart) || testPart;

      const rawBProto = m.baseline_protocol || beforeDict.protocol || beforeDict.cv_protocol || null;
      const rawAProto = m.after_protocol || (m.after_tuning && (m.after_tuning.protocol || m.after_tuning.cv_protocol)) || m.protocol || (metricsPayload && metricsPayload.protocol) || null;
      const bProto = normalizeProtocol(rawBProto);
      const aProto = normalizeProtocol(rawAProto) || testProto;

      if (!bPart || bPart !== aPart) {
        rejectedReasons.push(
          `${m.name || m.id}: baseline partition (${rawBPart || "unspecified"}) does not match tuned partition (${rawAPart || "held-out test"}). Baseline CV/validation scores are not plotted against test scores.`
        );
        return;
      }
      if (bProto && aProto && bProto !== aProto) {
        rejectedReasons.push(
          `${m.name || m.id}: mismatched protocols (${rawBProto} vs ${rawAProto}).`
        );
        return;
      }

      rows.push({ id: m.id, label: m.name || m.id, before: bv, after: av });
      seenPartitions.add(bPart);
      displayPartition = partitionDisplayLabel(rawBPart, bPart);
      if (bProto) {
        seenProtocols.add(bProto);
        displayProtocol = String(rawBProto).trim();
      }
    });

    if (rows.length) {
      return {
        status: "comparable",
        rows,
        partitionKey: seenPartitions.size === 1 ? [...seenPartitions][0] : null,
        partitionLabel: displayPartition || "Matching partition",
        protocolLabel: displayProtocol || "Matching protocol",
        rejectedReasons,
      };
    }
    if (rejectedReasons.length) {
      return {
        status: "incompatible",
        rows: [],
        partitionLabel: null,
        protocolLabel: null,
        rejectedReasons,
      };
    }
    return {
      status: "unavailable",
      rows: [],
      partitionLabel: null,
      protocolLabel: null,
      rejectedReasons: [],
    };
  }

  function sortLeaderboardModels(models, metricId, higherIsBetter) {
    const sorted = [...(models || [])].sort((a, b) => {
      const av = toFiniteNumber(a && a.metrics ? a.metrics[metricId] : null);
      const bv = toFiniteNumber(b && b.metrics ? b.metrics[metricId] : null);
      if (av === null && bv === null) return 0;
      if (av === null) return 1;
      if (bv === null) return -1;
      return higherIsBetter ? bv - av : av - bv;
    });
    let nextRank = 1;
    return sorted.map((m) => {
      const val = toFiniteNumber(m && m.metrics ? m.metrics[metricId] : null);
      return {
        model: m,
        value: val,
        rank: val === null ? null : nextRank++,
      };
    });
  }

  if (typeof window !== "undefined") {
    window.MLStudioAdapters = {
      toFiniteNumber,
      normalizePartition,
      normalizeLearningCurves,
      extractComparableTuning,
      sortLeaderboardModels,
    };
  }

  if (typeof document === "undefined") {
    return;
  }

  // -------------------------------------------------------------------------
  // Comparison Studio UI controller
  // -------------------------------------------------------------------------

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
    const partitionBadge = document.getElementById("compPartitionBadge");

    const barWrap = document.getElementById("compBarWrap");
    const barEmpty = document.getElementById("compBarEmpty");
    const tuningWrap = document.getElementById("compTuningWrap");
    const tuningEmpty = document.getElementById("compTuningEmpty");
    const tuningNote = document.getElementById("compTuningNote");
    const tuningProtocolBadge = document.getElementById("compTuningProtocolBadge");
    const tuningTitle = document.getElementById("compTuningTitle");
    const tuningSub = document.getElementById("compTuningSub");

    const regDiag = document.getElementById("compRegDiag");
    const regDiagSelect = document.getElementById("regDiagModelSelect");
    const avpWrap = document.getElementById("compAvpWrap");
    const avpEmpty = document.getElementById("compAvpEmpty");
    const resWrap = document.getElementById("compResWrap");
    const resEmpty = document.getElementById("compResEmpty");

    const cmDiag = document.getElementById("compCmDiag");
    const cmGrid = document.getElementById("compCmGrid");
    const cmEmpty = document.getElementById("compCmEmpty");

    const learningModelSelect = document.getElementById("learningModelSelect");
    const learningGrid = document.getElementById("compLearningGrid");
    const learningAccPanel = document.getElementById("compLearningAccPanel");
    const learningLossPanel = document.getElementById("compLearningLossPanel");
    const learningAccTitle = document.getElementById("compLearningAccTitle");
    const learningLossTitle = document.getElementById("compLearningLossTitle");
    const learningSub = document.getElementById("compLearningSub");
    const learningEmpty = document.getElementById("compLearningEmpty");
    const learningSection = document.getElementById("compLearningSection");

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

    function renderMetricsAndCharts() {
      const spec = taskSpec();
      const metric = activeMetricSpec();
      const ready = Boolean(metricsPayload && metricsPayload.ready && Array.isArray(metricsPayload.models) && metricsPayload.models.length);
      const declaredPart = metricsPayload && metricsPayload.partition ? partitionDisplayLabel(metricsPayload.partition, normalizePartition(metricsPayload.partition)) : "Held-out Test";

      bestScoreLabel.textContent = `${declaredPart} ${metric.label} (Selected Best)`;
      document.getElementById("compBarTitle").textContent = `${spec.short_title} — ${metric.label}`;
      document.getElementById("compBarSub").textContent = `${declaredPart} evaluation. ${
        metric.higher_is_better
          ? "Higher values indicate stronger performance."
          : "Lower values indicate smaller error."
      } Missing values stay blank.`;
      partitionBadge.textContent = declaredPart;

      if (!ready) {
        bestModelEl.textContent = "—";
        bestScoreEl.textContent = "—";
        testCountEl.textContent = "—";
        basisEl.textContent = "Not ready";
        sourceBadge.textContent = `Awaiting ${spec.metrics_path}`;
        tuningProtocolBadge.className = "badge badge-neutral";
        tuningProtocolBadge.textContent = "Protocol: —";
        tuningNote.classList.add("hidden");
        destroy("compBarChart");
        destroy("compTuningChart");
        toggleVis(false, barWrap, barEmpty, {
          title: `No ${spec.short_title} metrics yet`,
          message: `Waiting for track ${spec.track} to generate ${spec.metrics_path}. No placeholder scores are displayed.`,
        });
        toggleVis(false, tuningWrap, tuningEmpty, {
          title: "No tuning comparison supplied",
          message: `Will render automatically once matching before/after tuning scores are included by track ${spec.track}.`,
        });
        lbHead.innerHTML = `<th>Rank</th><th>Model</th>${spec.metric_options.map((m) => `<th>${escapeHtml(m.label)}</th>`).join("")}`;
        lbBody.innerHTML = `<tr><td colspan="${spec.metric_options.length + 2}" class="text-muted" style="text-align:center; padding:28px;">Artifact <code>${escapeHtml(spec.metrics_path)}</code> is not yet available.</td></tr>`;
        return;
      }

      const allModels = metricsPayload.models;
      const visibleModels = allModels.filter((m) => enabledModels.has(m.id));
      sourceBadge.textContent = `Source: ${metricsPayload.source || spec.metrics_path}`;
      testCountEl.textContent = metricsPayload.test_count ?? "—";
      basisEl.textContent = metricsPayload.selection_basis || "Training CV / Validation";

      // Authoritative best_model_id from metrics.json (selected on training CV/validation — never re-picked from test!)
      const bestObj = allModels.find((m) => m.id === metricsPayload.best_model_id);
      bestModelEl.textContent = bestObj ? bestObj.name || bestObj.id : metricsPayload.best_model_id || "—";
      const bestVal = bestObj && bestObj.metrics ? toFiniteNumber(bestObj.metrics[metric.id]) : null;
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
                label: `${declaredPart} ${metric.label}`,
                data: visibleModels.map((m) => (m.metrics ? toFiniteNumber(m.metrics[metric.id]) : null)),
                backgroundColor: visibleModels.map((m) => {
                  const idx = spec.models.findIndex((s) => s.id === m.id);
                  return PALETTE[(idx >= 0 ? idx : 0) % PALETTE.length];
                }),
                borderRadius: 10,
                maxBarThickness: 56,
              },
            ],
          },
          options: baseOptions({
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
                  label: (ctx) => `${declaredPart} ${metric.label}: ${formatMetric(ctx.raw, metric.format)}`,
                },
              },
            },
          }),
        }));
      }

      // Tuning results. Before/after pairs are plotted only when metric, partition and
      // protocol all match; A3 candidate searches are plotted as candidates instead of an
      // invented baseline, and training-CV charts are labelled so they never read as test.
      const chartsData = chartsPayload && chartsPayload.ready ? chartsPayload.charts : {};
      const tuning = extractComparableTuning(chartsData, allModels, metric.id, metricsPayload, enabledModels);
      const scopeSuffix =
        tuning.partitionKey && tuning.partitionKey !== "test"
          ? " These are training-partition tuning scores, not held-out test results."
          : "";
      const barScale = (t) => ({
        x: { grid: { display: false }, ticks: { color: t.tick, maxRotation: 25 } },
        y: {
          beginAtZero: true,
          grid: { color: t.grid },
          ticks: {
            color: t.tick,
            callback: (v) => (metric.format === "percent" ? `${(v * 100).toFixed(0)}%` : v),
          },
        },
      });

      if (tuning.status === "comparable" && tuning.rows.length) {
        tuningTitle.textContent = `Before / After Tuning (${metric.label})`;
        tuningProtocolBadge.className = "badge badge-teal";
        tuningProtocolBadge.textContent = `${tuning.partitionLabel} · ${tuning.protocolLabel}`;
        tuningSub.textContent = `Matched comparison (${metric.label}) evaluated on ${tuning.partitionLabel} under ${tuning.protocolLabel}.${scopeSuffix}`;
        if (tuning.rejectedReasons.length) {
          tuningNote.classList.remove("hidden");
          renderCallout(tuningNote, {
            tone: "warn",
            title: "Some entries excluded for comparability",
            message: tuning.rejectedReasons.join(" "),
          });
        } else {
          tuningNote.classList.add("hidden");
        }
        toggleVis(true, tuningWrap, tuningEmpty);
        mount("compTuningChart", "compTuningCanvas", (t) => ({
          type: "bar",
          data: {
            labels: tuning.rows.map((r) => r.label),
            datasets: [
              { label: `Before Tuning (${tuning.partitionLabel})`, data: tuning.rows.map((r) => r.before), backgroundColor: "rgba(139,108,255,0.55)", borderColor: t.violet, borderWidth: 1, borderRadius: 8 },
              { label: `After Tuning (${tuning.partitionLabel})`, data: tuning.rows.map((r) => r.after), backgroundColor: "rgba(20,216,206,0.78)", borderColor: t.teal, borderWidth: 1, borderRadius: 8 },
            ],
          },
          options: baseOptions({
            scales: barScale(t),
            plugins: {
              tooltip: {
                callbacks: {
                  label: (ctx) => `${ctx.dataset.label}: ${formatMetric(ctx.raw, metric.format)}`,
                },
              },
            },
          }),
        }));
      } else if (tuning.status === "candidates" && tuning.rows.length) {
        const candidateMetric = (spec.metric_options || []).find((m) => m.id === tuning.metricId) || metric;
        tuningTitle.textContent = "Tuning Candidates (Training CV)";
        tuningProtocolBadge.className = "badge badge-teal";
        tuningProtocolBadge.textContent = `${tuning.partitionLabel} · ${tuning.protocolLabel}`;
        tuningSub.textContent = `Candidate configurations recorded by track ${spec.track}, ranked by mean cross-validation macro F1. Only ${tuning.totalCandidates} candidate result(s) are supplied${
          tuning.truncated ? `; the top ${tuning.rows.length} are shown` : ""
        }. No matched baseline was supplied, so no before/after comparison is drawn.${scopeSuffix}`;
        tuningNote.classList.add("hidden");
        toggleVis(true, tuningWrap, tuningEmpty);
        mount("compTuningChart", "compTuningCanvas", (t) => ({
          type: "bar",
          data: {
            labels: tuning.rows.map((r) => `${r.modelLabel} · ${r.label}`),
            datasets: [
              {
                label: "Mean CV macro F1",
                data: tuning.rows.map((r) => r.score),
                backgroundColor: tuning.rows.map((r) => {
                  const idx = spec.models.findIndex((s) => s.id === r.modelId);
                  return PALETTE[(idx >= 0 ? idx : 0) % PALETTE.length];
                }),
                borderRadius: 8,
                maxBarThickness: 26,
              },
            ],
          },
          options: {
            ...baseOptions({
              scales: {
                x: {
                  beginAtZero: true,
                  grid: { color: t.grid },
                  ticks: {
                    color: t.tick,
                    callback: (v) =>
                      candidateMetric.format === "percent" ? `${(v * 100).toFixed(0)}%` : v,
                  },
                },
                y: { grid: { display: false }, ticks: { color: t.tick, font: { size: 10 } } },
              },
              plugins: {
                legend: { display: false },
                tooltip: {
                  callbacks: {
                    label: (ctx) => {
                      const row = tuning.rows[ctx.dataIndex];
                      const std = row && row.std !== null ? ` ± ${row.std.toFixed(4)}` : "";
                      return `${candidateMetric.label}: ${formatMetric(ctx.raw, candidateMetric.format)}${std}`;
                    },
                    afterLabel: (ctx) => {
                      const row = tuning.rows[ctx.dataIndex];
                      return row ? `${row.modelLabel} · ${row.label}` : "";
                    },
                  },
                },
              },
            }),
            // Horizontal bars keep long candidate parameter labels readable.
            indexAxis: "y",
          },
        }));
      } else if (tuning.status === "candidates_unavailable") {
        destroy("compTuningChart");
        tuningTitle.textContent = "Tuning Candidates (Training CV)";
        tuningProtocolBadge.className = "badge badge-amber";
        tuningProtocolBadge.textContent = "Metric not supplied";
        tuningSub.textContent = "A3 tuning records only carry mean CV macro F1, so no other metric can be compared.";
        tuningNote.classList.add("hidden");
        toggleVis(false, tuningWrap, tuningEmpty, {
          title: "No comparable tuning metric",
          message: tuning.message || "A3 tuning records only supply mean CV macro F1.",
        });
      } else if (tuning.status === "incompatible") {
        destroy("compTuningChart");
        tuningTitle.textContent = "Before / After Tuning";
        tuningProtocolBadge.className = "badge badge-amber";
        tuningProtocolBadge.textContent = "Mismatch Guard Active";
        tuningSub.textContent = "Chart suppressed to avoid comparing incompatible metrics, partitions, or protocols.";
        tuningNote.classList.add("hidden");
        toggleVis(false, tuningWrap, tuningEmpty, {
          title: "Incompatible tuning comparison suppressed",
          message: tuning.rejectedReasons.join(" "),
        });
      } else {
        destroy("compTuningChart");
        tuningTitle.textContent = "Before / After Tuning";
        tuningProtocolBadge.className = "badge badge-neutral";
        tuningProtocolBadge.textContent = "Protocol: —";
        tuningSub.textContent = "Compares baseline vs. tuned only when metric, partition, and CV/validation protocol match.";
        tuningNote.classList.add("hidden");
        toggleVis(false, tuningWrap, tuningEmpty, {
          title: "Before/after tuning not supplied",
          message: `Current ${spec.track} artifacts do not include matched baseline vs. tuned ${metric.label} scores.`,
        });
      }

      // Leaderboard table sorted by selected metric; nulls NEVER ranked as 0!
      const ranked = sortLeaderboardModels(allModels, metric.id, metric.higher_is_better);
      lbHead.innerHTML = `<th>Rank</th><th>Model</th><th>ID</th>${spec.metric_options.map((m) => `<th>${escapeHtml(m.label)}</th>`).join("")}`;
      lbBody.innerHTML = ranked
        .map(({ model: m, rank }) => {
          const isBest = m.id === metricsPayload.best_model_id;
          const cells = spec.metric_options
            .map((mo) => `<td class="num">${formatMetric(m.metrics ? m.metrics[mo.id] : null, mo.format)}</td>`)
            .join("");
          return `<tr class="${isBest ? "is-best" : ""}">
            <td class="num">${rank === null ? "—" : `#${rank}`}</td>
            <td><strong>${escapeHtml(m.name || m.id)}</strong> ${isBest ? '<span class="badge badge-emerald" title="Preserved best_model_id selected via training CV/validation">Best (CV/Val)</span>' : ""}</td>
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
          .map((d) => ({ x: toFiniteNumber(d.actual ?? d.y_true), y: toFiniteNumber(d.predicted ?? d.y_pred) }))
          .filter((p) => p.x !== null && p.y !== null);
      } else if (rawAvp && Array.isArray(rawAvp.actual) && Array.isArray(rawAvp.predicted)) {
        pts = rawAvp.actual
          .map((a, i) => ({ x: toFiniteNumber(a), y: toFiniteNumber(rawAvp.predicted[i]) }))
          .filter((p) => p.x !== null && p.y !== null);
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
          .map((d) => ({ x: toFiniteNumber(d.predicted ?? d.y_pred), y: toFiniteNumber(d.residual ?? d.error) }))
          .filter((p) => p.x !== null && p.y !== null);
      } else if (rawRes && Array.isArray(rawRes.predicted) && Array.isArray(rawRes.residuals)) {
        resPts = rawRes.predicted
          .map((pv, i) => ({ x: toFiniteNumber(pv), y: toFiniteNumber(rawRes.residuals[i]) }))
          .filter((p) => p.x !== null && p.y !== null);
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
      const parsed = normalizeLearningCurves(charts);
      if (!parsed.modelIds.length) {
        learningModelSelect.classList.add("hidden");
        learningModelSelect.innerHTML = "";
        destroy("compLearningAccChart");
        destroy("compLearningLossChart");
        learningGrid.classList.add("hidden");
        // A1/A2 supply no epoch history: hide the section instead of showing an empty card.
        learningEmpty.classList.add("hidden");
        learningSection.classList.add("hidden");
        return;
      }

      learningSection.classList.remove("hidden");

      const showSelector = parsed.modelIds.length > 1;
      learningModelSelect.classList.toggle("hidden", !showSelector);
      if (!parsed.modelIds.includes(learningModelSelect.value)) {
        learningModelSelect.innerHTML = parsed.modelIds
          .map((id) => {
            const info = taskSpec().models.find((m) => m.id === id);
            const label = info ? `${info.name} (${id})` : id;
            return `<option value="${escapeHtml(id)}">${escapeHtml(label)}</option>`;
          })
          .join("");
      }

      const chosenId = learningModelSelect.value || parsed.modelIds[0];
      const history = parsed.histories[chosenId];
      learningEmpty.classList.add("hidden");
      learningGrid.classList.remove("hidden");
      learningSub.textContent =
        chosenId === "default"
          ? "Accuracy/score and loss rendered on separate scales. Missing values are never fabricated."
          : `Showing recorded history for '${chosenId}' with separate accuracy/score and loss scales.`;

      const hasAcc = history.accuracySeries.length > 0;
      const hasLoss = history.lossSeries.length > 0;
      learningAccPanel.classList.toggle("hidden", !hasAcc);
      learningLossPanel.classList.toggle("hidden", !hasLoss);
      learningGrid.style.gridTemplateColumns = hasAcc && hasLoss ? "" : "1fr";

      if (hasAcc) {
        learningAccTitle.textContent = history.accuracyLabel;
        mount("compLearningAccChart", "compLearningAccCanvas", (t) => ({
          type: "line",
          data: {
            labels: history.labels,
            datasets: history.accuracySeries.map((s, idx) => ({
              label: s.label,
              data: s.data,
              borderColor: PALETTE[idx % PALETTE.length],
              backgroundColor: PALETTE[idx % PALETTE.length],
              spanGaps: false,
              tension: 0.25,
              pointRadius: 3.5,
            })),
          },
          options: baseOptions({
            plugins: { zoom: zoomPluginConfig("x") },
            scales: {
              x: { title: { display: true, text: history.xLabel, color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
              y: { title: { display: true, text: history.accuracyLabel, color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
            },
          }),
        }));
      } else {
        destroy("compLearningAccChart");
      }

      if (hasLoss) {
        learningLossTitle.textContent = history.lossLabel;
        mount("compLearningLossChart", "compLearningLossCanvas", (t) => ({
          type: "line",
          data: {
            labels: history.labels,
            datasets: history.lossSeries.map((s, idx) => ({
              label: s.label,
              data: s.data,
              borderColor: PALETTE[(idx + 2) % PALETTE.length],
              backgroundColor: PALETTE[(idx + 2) % PALETTE.length],
              spanGaps: false,
              tension: 0.25,
              pointRadius: 3.5,
            })),
          },
          options: baseOptions({
            plugins: { zoom: zoomPluginConfig("x") },
            scales: {
              x: { title: { display: true, text: history.xLabel, color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
              y: { beginAtZero: true, title: { display: true, text: history.lossLabel, color: t.tick }, grid: { color: t.grid }, ticks: { color: t.tick } },
            },
          }),
        }));
      } else {
        destroy("compLearningLossChart");
      }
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
          title: `Loaded verified ${spec.dataset_name} evaluation artifacts`,
          message: `Showing measured results from ${spec.metrics_path}${chartsPayload && chartsPayload.ready ? ` and ${spec.charts_path}` : ""}.`,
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
    learningModelSelect.addEventListener("change", () => {
      const charts = chartsPayload && chartsPayload.ready ? chartsPayload.charts : {};
      renderLearningCurves(charts);
    });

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
