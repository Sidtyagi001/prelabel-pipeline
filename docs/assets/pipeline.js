/*
 * Browser port of the Python evaluation core in src/metrics.py and
 * src/segmentation.py.
 *
 * Shape matching, outcome classification (accepted / edited / relabeled /
 * rejected / added), timing aggregation, and semantic metric aggregation follow
 * the installed Python implementation. Pairwise shape IoUs (rectangle exact
 * area, polygon/mask Pillow rasterization) are precomputed by the real Python
 * engine and loaded from demo-data.js so browser results match the CLI exactly.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.PrelabelPipeline = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const SUPPORTED_SHAPE_TYPES = new Set(["rectangle", "polygon", "mask"]);
  const DEFAULT_IOU_THRESHOLD = 0.5;
  const DEFAULT_ACCEPT_IOU_THRESHOLD = 0.9;

  function round(value, digits) {
    if (value === null || value === undefined || !Number.isFinite(value)) return null;
    const factor = Math.pow(10, digits);
    const scaled = Math.abs(value) * factor;
    const lower = Math.floor(scaled);
    const upper = Math.ceil(scaled);
    let roundedAbs;
    if (scaled === (lower + upper) / 2) {
      // Match Python's round(): ties go to the nearest even digit.
      roundedAbs = lower % 2 === 0 ? lower : upper;
    } else {
      roundedAbs = Math.round(scaled);
    }
    const rounded = (value < 0 ? -roundedAbs : roundedAbs) / factor;
    return Object.is(rounded, -0) ? 0 : rounded;
  }

  function round4(value) {
    return round(value, 4);
  }

  function round2(value) {
    return round(value, 2);
  }

  function isEvaluableShape(shape) {
    if (!shape || !SUPPORTED_SHAPE_TYPES.has(shape.shape_type)) return false;
    const pts = Array.isArray(shape.points) ? shape.points : [];
    if (shape.shape_type === "rectangle") return pts.length >= 2;
    if (shape.shape_type === "polygon") return pts.length >= 3;
    if (shape.shape_type === "mask") return pts.length === 2;
    return false;
  }

  function filterSupportedShapes(shapes, sourceLabel, imageName, warnings) {
    const valid = [];
    shapes.forEach((shape, idx) => {
      const stype = shape && shape.shape_type;
      const pts = Array.isArray(shape && shape.points) ? shape.points : [];
      if (!SUPPORTED_SHAPE_TYPES.has(stype)) {
        warnings.push(
          `${imageName} (${sourceLabel}): skipped shape[${idx}] with unsupported shape_type '${stype}'.`
        );
        return;
      }
      if (stype === "rectangle" && pts.length < 2) {
        warnings.push(
          `${imageName} (${sourceLabel}): skipped rectangle shape[${idx}] with fewer than 2 points.`
        );
        return;
      }
      if (stype === "polygon" && pts.length < 3) {
        warnings.push(
          `${imageName} (${sourceLabel}): skipped polygon shape[${idx}] with fewer than 3 points.`
        );
        return;
      }
      if (stype === "mask" && pts.length !== 2) {
        warnings.push(
          `${imageName} (${sourceLabel}): skipped mask shape[${idx}] with ${pts.length} points (expected 2).`
        );
        return;
      }
      valid.push({ shape, originalIndex: idx });
    });
    return valid;
  }

  function greedyMatch(aiShapes, humanShapes, aiIndices, humanIndices, sameLabel, iouThreshold, pairIous) {
    const candidates = [];
    for (const aiIdx of aiIndices) {
      const aiEntry = aiShapes[aiIdx];
      for (const huIdx of humanIndices) {
        const huEntry = humanShapes[huIdx];
        const labelsEqual = aiEntry.shape.label === huEntry.shape.label;
        if (sameLabel !== labelsEqual) continue;
        const raw = pairIous[aiEntry.originalIndex][huEntry.originalIndex];
        if (raw === null || raw === undefined) continue;
        const iou = Number(raw);
        if (iou >= iouThreshold) {
          candidates.push({ iou, aiIdx, huIdx });
        }
      }
    }
    candidates.sort((a, b) => b.iou - a.iou);
    const matches = [];
    for (const candidate of candidates) {
      if (aiIndices.has(candidate.aiIdx) && humanIndices.has(candidate.huIdx)) {
        matches.push(candidate);
        aiIndices.delete(candidate.aiIdx);
        humanIndices.delete(candidate.huIdx);
      }
    }
    return matches;
  }

  function evaluateImage(entry, iouThreshold, acceptThreshold) {
    const imageName = entry.name;
    const warnings = [];
    const aiShapes = filterSupportedShapes(entry.ai_shapes, "ai", imageName, warnings);
    const humanShapes = filterSupportedShapes(entry.human_shapes, "human", imageName, warnings);

    const unmatchedAi = new Set(aiShapes.map((_, idx) => idx));
    const unmatchedHuman = new Set(humanShapes.map((_, idx) => idx));

    const sameLabelMatches = greedyMatch(
      aiShapes,
      humanShapes,
      unmatchedAi,
      unmatchedHuman,
      true,
      iouThreshold,
      entry.pair_ious
    );
    const relabelMatches = greedyMatch(
      aiShapes,
      humanShapes,
      unmatchedAi,
      unmatchedHuman,
      false,
      iouThreshold,
      entry.pair_ious
    );

    let accepted = 0;
    let edited = 0;
    const shapeDetails = [];
    const sameLabelIous = [];

    for (const match of sameLabelMatches) {
      const outcome = match.iou >= acceptThreshold ? "accepted" : "edited";
      if (outcome === "accepted") accepted += 1;
      else edited += 1;
      sameLabelIous.push(match.iou);
      shapeDetails.push({
        outcome,
        ai_label: aiShapes[match.aiIdx].shape.label,
        human_label: humanShapes[match.huIdx].shape.label,
        shape_type: humanShapes[match.huIdx].shape.shape_type,
        iou: round4(match.iou),
        _ai_index: aiShapes[match.aiIdx].originalIndex,
        _human_index: humanShapes[match.huIdx].originalIndex,
      });
    }

    for (const match of relabelMatches) {
      shapeDetails.push({
        outcome: "relabeled",
        ai_label: aiShapes[match.aiIdx].shape.label,
        human_label: humanShapes[match.huIdx].shape.label,
        shape_type: humanShapes[match.huIdx].shape.shape_type,
        iou: round4(match.iou),
        _ai_index: aiShapes[match.aiIdx].originalIndex,
        _human_index: humanShapes[match.huIdx].originalIndex,
      });
    }

    for (const aiIdx of Array.from(unmatchedAi).sort((a, b) => a - b)) {
      shapeDetails.push({
        outcome: "rejected",
        ai_label: aiShapes[aiIdx].shape.label,
        human_label: null,
        shape_type: aiShapes[aiIdx].shape.shape_type,
        iou: 0.0,
        _ai_index: aiShapes[aiIdx].originalIndex,
        _human_index: null,
      });
    }

    for (const huIdx of Array.from(unmatchedHuman).sort((a, b) => a - b)) {
      shapeDetails.push({
        outcome: "added",
        ai_label: null,
        human_label: humanShapes[huIdx].shape.label,
        shape_type: humanShapes[huIdx].shape.shape_type,
        iou: 0.0,
        _ai_index: null,
        _human_index: humanShapes[huIdx].originalIndex,
      });
    }

    const totalAi = aiShapes.length;
    const totalHuman = humanShapes.length;
    const relabeled = relabelMatches.length;
    const rejected = unmatchedAi.size;
    const added = unmatchedHuman.size;

    const acceptanceRate = totalAi > 0 ? accepted / totalAi : null;
    const matchRate = totalAi > 0 ? (accepted + edited) / totalAi : null;
    const meanIou = sameLabelIous.length
      ? sameLabelIous.reduce((sum, value) => sum + value, 0) / sameLabelIous.length
      : null;

    const baselineSec =
      entry.baseline_sec === null || entry.baseline_sec === undefined
        ? null
        : Number(entry.baseline_sec);
    const correctedSec =
      entry.corrected_sec === null || entry.corrected_sec === undefined
        ? null
        : Number(entry.corrected_sec);

    let timeSavedSec = null;
    let timeSavedPct = null;
    if (baselineSec !== null && correctedSec !== null) {
      timeSavedSec = baselineSec - correctedSec;
      if (baselineSec > 0) {
        timeSavedPct = (timeSavedSec / baselineSec) * 100.0;
      } else {
        warnings.push(
          `${imageName}: manual baseline time is <= 0s (${baselineSec}); skipping percentage saved.`
        );
      }
    }

    const publicShapes = shapeDetails.map((row) => {
      const clean = { ...row };
      delete clean._ai_index;
      delete clean._human_index;
      return clean;
    });

    return {
      image: imageName,
      total_ai_shapes: totalAi,
      total_human_shapes: totalHuman,
      accepted,
      edited,
      relabeled,
      rejected,
      added,
      acceptance_rate: acceptanceRate === null ? null : round4(acceptanceRate),
      match_rate: matchRate === null ? null : round4(matchRate),
      mean_iou: meanIou === null ? null : round4(meanIou),
      baseline_sec: baselineSec === null ? null : round2(baselineSec),
      corrected_sec: correctedSec === null ? null : round2(correctedSec),
      time_saved_sec: timeSavedSec === null ? null : round2(timeSavedSec),
      time_saved_pct: timeSavedPct === null ? null : round2(timeSavedPct),
      shapes: publicShapes,
      _shape_details: shapeDetails,
      _warnings: warnings,
    };
  }

  function aggregateSemanticMetrics(blocks) {
    let pixelsTotal = 0;
    let pixelsCorrect = 0;
    const classStats = new Map();

    for (const block of blocks) {
      if (!block) continue;
      pixelsTotal += Number(block.pixels_total || 0);
      pixelsCorrect += Number(block.pixels_correct || 0);
      for (const row of block.per_class || []) {
        const label = row.label;
        if (!classStats.has(label)) {
          classStats.set(label, { intersection: 0, union: 0, gt_pixels: 0, pred_pixels: 0 });
        }
        const entry = classStats.get(label);
        entry.intersection += Number(row.intersection || 0);
        entry.union += Number(row.union || 0);
        entry.gt_pixels += Number(row.gt_pixels || 0);
        entry.pred_pixels += Number(row.pred_pixels || 0);
      }
    }

    const perClass = [];
    for (const label of Array.from(classStats.keys()).sort()) {
      const stats = classStats.get(label);
      if (stats.union === 0) continue;
      const intersection = stats.intersection;
      const union = stats.union;
      const predPixels = stats.pred_pixels;
      const gtPixels = stats.gt_pixels;
      const iou = intersection / union;
      const diceDenom = predPixels + gtPixels;
      const dice = diceDenom > 0 ? (2.0 * intersection) / diceDenom : 0.0;
      const precision = predPixels > 0 ? intersection / predPixels : 0.0;
      const recall = gtPixels > 0 ? intersection / gtPixels : 0.0;
      perClass.push({
        label,
        iou: round4(iou),
        dice: round4(dice),
        precision: round4(precision),
        recall: round4(recall),
        intersection,
        union,
        gt_pixels: gtPixels,
        pred_pixels: predPixels,
      });
    }

    const meanIou = perClass.length
      ? perClass.reduce((sum, row) => sum + row.iou, 0) / perClass.length
      : null;
    const meanDice = perClass.length
      ? perClass.reduce((sum, row) => sum + row.dice, 0) / perClass.length
      : null;
    const totalGtPixels = perClass.reduce((sum, row) => sum + row.gt_pixels, 0);
    const frequencyWeightedIou =
      totalGtPixels > 0
        ? perClass.reduce((sum, row) => sum + row.iou * row.gt_pixels, 0) / totalGtPixels
        : null;

    return {
      images: blocks.length,
      pixel_accuracy: pixelsTotal > 0 ? round4(pixelsCorrect / pixelsTotal) : null,
      mean_iou: meanIou === null ? null : round4(meanIou),
      mean_dice: meanDice === null ? null : round4(meanDice),
      frequency_weighted_iou:
        frequencyWeightedIou === null ? null : round4(frequencyWeightedIou),
      pixels_total: pixelsTotal,
      pixels_correct: pixelsCorrect,
      per_class: perClass,
    };
  }

  function evaluateDataset(task, options) {
    const opts = options || {};
    const iouThreshold =
      opts.iou_threshold === undefined ? DEFAULT_IOU_THRESHOLD : Number(opts.iou_threshold);
    const acceptThreshold =
      opts.accept_iou_threshold === undefined
        ? DEFAULT_ACCEPT_IOU_THRESHOLD
        : Number(opts.accept_iou_threshold);

    if (!Number.isFinite(iouThreshold) || !(iouThreshold > 0.0 && iouThreshold <= 1.0)) {
      throw new Error(`iou_threshold must be in (0, 1], got ${iouThreshold}.`);
    }
    if (!Number.isFinite(acceptThreshold) || !(acceptThreshold > 0.0 && acceptThreshold <= 1.0)) {
      throw new Error(`accept_iou_threshold must be in (0, 1], got ${acceptThreshold}.`);
    }
    if (acceptThreshold < iouThreshold) {
      throw new Error("accept_iou_threshold must be >= iou_threshold.");
    }

    const warnings = [];
    const perImage = [];
    const segmentationBlocks = [];
    const totals = {
      total_ai_shapes: 0,
      total_human_shapes: 0,
      accepted: 0,
      edited: 0,
      relabeled: 0,
      rejected: 0,
      added: 0,
    };
    const allMatchedIous = [];
    const allGeoIous = [];
    let pairedBaselineTotal = 0.0;
    let pairedCorrectedTotal = 0.0;
    let pairedTimingCount = 0;

    for (const entry of task.images) {
      const imageName = entry.name;
      const baseSec =
        entry.baseline_sec === null || entry.baseline_sec === undefined
          ? null
          : Number(entry.baseline_sec);
      const corrSec =
        entry.corrected_sec === null || entry.corrected_sec === undefined
          ? null
          : Number(entry.corrected_sec);

      if (baseSec === null) {
        warnings.push(
          `${imageName}: missing manual baseline time; excluded from time-saved total.`
        );
      }
      if (corrSec === null) {
        warnings.push(
          `${imageName}: missing human correction time; excluded from time-saved total.`
        );
      }
      if (baseSec !== null && corrSec !== null) {
        pairedBaselineTotal += baseSec;
        pairedCorrectedTotal += corrSec;
        pairedTimingCount += 1;
      }

      const imgMetrics = evaluateImage(entry, iouThreshold, acceptThreshold);
      warnings.push(...imgMetrics._warnings);
      delete imgMetrics._warnings;

      if (task.hasSegmentation) {
        if (entry.segmentation) {
          imgMetrics.segmentation = entry.segmentation;
          segmentationBlocks.push(entry.segmentation);
        }
      }
      perImage.push(imgMetrics);

      for (const key of Object.keys(totals)) {
        totals[key] += imgMetrics[key];
      }
      for (const shape of imgMetrics.shapes) {
        if (shape.outcome === "accepted" || shape.outcome === "edited") {
          allMatchedIous.push(shape.iou);
          allGeoIous.push(shape.iou);
        } else if (shape.outcome === "relabeled") {
          allGeoIous.push(shape.iou);
        }
      }
    }

    const totalAi = totals.total_ai_shapes;
    const acceptanceRate = totalAi > 0 ? totals.accepted / totalAi : null;
    const matchRate = totalAi > 0 ? (totals.accepted + totals.edited) / totalAi : null;
    const meanIou = allMatchedIous.length
      ? allMatchedIous.reduce((sum, value) => sum + value, 0) / allMatchedIous.length
      : null;
    const meanGeoIou = allGeoIous.length
      ? allGeoIous.reduce((sum, value) => sum + value, 0) / allGeoIous.length
      : null;

    let totalTimeSavedSec = null;
    let timeSavedPct = null;
    if (pairedTimingCount > 0) {
      totalTimeSavedSec = pairedBaselineTotal - pairedCorrectedTotal;
      if (pairedBaselineTotal > 0) {
        timeSavedPct = (totalTimeSavedSec / pairedBaselineTotal) * 100.0;
      }
    }

    const result = {
      thresholds: {
        iou_threshold: iouThreshold,
        accept_iou_threshold: acceptThreshold,
      },
      timing_source: task.expected ? task.expected.timing_source : "simulated",
      summary: {
        images_evaluated: perImage.length,
        images_with_timing: pairedTimingCount,
        ...totals,
        acceptance_rate: acceptanceRate === null ? null : round4(acceptanceRate),
        match_rate: matchRate === null ? null : round4(matchRate),
        mean_iou: meanIou === null ? null : round4(meanIou),
        mean_geo_iou_including_relabels: meanGeoIou === null ? null : round4(meanGeoIou),
        total_baseline_sec: pairedTimingCount > 0 ? round2(pairedBaselineTotal) : null,
        total_corrected_sec: pairedTimingCount > 0 ? round2(pairedCorrectedTotal) : null,
        total_time_saved_sec:
          totalTimeSavedSec === null ? null : round2(totalTimeSavedSec),
        time_saved_pct: timeSavedPct === null ? null : round2(timeSavedPct),
      },
      per_image: perImage,
      warnings,
    };

    if (task.hasSegmentation) {
      result.task = "segmentation";
      result.segmentation_summary = aggregateSemanticMetrics(segmentationBlocks);
    }
    return result;
  }

  return {
    SUPPORTED_SHAPE_TYPES,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_ACCEPT_IOU_THRESHOLD,
    round,
    round4,
    round2,
    isEvaluableShape,
    filterSupportedShapes,
    evaluateImage,
    evaluateDataset,
    aggregateSemanticMetrics,
  };
});
