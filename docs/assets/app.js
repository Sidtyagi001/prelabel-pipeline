/* Interactive front end for the Pre-Label Pipeline GitHub Pages demo.
   All data is bundled in demo-data.js; metrics are recomputed in the browser
   by pipeline.js using the same rules as src/metrics.py. */
(function () {
  "use strict";

  const DATA = window.PRELABEL_DEMO_DATA;
  const Core = window.PrelabelPipeline;

  function $(id) {
    return document.getElementById(id);
  }

  function showFatal(message) {
    const box = $("threshold-error");
    if (box) {
      box.hidden = false;
      box.textContent = message;
    }
    const status = $("status-text");
    if (status) status.textContent = "Demo data missing.";
  }

  if (!DATA || !Core || !DATA.tasks) {
    showFatal(
      "Demo assets failed to load. Open this page from the repository's docs/ folder or the GitHub Pages URL."
    );
    return;
  }

  const DEFAULTS = DATA.meta.defaults || {
    iou_threshold: Core.DEFAULT_IOU_THRESHOLD,
    accept_iou_threshold: Core.DEFAULT_ACCEPT_IOU_THRESHOLD,
  };

  const OUTCOMES = [
    { key: "accepted", label: "Accepted", color: "#15803d" },
    { key: "edited", label: "Edited", color: "#0284c7" },
    { key: "relabeled", label: "Relabeled", color: "#d97706" },
    { key: "rejected", label: "Rejected (FP)", color: "#dc2626" },
    { key: "added", label: "Added (FN)", color: "#7c3aed" },
  ];

  const OUTCOME_WORDS = {
    accepted: "Accepted",
    edited: "Edited",
    relabeled: "Relabeled",
    rejected: "Rejected",
    added: "Added",
  };

  const LABEL_COLORS = {
    box: "#fbbf24",
    bottle: "#38bdf8",
    cup: "#fb7185",
    tray: "#c084fc",
    road: "#a3e635",
    tree: "#2dd4bf",
    car: "#60a5fa",
    person: "#f472b6",
  };
  const FALLBACK_COLORS = ["#f97316", "#22d3ee", "#e879f9", "#84cc16", "#f43f5e", "#818cf8"];

  const SCENES = {
    fp: {
      task: "detection",
      image: "scene_03.png",
      iou: 0.5,
      accept: 0.9,
      select: "rejected",
    },
    missed: {
      task: "detection",
      image: "scene_02.png",
      iou: 0.5,
      accept: 0.9,
      select: "added",
    },
    "mask-qa": {
      task: "segmentation",
      image: "seg_03.png",
      iou: 0.5,
      accept: 0.9,
      select: "rejected",
    },
    "class-confusion": {
      task: "segmentation",
      image: "seg_02.png",
      iou: 0.5,
      accept: 0.9,
      select: "relabeled",
    },
    time: {
      task: "segmentation",
      image: "seg_01.png",
      iou: 0.5,
      accept: 0.9,
    },
    thresholds: {
      task: "detection",
      image: "scene_06.png",
      iou: 0.85,
      accept: 0.95,
      select: "rejected",
    },
  };

  const state = {
    taskId: "detection",
    imageIndex: 0,
    mode: "overlay",
    iou: DEFAULTS.iou_threshold,
    accept: DEFAULTS.accept_iou_threshold,
    selectedKey: null,
    scenario: null,
    hoverHit: null,
    pinnedHit: null,
    pinnedPos: null,
    result: null,
    verified: {},
  };

  const images = new Map();
  const pendingImages = new Map();
  const tintCache = new Map();

  const canvas = $("viewer-canvas");
  const ctx = canvas.getContext("2d");
  const tooltip = $("canvas-tooltip");
  const canvasWrap = $("canvas-wrap");

  function esc(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmt2(value) {
    return Number(value).toFixed(2);
  }

  function fmt3(value) {
    return value === null || value === undefined ? "—" : Number(value).toFixed(3);
  }

  function pct(rate) {
    return rate === null || rate === undefined ? "—" : (Number(rate) * 100).toFixed(1) + "%";
  }

  function seconds(value) {
    return value === null || value === undefined ? "—" : Number(value).toFixed(1) + "s";
  }

  function round2(value) {
    return Math.round(Number(value) * 100) / 100;
  }

  function canonical(value) {
    if (Array.isArray(value)) return value.map(canonical);
    if (value && typeof value === "object") {
      const out = {};
      Object.keys(value)
        .sort()
        .forEach(function (key) {
          out[key] = canonical(value[key]);
        });
      return out;
    }
    return value;
  }

  function sameJson(a, b) {
    return JSON.stringify(canonical(a)) === JSON.stringify(canonical(b));
  }

  function labelColor(label) {
    if (LABEL_COLORS[label]) return LABEL_COLORS[label];
    let hash = 0;
    for (let i = 0; i < String(label).length; i += 1) {
      hash = (hash * 31 + String(label).charCodeAt(i)) | 0;
    }
    return FALLBACK_COLORS[Math.abs(hash) % FALLBACK_COLORS.length];
  }

  function rgba(hex, alpha) {
    const clean = hex.replace("#", "");
    const num = parseInt(clean, 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return "rgba(" + r + ", " + g + ", " + b + ", " + alpha + ")";
  }

  function currentTask() {
    return DATA.tasks[state.taskId];
  }

  function currentImage() {
    return currentTask().images[state.imageIndex];
  }

  function evaluate(task, iou, accept) {
    const result = Core.evaluateDataset(task, {
      iou_threshold: iou,
      accept_iou_threshold: accept,
    });
    // The public shape rows mirror the Python report and omit internal indexes.
    // Keep a private mapping on each row so the UI can connect canvas shapes
    // to outcomes; exportPayload() and resultSnapshot() never include these.
    result.per_image.forEach(function (imageResult) {
      const details = imageResult._shape_details || [];
      imageResult.shapes.forEach(function (shape, index) {
        const detail = details[index];
        shape._ai_index = detail && detail._ai_index !== undefined ? detail._ai_index : null;
        shape._human_index = detail && detail._human_index !== undefined ? detail._human_index : null;
      });
    });
    return result;
  }

  function resultSnapshot(task, result) {
    return {
      thresholds: result.thresholds,
      timing_source: result.timing_source,
      summary: result.summary,
      segmentation_summary: result.segmentation_summary || null,
      warnings: result.warnings,
    };
  }

  function verifyExpected(task) {
    if (Object.prototype.hasOwnProperty.call(state.verified, task.id)) {
      return state.verified[task.id];
    }
    let ok = false;
    try {
      const baseline = evaluate(task, DEFAULTS.iou_threshold, DEFAULTS.accept_iou_threshold);
      ok = sameJson(resultSnapshot(task, baseline), task.expected);
    } catch (error) {
      ok = false;
    }
    state.verified[task.id] = ok;
    return ok;
  }

  /* ---------- Image and mask loading ---------- */

  function loadSrc(src) {
    if (images.has(src)) return Promise.resolve(images.get(src));
    if (pendingImages.has(src)) return pendingImages.get(src);
    const promise = new Promise(function (resolve, reject) {
      const img = new Image();
      img.onload = function () {
        images.set(src, img);
        pendingImages.delete(src);
        resolve(img);
      };
      img.onerror = function () {
        pendingImages.delete(src);
        reject(new Error("Could not load " + src.slice(0, 80)));
      };
      img.src = src;
    });
    pendingImages.set(src, promise);
    return promise;
  }

  function maskSrc(mask) {
    return typeof mask === "string" && mask.length > 0 ? "data:image/png;base64," + mask : null;
  }

  function preloadTaskMedia(task) {
    const sources = [];
    task.images.forEach(function (entry) {
      sources.push(loadSrc(entry.image));
      [entry.ai_shapes, entry.human_shapes].forEach(function (list) {
        (list || []).forEach(function (shape) {
          if (shape && shape.shape_type === "mask") {
            const src = maskSrc(shape.mask);
            if (src) sources.push(loadSrc(src));
          }
        });
      });
    });
    return Promise.allSettled(sources);
  }

  function tintedMask(mask, color) {
    const src = maskSrc(mask);
    if (!src || !images.has(src)) return null;
    const key = color + "|" + mask;
    if (tintCache.has(key)) return tintCache.get(key);
    const maskImg = images.get(src);
    const width = maskImg.naturalWidth || maskImg.width;
    const height = maskImg.naturalHeight || maskImg.height;
    if (!width || !height) return null;

    const alphaCanvas = document.createElement("canvas");
    alphaCanvas.width = width;
    alphaCanvas.height = height;
    const alphaCtx = alphaCanvas.getContext("2d");
    alphaCtx.drawImage(maskImg, 0, 0);
    const pixels = alphaCtx.getImageData(0, 0, width, height);
    const data = pixels.data;
    for (let i = 0; i < data.length; i += 4) {
      data[i + 3] = data[i];
    }
    alphaCtx.putImageData(pixels, 0, 0);

    const tinted = document.createElement("canvas");
    tinted.width = width;
    tinted.height = height;
    const tintCtx = tinted.getContext("2d");
    tintCtx.drawImage(alphaCanvas, 0, 0);
    tintCtx.globalCompositeOperation = "source-in";
    tintCtx.fillStyle = color;
    tintCtx.fillRect(0, 0, width, height);
    tintCache.set(key, tinted);
    return tinted;
  }

  window.__prelabelDemo = {
    state: state,
    data: DATA,
    preloadTaskMedia: preloadTaskMedia,
  };

  /* ---------- Shape geometry ---------- */

  function shapeBBox(shape) {
    const pts = Array.isArray(shape.points) ? shape.points : [];
    if (shape.shape_type === "mask") {
      if (pts.length < 2) return null;
      return {
        x0: Math.min(pts[0][0], pts[1][0]),
        y0: Math.min(pts[0][1], pts[1][1]),
        x1: Math.max(pts[0][0], pts[1][0]),
        y1: Math.max(pts[0][1], pts[1][1]),
      };
    }
    if (!pts.length) return null;
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (const point of pts) {
      x0 = Math.min(x0, point[0]);
      y0 = Math.min(y0, point[1]);
      x1 = Math.max(x1, point[0]);
      y1 = Math.max(y1, point[1]);
    }
    return { x0: x0, y0: y0, x1: x1, y1: y1 };
  }

  function shapeArea(shape) {
    const pts = Array.isArray(shape.points) ? shape.points : [];
    if (shape.shape_type === "rectangle" || shape.shape_type === "mask") {
      const box = shapeBBox(shape);
      return box ? Math.max(1, (box.x1 - box.x0) * (box.y1 - box.y0)) : 1;
    }
    if (pts.length < 3) return 1;
    let area = 0;
    for (let i = 0; i < pts.length; i += 1) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      area += a[0] * b[1] - b[0] * a[1];
    }
    return Math.max(1, Math.abs(area) / 2);
  }

  function pointInPolygon(x, y, pts) {
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i, i += 1) {
      const xi = pts[i][0];
      const yi = pts[i][1];
      const xj = pts[j][0];
      const yj = pts[j][1];
      const intersects = yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
      if (intersects) inside = !inside;
    }
    return inside;
  }

  function distToSegmentSq(px, py, ax, ay, bx, by) {
    const dx = bx - ax;
    const dy = by - ay;
    const lenSq = dx * dx + dy * dy;
    let t = lenSq > 0 ? ((px - ax) * dx + (py - ay) * dy) / lenSq : 0;
    t = Math.max(0, Math.min(1, t));
    const cx = ax + t * dx;
    const cy = ay + t * dy;
    return (px - cx) * (px - cx) + (py - cy) * (py - cy);
  }

  function hitTestShape(shape, x, y, tol) {
    const box = shapeBBox(shape);
    if (!box) return false;
    if (x < box.x0 - tol || x > box.x1 + tol || y < box.y0 - tol || y > box.y1 + tol) {
      return false;
    }
    if (shape.shape_type === "rectangle" || shape.shape_type === "mask") return true;
    const pts = shape.points;
    if (pointInPolygon(x, y, pts)) return true;
    const tolSq = tol * tol;
    for (let i = 0; i < pts.length; i += 1) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      if (distToSegmentSq(x, y, a[0], a[1], b[0], b[1]) <= tolSq) return true;
    }
    return false;
  }

  function hitTestAll(x, y, tol) {
    const image = currentImage();
    if (!image) return null;
    const candidates = [];
    const allowAi = state.mode === "overlay" || state.mode === "ai";
    const allowHuman = state.mode === "overlay" || state.mode === "human";
    function collect(list, side) {
      (list || []).forEach(function (shape, index) {
        if (!Core.isEvaluableShape(shape)) return;
        if (!hitTestShape(shape, x, y, tol)) return;
        candidates.push({ side: side, index: index, area: shapeArea(shape) });
      });
    }
    if (allowAi) collect(image.ai_shapes, "ai");
    if (allowHuman) collect(image.human_shapes, "human");
    if (!candidates.length) return null;
    candidates.sort(function (a, b) {
      if (a.area !== b.area) return a.area - b.area;
      if (a.side === b.side) return b.index - a.index;
      return a.side === "human" ? -1 : 1;
    });
    return { side: candidates[0].side, index: candidates[0].index };
  }

  function shapeForHit(image, hit) {
    if (!image || !hit) return null;
    const list = hit.side === "ai" ? image.ai_shapes : image.human_shapes;
    return (list || [])[hit.index] || null;
  }

  function findOutcome(resultImage, hit) {
    if (!resultImage || !hit) return null;
    return (
      resultImage.shapes.find(function (shape) {
        return hit.side === "ai" ? shape._ai_index === hit.index : shape._human_index === hit.index;
      }) || null
    );
  }

  function sameHit(a, b) {
    if (!a && !b) return true;
    return Boolean(a && b && a.side === b.side && a.index === b.index);
  }

  /* ---------- Canvas rendering ---------- */

  function roundRectPath(c, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    c.beginPath();
    c.moveTo(x + radius, y);
    c.lineTo(x + w - radius, y);
    c.quadraticCurveTo(x + w, y, x + w, y + radius);
    c.lineTo(x + w, y + h - radius);
    c.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
    c.lineTo(x + radius, y + h);
    c.quadraticCurveTo(x, y + h, x, y + h - radius);
    c.lineTo(x, y + radius);
    c.quadraticCurveTo(x, y, x + radius, y);
    c.closePath();
  }

  function shapePath(c, shape, box) {
    c.beginPath();
    if (shape.shape_type === "rectangle") {
      c.rect(box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0);
      return;
    }
    const pts = shape.points;
    c.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i += 1) c.lineTo(pts[i][0], pts[i][1]);
    c.closePath();
  }

  function drawLabelPill(c, text, x, y, fg, imageWidth, imageHeight) {
    c.save();
    c.font = '600 10.5px "Segoe UI", system-ui, sans-serif';
    c.textBaseline = "middle";
    const textWidth = c.measureText(text).width;
    const w = textWidth + 12;
    const h = 17;
    const px = Math.max(3, Math.min(x, imageWidth - w - 3));
    const py = Math.max(3, Math.min(y, imageHeight - h - 3));
    roundRectPath(c, px, py, w, h, 5);
    c.fillStyle = "rgba(11, 18, 24, 0.88)";
    c.fill();
    c.lineWidth = 1;
    c.strokeStyle = rgba(fg, 0.55);
    c.stroke();
    c.fillStyle = fg;
    c.fillText(text, px + 6, py + h / 2 + 0.5);
    c.restore();
  }

  function drawShape(c, shape, options) {
    const box = shapeBBox(shape);
    if (!box) return;
    const image = currentImage();
    const color = labelColor(shape.label);
    const highlight = options.highlight;
    const stroke = options.stroke;
    const fillAlpha = options.fillAlpha;
    const dash = options.side === "ai" ? [6, 4] : [];

    if (shape.shape_type === "mask") {
      const tinted = tintedMask(shape.mask, color);
      const x = box.x0;
      const y = box.y0;
      const w = box.x1 - box.x0;
      const h = box.y1 - box.y0;
      c.save();
      if (tinted) {
        c.globalAlpha = highlight ? Math.min(1, fillAlpha + 0.25) : fillAlpha;
        c.drawImage(tinted, x, y, w, h);
      } else {
        c.fillStyle = rgba(color, fillAlpha);
        c.fillRect(x, y, w, h);
      }
      c.restore();

      c.save();
      if (highlight) {
        c.strokeStyle = "#ffffff";
        c.lineWidth = 5;
        c.shadowColor = "rgba(255, 255, 255, 0.9)";
        c.shadowBlur = 10;
        c.setLineDash([]);
        c.strokeRect(x, y, w, h);
      }
      c.strokeStyle = stroke;
      c.lineWidth = highlight ? 2.8 : 1.8;
      c.setLineDash(highlight ? [] : dash);
      c.shadowColor = "rgba(0, 0, 0, 0.7)";
      c.shadowBlur = highlight ? 0 : 3;
      c.strokeRect(x, y, w, h);
      c.restore();
    } else {
      shapePath(c, shape, box);
      if (fillAlpha > 0) {
        c.save();
        c.fillStyle = rgba(color, fillAlpha);
        c.fill();
        c.restore();
      }
      if (highlight) {
        c.save();
        shapePath(c, shape, box);
        c.fillStyle = "rgba(255, 255, 255, 0.16)";
        c.fill();
        c.strokeStyle = "#ffffff";
        c.lineWidth = 5.5;
        c.shadowColor = "rgba(255, 255, 255, 0.95)";
        c.shadowBlur = 12;
        c.stroke();
        c.restore();
      }
      c.save();
      shapePath(c, shape, box);
      c.lineJoin = "round";
      if (!highlight) {
        c.strokeStyle = "rgba(0, 0, 0, 0.62)";
        c.lineWidth = (options.lineWidth || 2) + 2.4;
        c.setLineDash(dash);
        c.stroke();
      }
      shapePath(c, shape, box);
      c.strokeStyle = stroke;
      c.lineWidth = highlight ? 3 : options.lineWidth || 2;
      c.setLineDash(highlight ? [] : dash);
      c.stroke();
      c.restore();
    }

    if (options.showLabel) {
      const text = (options.side === "ai" ? "AI · " : "Human · ") + shape.label;
      const fg = options.side === "ai" ? "#fde68a" : "#99f6e4";
      let labelY;
      if (options.side === "ai") {
        labelY = box.y0 - 21 >= 3 ? box.y0 - 21 : box.y0 + 4;
      } else if (state.mode === "overlay") {
        labelY = box.y0 + 4;
      } else {
        labelY = box.y0 - 21 >= 3 ? box.y0 - 21 : box.y0 + 4;
      }
      drawLabelPill(c, text, box.x0, labelY, fg, image.width, image.height);
    }
  }

  function renderCanvas() {
    const task = currentTask();
    const image = currentImage();
    if (!task || !image || !state.result) return;
    const resultImage = state.result.per_image[state.imageIndex];
    if (!resultImage) return;

    const scale = 2;
    canvas.width = image.width * scale;
    canvas.height = image.height * scale;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#101820";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const base = images.get(image.image);
    if (!base) {
      ctx.fillStyle = "#a9b6be";
      ctx.font = "600 18px 'Segoe UI', system-ui, sans-serif";
      ctx.fillText("Loading sample image…", 30, 48);
      return;
    }

    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.drawImage(base, 0, 0, image.width, image.height);

    const selected = state.selectedKey !== null ? resultImage.shapes[state.selectedKey] : null;
    const hover = state.hoverHit;
    const overlay = state.mode === "overlay";
    const showAi = overlay || state.mode === "ai";
    const showHuman = overlay || state.mode === "human";
    const aiFill = overlay ? 0.07 : showAi && state.taskId === "segmentation" ? 0.24 : 0.04;
    const humanFill = overlay
      ? state.taskId === "segmentation"
        ? 0.17
        : 0.06
      : state.taskId === "segmentation"
        ? 0.24
        : 0.04;

    if (showAi) {
      image.ai_shapes.forEach(function (shape, index) {
        if (!Core.isEvaluableShape(shape)) return;
        const highlight =
          Boolean(selected && selected._ai_index === index) ||
          Boolean(hover && hover.side === "ai" && hover.index === index);
        drawShape(ctx, shape, {
          side: "ai",
          stroke: "#fbbf24",
          fillAlpha: aiFill,
          highlight: highlight,
          showLabel: true,
          lineWidth: 2,
        });
      });
    }
    if (showHuman) {
      image.human_shapes.forEach(function (shape, index) {
        if (!Core.isEvaluableShape(shape)) return;
        const highlight =
          Boolean(selected && selected._human_index === index) ||
          Boolean(hover && hover.side === "human" && hover.index === index);
        drawShape(ctx, shape, {
          side: "human",
          stroke: "#2dd4bf",
          fillAlpha: humanFill,
          highlight: highlight,
          showLabel: true,
          lineWidth: 2.3,
        });
      });
    }
  }

  function outcomeColor(outcome) {
    const meta = OUTCOMES.find(function (item) {
      return item.key === outcome;
    });
    return meta ? meta.color : "#94a3b8";
  }

  function tooltipMarkup(hit) {
    const image = currentImage();
    const shape = shapeForHit(image, hit);
    if (!shape) return "";
    const resultImage = state.result.per_image[state.imageIndex];
    const outcome = findOutcome(resultImage, hit);
    const side = hit.side === "ai" ? "AI pre-label" : "Human correction";
    let detail = '<span class="muted">Unsupported shape type — skipped by the evaluator.</span>';
    if (outcome) {
      const word = OUTCOME_WORDS[outcome.outcome] || outcome.outcome;
      let explanation = "";
      if (outcome.outcome === "accepted") {
        explanation = "Same label · IoU " + fmt3(outcome.iou) + " ≥ accept " + fmt2(state.accept);
      } else if (outcome.outcome === "edited") {
        explanation = "Same label · IoU " + fmt3(outcome.iou) + " < accept " + fmt2(state.accept);
      } else if (outcome.outcome === "relabeled") {
        explanation =
          "Label changed: " + outcome.ai_label + " → " + outcome.human_label + " · IoU " + fmt3(outcome.iou);
      } else if (outcome.outcome === "rejected") {
        explanation = "AI shape removed by the human reviewer";
      } else if (outcome.outcome === "added") {
        explanation = "Human added a shape the AI missed";
      }
      detail =
        '<span style="display:inline-block;width:8px;height:8px;border-radius:99px;background:' +
        outcomeColor(outcome.outcome) +
        ';margin-right:5px"></span><strong style="display:inline;color:#fff">' +
        esc(word) +
        "</strong> · " +
        esc(explanation);
    }
    return (
      "<strong>" +
      esc(shape.label) +
      ' <span class="muted">· ' +
      esc(side) +
      "</span></strong>" +
      '<span class="muted">' +
      esc(shape.shape_type) +
      "</span><br>" +
      detail
    );
  }

  function hideTooltip() {
    tooltip.hidden = true;
  }

  function showTooltipAt(hit, cssX, cssY) {
    if (!hit) {
      hideTooltip();
      return;
    }
    tooltip.innerHTML = tooltipMarkup(hit);
    if (!tooltip.innerHTML) {
      hideTooltip();
      return;
    }
    tooltip.hidden = false;
    const wrapW = canvasWrap.clientWidth;
    const wrapH = canvasWrap.clientHeight;
    const tw = tooltip.offsetWidth;
    const th = tooltip.offsetHeight;
    let left = cssX + 14;
    let top = cssY + 14;
    if (left + tw > wrapW - 8) left = cssX - tw - 14;
    if (top + th > wrapH - 8) top = cssY - th - 14;
    left = Math.max(8, Math.min(left, Math.max(8, wrapW - tw - 8)));
    top = Math.max(8, Math.min(top, Math.max(8, wrapH - th - 8)));
    tooltip.style.left = left + "px";
    tooltip.style.top = top + "px";
  }

  function refreshTooltip() {
    if (state.hoverHit && state.hoverPos) {
      showTooltipAt(state.hoverHit, state.hoverPos.x, state.hoverPos.y);
    } else if (state.pinnedHit && state.pinnedPos) {
      showTooltipAt(state.pinnedHit, state.pinnedPos.x, state.pinnedPos.y);
    } else {
      hideTooltip();
    }
  }

  /* ---------- Top controls and KPI rendering ---------- */

  function cliCommand() {
    const task = currentTask();
    const dataDir = task.id === "segmentation" ? "data/segmentation" : "data";
    return (
      "python -m src.metrics --data-dir " +
      dataDir +
      " --task " +
      task.id +
      " --iou-threshold " +
      fmt2(state.iou) +
      " --accept-iou-threshold " +
      fmt2(state.accept)
    );
  }

  function renderTopControls() {
    const task = currentTask();
    document.querySelectorAll(".task-tab").forEach(function (tab) {
      const active = tab.dataset.task === task.id;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });

    $("task-description").innerHTML =
      "<strong>" +
      esc(task.title) +
      "</strong> — " +
      esc(task.description) +
      ' <span class="badge badge-neutral">provider: ' +
      esc(task.provider) +
      "</span>";

    const iouInput = $("iou-threshold");
    const acceptInput = $("accept-iou-threshold");
    iouInput.value = fmt2(state.iou);
    acceptInput.value = fmt2(state.accept);
    $("iou-output").textContent = fmt2(state.iou);
    $("accept-output").textContent = fmt2(state.accept);

    document.querySelectorAll(".scenario-chip").forEach(function (chip) {
      chip.classList.toggle("is-active", chip.dataset.usecase === state.scenario);
    });

    renderStatus();
    renderKpis();
  }

  function renderStatus() {
    const task = currentTask();
    const atDefaults =
      state.iou === DEFAULTS.iou_threshold && state.accept === DEFAULTS.accept_iou_threshold;
    const verified = verifyExpected(task);
    const dot = $("status-dot");
    const status = $("status-text");
    dot.classList.toggle("is-custom", !(atDefaults && verified));

    if (atDefaults) {
      const srcFile =
        task.id === "segmentation" ? "reports/segmentation/metrics.json" : "reports/metrics.json";
      if (verified) {
        status.innerHTML =
          "At default thresholds (" +
          fmt2(DEFAULTS.iou_threshold) +
          " / " +
          fmt2(DEFAULTS.accept_iou_threshold) +
          "): results match the Python report <code>" +
          esc(srcFile) +
          "</code> exactly.";
      } else {
        status.innerHTML =
          "<strong>Heads up:</strong> default results differ from the source Python report. Please open an issue.";
      }
    } else {
      status.textContent =
        "Custom thresholds (" +
        fmt2(state.iou) +
        " / " +
        fmt2(state.accept) +
        ") — outcomes and KPIs recomputed live from precomputed Python IoUs.";
    }
    $("cli-command").textContent = cliCommand();
  }

  function renderKpis() {
    const task = currentTask();
    const result = state.result;
    const s = result.summary;
    const timingNote = result.timing_source === "simulated" ? " · simulated timing" : "";
    const matchedSameLabel = s.accepted + s.edited;

    const cards = [
      {
        cls: "kpi-green",
        label: "Acceptance rate",
        value: pct(s.acceptance_rate),
        sub: s.accepted + " of " + s.total_ai_shapes + " AI shapes accepted as-is",
      },
      {
        cls: "kpi-teal",
        label: "Match rate",
        value: pct(s.match_rate),
        sub: matchedSameLabel + " of " + s.total_ai_shapes + " AI shapes matched same-label",
      },
      {
        cls: "kpi-blue",
        label: "Mean IoU",
        value: fmt3(s.mean_iou),
        sub: "among " + matchedSameLabel + " same-label matches at IoU ≥ " + fmt2(state.iou),
      },
      {
        cls: "kpi-ink",
        label: "Time saved",
        value: s.time_saved_pct === null ? "—" : s.time_saved_pct.toFixed(1) + "%",
        sub:
          s.total_time_saved_sec === null
            ? "No paired timing data"
            : seconds(s.total_time_saved_sec) +
              " saved of " +
              seconds(s.total_baseline_sec) +
              " baseline" +
              timingNote,
      },
    ];

    if (task.hasSegmentation && result.segmentation_summary) {
      const seg = result.segmentation_summary;
      cards.push({
        cls: "kpi-purple",
        label: "Semantic mIoU",
        value: fmt3(seg.mean_iou),
        sub: "pixel-level across " + seg.images + " scenes · computed in Python",
      });
    }

    $("kpi-grid").classList.toggle("has-5", cards.length === 5);
    $("kpi-grid").innerHTML = cards
      .map(function (card) {
        return (
          '<article class="kpi ' +
          card.cls +
          '"><div class="kpi-label">' +
          esc(card.label) +
          '</div><div class="kpi-value">' +
          esc(card.value) +
          '</div><div class="kpi-sub">' +
          esc(card.sub) +
          "</div></article>"
        );
      })
      .join("");
  }

  function renderViewerMeta() {
    const image = currentImage();
    const task = currentTask();
    $("image-title").textContent = image.name;
    $("image-file-chip").textContent = image.width + " × " + image.height;
    $("viewer-canvas").setAttribute(
      "aria-label",
      "Annotation overlay for " +
        image.name +
        " in " +
        state.mode +
        " mode. Use the shape list below the image for a text version."
    );

    document.querySelectorAll(".mode-tab").forEach(function (tab) {
      const active = tab.dataset.mode === state.mode;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });

    const fillNote =
      task.hasSegmentation ? '<span class="legend-key"><span class="swatch-box"></span>Fills use label colors</span>' : "";
    let legend = "";
    if (state.mode === "overlay") {
      legend =
        '<span class="legend-key"><span class="swatch-line is-ai"></span>AI pre-label (dashed)</span>' +
        '<span class="legend-key"><span class="swatch-line"></span>Human correction (solid)</span>' +
        fillNote;
    } else if (state.mode === "ai") {
      legend =
        '<span class="legend-key"><span class="swatch-line is-ai"></span>Showing AI pre-labels only</span>' + fillNote;
    } else {
      legend =
        '<span class="legend-key"><span class="swatch-line"></span>Showing human corrections only</span>' + fillNote;
    }
    $("viewer-legend").innerHTML = legend;

    const thumbs = task.images
      .map(function (entry, index) {
        const active = index === state.imageIndex;
        const row = state.result.per_image[index];
        return (
          '<button type="button" class="thumb' +
          (active ? " is-active" : "") +
          '" data-index="' +
          index +
          '" aria-pressed="' +
          (active ? "true" : "false") +
          '" aria-label="Show ' +
          esc(entry.name) +
          '">' +
          '<img src="' +
          esc(entry.image) +
          '" alt="" loading="lazy" />' +
          '<span class="thumb-meta"><span>' +
          esc(entry.name.replace(/\.png$/i, "")) +
          "</span><small>" +
          row.accepted +
          " acc · " +
          row.edited +
          " edit</small></span></button>"
        );
      })
      .join("");
    $("thumb-strip").innerHTML = thumbs;
  }

  /* ---------- Selected image outcomes ---------- */

  function renderOutcomes() {
    const image = currentImage();
    const resultImage = state.result.per_image[state.imageIndex];
    $("outcomes-title").textContent = "Shapes in " + image.name;
    $("outcomes-sub").textContent =
      resultImage.total_ai_shapes +
      " AI shapes · " +
      resultImage.total_human_shapes +
      " human shapes · click a row to highlight it";

    const list = $("outcome-list");
    if (!resultImage.shapes.length) {
      list.innerHTML = '<div class="outcome-empty">No evaluable shapes in this image.</div>';
    } else {
      list.innerHTML = resultImage.shapes
        .map(function (shape, index) {
          const selected = index === state.selectedKey;
          const word = OUTCOME_WORDS[shape.outcome] || shape.outcome;
          let route;
          let note;
          if (shape.outcome === "rejected") {
            route =
              '<span class="tag tag-ai">AI</span> ' +
              esc(shape.ai_label) +
              ' <span class="arrow">→</span> <span class="tag tag-none">removed</span>';
            note = "false positive · removed by human";
          } else if (shape.outcome === "added") {
            route =
              '<span class="tag tag-none">AI missed</span> <span class="arrow">→</span> <span class="tag tag-human">Human</span> ' +
              esc(shape.human_label);
            note = "false negative · added by human";
          } else {
            route =
              '<span class="tag tag-ai">AI</span> ' +
              esc(shape.ai_label) +
              ' <span class="arrow">→</span> <span class="tag tag-human">Human</span> ' +
              esc(shape.human_label);
            if (shape.outcome === "accepted") note = "same label · accepted as-is";
            else if (shape.outcome === "edited") note = "same label · below accept threshold";
            else note = "label changed: " + shape.ai_label + " → " + shape.human_label;
          }
          const showIou = shape.outcome === "accepted" || shape.outcome === "edited" || shape.outcome === "relabeled";
          return (
            '<button type="button" class="outcome-row' +
            (selected ? " is-selected" : "") +
            '" data-shape-key="' +
            index +
            '" aria-pressed="' +
            (selected ? "true" : "false") +
            '">' +
            '<span class="outcome-pill ' +
            shape.outcome +
            '" aria-hidden="true"></span>' +
            '<span class="outcome-main"><span class="outcome-title"><span class="outcome-word ' +
            shape.outcome +
            '">' +
            esc(word) +
            "</span> " +
            route +
            '</span><span class="outcome-label">' +
            esc(shape.shape_type + " · " + note) +
            "</span></span>" +
            '<span class="outcome-score"><strong>' +
            (showIou ? esc(Number(shape.iou).toFixed(3)) : "—") +
            "</strong>" +
            (showIou ? "IoU" : "no match") +
            "</span></button>"
          );
        })
        .join("");
    }

    renderTimePair(resultImage);
  }

  function renderTimePair(resultImage) {
    const container = $("time-pair");
    const baseline = resultImage.baseline_sec;
    const corrected = resultImage.corrected_sec;
    if (baseline === null || baseline === undefined || corrected === null || corrected === undefined) {
      container.innerHTML =
        '<div class="time-pair-row"><span>Timing for this image</span><strong>Not available</strong></div>';
      return;
    }
    const savedSec = resultImage.time_saved_sec;
    const savedPct = resultImage.time_saved_pct;
    const total = baseline + corrected;
    const baseWidth = total > 0 ? (baseline / total) * 100 : 50;
    const aiWidth = total > 0 ? (corrected / total) * 100 : 50;
    const savedText =
      savedSec === null || savedSec === undefined
        ? "—"
        : savedSec.toFixed(1) + "s" + (savedPct === null || savedPct === undefined ? "" : " (" + savedPct.toFixed(1) + "%)");
    const savedColor = savedSec !== null && savedSec < 0 ? ' style="color:var(--red)"' : "";
    container.innerHTML =
      '<div class="time-pair-row"><span>Timing source</span><strong>' +
      esc(state.result.timing_source) +
      "</strong></div>" +
      '<div class="time-pair-row"><span>Manual baseline</span><strong>' +
      baseline.toFixed(1) +
      "s</strong></div>" +
      '<div class="time-bar" role="img" aria-label="Manual baseline ' +
      baseline.toFixed(1) +
      " seconds versus AI-assisted correction " +
      corrected.toFixed(1) +
      ' seconds"><div class="seg-baseline" style="width:' +
      baseWidth.toFixed(1) +
      '%"></div><div class="seg-ai" style="width:' +
      aiWidth.toFixed(1) +
      '%"></div></div>' +
      '<div class="time-pair-row" style="margin-top:6px"><span>AI-assisted correction</span><strong>' +
      corrected.toFixed(1) +
      "s</strong></div>" +
      '<div class="time-pair-row"><span>Time saved</span><strong' +
      savedColor +
      ">" +
      esc(savedText) +
      "</strong></div>";
  }

  /* ---------- Dataset breakdown and semantic metrics ---------- */

  function tableCount(value, outcome) {
    return (
      '<td class="num"><span class="count-chip ' +
      (value > 0 ? outcome : "zero") +
      '">' +
      value +
      "</span></td>"
    );
  }

  function renderDataset() {
    const task = currentTask();
    const result = state.result;
    const s = result.summary;

    $("dataset-title").textContent = task.title + " · dataset breakdown";
    const sourceLink = $("source-report-link");
    sourceLink.href = "reports/" + task.id + "-metrics.json";
    sourceLink.textContent = "Source report JSON ↗";

    const counts = {
      accepted: s.accepted,
      edited: s.edited,
      relabeled: s.relabeled,
      rejected: s.rejected,
      added: s.added,
    };
    const totalOutcomes = OUTCOMES.reduce(function (sum, meta) {
      return sum + counts[meta.key];
    }, 0);

    $("outcome-bar").innerHTML =
      totalOutcomes > 0
        ? OUTCOMES.filter(function (meta) {
            return counts[meta.key] > 0;
          })
            .map(function (meta) {
              const share = counts[meta.key] / totalOutcomes;
              return (
                '<div class="outcome-bar-seg ' +
                meta.key +
                '" style="width:' +
                (share * 100).toFixed(2) +
                '%" title="' +
                esc(meta.label + ": " + counts[meta.key] + " (" + pct(share) + ")") +
                '">' +
                (share >= 0.07 ? counts[meta.key] : "") +
                "</div>"
              );
            })
            .join("")
        : '<div class="outcome-bar-seg" style="width:100%;background:#94a3b8">No shapes</div>';

    $("outcome-key").innerHTML = OUTCOMES.map(function (meta) {
      return (
        '<span><i style="background:' +
        meta.color +
        '"></i>' +
        esc(meta.label) +
        ": " +
        counts[meta.key] +
        "</span>"
      );
    }).join("");

    const headers = [
      "Image",
      "AI shapes",
      "Human shapes",
      "Accepted",
      "Edited",
      "Relabeled",
      "Rejected",
      "Added",
      "Accept %",
      "Match %",
      "Mean IoU",
      "Base s",
      "AI corr s",
      "Saved",
    ];
    $("per-image-head").innerHTML =
      "<tr>" +
      headers
        .map(function (label, index) {
          return '<th scope="col"' + (index > 0 ? ' class="num"' : "") + ">" + esc(label) + "</th>";
        })
        .join("") +
      "</tr>";

    $("per-image-body").innerHTML = result.per_image
      .map(function (row, index) {
        const active = index === state.imageIndex;
        const saved = row.time_saved_sec;
        const savedClass = saved === null ? "" : saved < 0 ? "neg" : "pos";
        return (
          '<tr class="clickable' +
          (active ? " is-active" : "") +
          '" data-image-index="' +
          index +
          '" title="Show ' +
          esc(row.image) +
          '">' +
          '<td class="strong">' +
          esc(row.image) +
          "</td>" +
          '<td class="num">' +
          row.total_ai_shapes +
          "</td>" +
          '<td class="num">' +
          row.total_human_shapes +
          "</td>" +
          tableCount(row.accepted, "accepted") +
          tableCount(row.edited, "edited") +
          tableCount(row.relabeled, "relabeled") +
          tableCount(row.rejected, "rejected") +
          tableCount(row.added, "added") +
          '<td class="num">' +
          pct(row.acceptance_rate) +
          "</td>" +
          '<td class="num">' +
          pct(row.match_rate) +
          "</td>" +
          '<td class="num">' +
          fmt3(row.mean_iou) +
          "</td>" +
          '<td class="num">' +
          (row.baseline_sec === null ? "—" : Number(row.baseline_sec).toFixed(1)) +
          "</td>" +
          '<td class="num">' +
          (row.corrected_sec === null ? "—" : Number(row.corrected_sec).toFixed(1)) +
          "</td>" +
          '<td class="num"><span class="' +
          savedClass +
          '" title="' +
          esc(row.time_saved_pct === null ? "No time-saved percentage" : "Saved " + pct(row.time_saved_pct / 100)) +
          '">' +
          (saved === null ? "—" : Number(saved).toFixed(1) + "s") +
          "</span></td></tr>"
        );
      })
      .join("");

    const totalSaved = s.total_time_saved_sec;
    const totalSavedClass = totalSaved === null ? "" : totalSaved < 0 ? "neg" : "pos";
    $("per-image-foot").innerHTML =
      "<tr>" +
      "<td>Dataset total (" +
      s.images_evaluated +
      " images)</td>" +
      '<td class="num">' +
      s.total_ai_shapes +
      "</td>" +
      '<td class="num">' +
      s.total_human_shapes +
      "</td>" +
      '<td class="num">' +
      s.accepted +
      "</td>" +
      '<td class="num">' +
      s.edited +
      "</td>" +
      '<td class="num">' +
      s.relabeled +
      "</td>" +
      '<td class="num">' +
      s.rejected +
      "</td>" +
      '<td class="num">' +
      s.added +
      "</td>" +
      '<td class="num">' +
      pct(s.acceptance_rate) +
      "</td>" +
      '<td class="num">' +
      pct(s.match_rate) +
      "</td>" +
      '<td class="num">' +
      fmt3(s.mean_iou) +
      "</td>" +
      '<td class="num">' +
      (s.total_baseline_sec === null ? "—" : Number(s.total_baseline_sec).toFixed(1)) +
      "</td>" +
      '<td class="num">' +
      (s.total_corrected_sec === null ? "—" : Number(s.total_corrected_sec).toFixed(1)) +
      "</td>" +
      '<td class="num"><span class="' +
      totalSavedClass +
      '">' +
      (totalSaved === null ? "—" : Number(totalSaved).toFixed(1) + "s") +
      "</span>" +
      (s.time_saved_pct === null
        ? ""
        : ' <span class="muted">(' + s.time_saved_pct.toFixed(1) + "%)</span>") +
      "</td></tr>";
  }

  function renderSemantic() {
    const task = currentTask();
    const panel = $("semantic-panel");
    const seg = state.result.segmentation_summary;
    if (!task.hasSegmentation || !seg) {
      panel.hidden = true;
      return;
    }
    panel.hidden = false;

    const image = currentImage();
    const sceneSeg = state.result.per_image[state.imageIndex].segmentation;
    const sceneBox = $("scene-semantic");
    if (sceneSeg) {
      sceneBox.innerHTML =
        '<div class="scene-semantic-head"><span class="label">Selected scene</span><strong>' +
        esc(image.name) +
        '</strong><span class="badge badge-seg">pixel-level · from Python</span></div>' +
        '<div class="scene-semantic-grid">' +
        '<div><span>Scene mIoU</span><b>' +
        fmt3(sceneSeg.mean_iou) +
        "</b></div>" +
        '<div><span>Scene Dice</span><b>' +
        fmt3(sceneSeg.mean_dice) +
        "</b></div>" +
        '<div><span>Pixel accuracy</span><b>' +
        pct(sceneSeg.pixel_accuracy) +
        "</b></div></div>";
    } else {
      sceneBox.innerHTML =
        '<div class="scene-semantic-head"><span class="label">Selected scene</span><strong>' +
        esc(image.name) +
        "</strong></div>";
    }

    const stats = [
      { label: "Semantic mIoU", value: fmt3(seg.mean_iou), hint: "mean of " + seg.per_class.length + " classes" },
      { label: "Mean Dice", value: fmt3(seg.mean_dice), hint: "harmonic overlap" },
      { label: "Pixel accuracy", value: pct(seg.pixel_accuracy), hint: Number(seg.pixels_total).toLocaleString("en-US") + " pixels" },
      { label: "Freq-weighted IoU", value: fmt3(seg.frequency_weighted_iou), hint: "weighted by GT pixels" },
    ];
    $("semantic-stats").innerHTML = stats
      .map(function (item) {
        return (
          '<div class="mini-stat"><span>' +
          esc(item.label) +
          "</span><strong>" +
          esc(item.value) +
          "</strong><small>" +
          esc(item.hint) +
          "</small></div>"
        );
      })
      .join("");

    $("semantic-class-body").innerHTML = seg.per_class
      .map(function (row) {
        const color = labelColor(row.label);
        const width = Math.max(0, Math.min(100, row.iou * 100));
        return (
          "<tr>" +
          '<td><span class="class-cell"><span class="class-dot" style="background:' +
          color +
          '"></span>' +
          esc(row.label) +
          "</span></td>" +
          '<td class="num"><span class="metric-bar"><span class="track"><span class="fill" style="width:' +
          width.toFixed(1) +
          '%"></span></span>' +
          fmt3(row.iou) +
          "</span></td>" +
          '<td class="num">' +
          fmt3(row.dice) +
          "</td>" +
          '<td class="num">' +
          fmt3(row.precision) +
          "</td>" +
          '<td class="num">' +
          fmt3(row.recall) +
          "</td>" +
          '<td class="num">' +
          Number(row.gt_pixels).toLocaleString("en-US") +
          "</td>" +
          '<td class="num">' +
          Number(row.pred_pixels).toLocaleString("en-US") +
          "</td></tr>"
        );
      })
      .join("");
  }

  /* ---------- State changes ---------- */

  function recompute() {
    const errorBox = $("threshold-error");
    try {
      state.result = evaluate(currentTask(), state.iou, state.accept);
      errorBox.hidden = true;
      return true;
    } catch (error) {
      errorBox.hidden = false;
      errorBox.textContent = error && error.message ? error.message : "Could not compute metrics.";
      return false;
    }
  }

  function renderAll() {
    if (!state.result && !recompute()) return;
    renderTopControls();
    renderViewerMeta();
    renderOutcomes();
    renderDataset();
    renderSemantic();
    renderCanvas();
    refreshTooltip();
  }

  function ensureMedia(task) {
    preloadTaskMedia(task).then(function () {
      if (currentTask() !== task || !state.result) return;
      renderCanvas();
      refreshTooltip();
    });
  }

  function clearSelection() {
    state.selectedKey = null;
    state.pinnedHit = null;
    state.pinnedPos = null;
    state.hoverHit = null;
    state.hoverPos = null;
    hideTooltip();
  }

  function setTask(taskId) {
    const task = DATA.tasks[taskId];
    if (!task) return;
    state.taskId = taskId;
    state.imageIndex = 0;
    state.scenario = null;
    clearSelection();
    if (recompute()) renderAll();
    ensureMedia(task);
  }

  function setImageIndex(index) {
    const task = currentTask();
    if (index < 0 || index >= task.images.length) return;
    state.imageIndex = index;
    state.scenario = null;
    clearSelection();
    renderAll();
  }

  function setMode(mode) {
    if (mode !== "overlay" && mode !== "ai" && mode !== "human") return;
    if (state.mode === mode) return;
    state.mode = mode;
    clearSelection();
    renderAll();
  }

  function positionForHit(hit) {
    const image = currentImage();
    const shape = shapeForHit(image, hit);
    const box = shape && shapeBBox(shape);
    if (!image || !box) return null;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return {
      x: (((box.x0 + box.x1) / 2) / image.width) * rect.width,
      y: (box.y0 / image.height) * rect.height,
    };
  }

  function setSelectionState(key, position, explicitHit) {
    state.hoverHit = null;
    state.hoverPos = null;
    if (key === null || key === undefined) {
      state.selectedKey = null;
      state.pinnedHit = null;
      state.pinnedPos = null;
      return;
    }
    const resultImage = state.result.per_image[state.imageIndex];
    const shape = resultImage && resultImage.shapes[key];
    if (!shape) {
      state.selectedKey = null;
      state.pinnedHit = null;
      state.pinnedPos = null;
      return;
    }
    state.selectedKey = key;
    let hit = explicitHit || null;
    if (!hit) {
      const allowAi = state.mode === "overlay" || state.mode === "ai";
      const allowHuman = state.mode === "overlay" || state.mode === "human";
      if (allowAi && shape._ai_index !== null && shape._ai_index !== undefined) {
        hit = { side: "ai", index: shape._ai_index };
      } else if (allowHuman && shape._human_index !== null && shape._human_index !== undefined) {
        hit = { side: "human", index: shape._human_index };
      }
    }
    state.pinnedHit = hit;
    state.pinnedPos = hit ? position || positionForHit(hit) : null;
  }

  function selectOutcomeKey(key, position) {
    setSelectionState(key, position || null);
    renderAll();
  }

  function commitThresholds(iou, accept) {
    state.iou = round2(iou);
    state.accept = round2(Math.max(accept, state.iou));
    state.scenario = null;
    clearSelection();
    if (recompute()) renderAll();
  }

  function setThresholds(iou, accept) {
    const nextIou = Math.max(0.1, Math.min(0.95, Number(iou)));
    let nextAccept = Math.max(0.1, Math.min(1, Number(accept)));
    if (nextAccept < nextIou) nextAccept = nextIou;
    commitThresholds(nextIou, nextAccept);
  }

  function onIouInput() {
    const nextIou = round2(parseFloat($("iou-threshold").value));
    let nextAccept = round2(parseFloat($("accept-iou-threshold").value));
    if (nextAccept < nextIou) nextAccept = nextIou;
    commitThresholds(nextIou, nextAccept);
  }

  function onAcceptInput() {
    let nextIou = round2(parseFloat($("iou-threshold").value));
    const nextAccept = round2(parseFloat($("accept-iou-threshold").value));
    if (nextAccept < nextIou) nextIou = nextAccept;
    commitThresholds(nextIou, nextAccept);
  }

  function applyUseCase(id, shouldScroll) {
    const scene = SCENES[id];
    const task = scene && DATA.tasks[scene.task];
    if (!scene || !task) return;
    state.taskId = scene.task;
    state.iou = round2(scene.iou);
    state.accept = round2(scene.accept);
    state.mode = "overlay";
    state.scenario = id;
    const index = task.images.findIndex(function (entry) {
      return entry.name === scene.image;
    });
    state.imageIndex = index >= 0 ? index : 0;
    clearSelection();
    if (recompute()) {
      if (scene.select) {
        const shapes = state.result.per_image[state.imageIndex].shapes;
        const key = shapes.findIndex(function (shape) {
          return shape.outcome === scene.select;
        });
        if (key >= 0) setSelectionState(key, null);
      }
      renderAll();
    }
    ensureMedia(task);
    if (shouldScroll) {
      const target = $("playground");
      if (target) {
        const reduced =
          window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        const header = document.querySelector(".site-header");
        const offset = header ? header.offsetHeight : 0;
        const top = target.getBoundingClientRect().top + window.scrollY - offset;
        window.scrollTo({ top: Math.max(0, top), behavior: reduced ? "auto" : "smooth" });
      }
    }
  }

  /* ---------- Download and clipboard ---------- */

  function exportPayload() {
    const task = currentTask();
    const result = state.result;
    const payload = {
      thresholds: result.thresholds,
      timing_source: result.timing_source,
      summary: result.summary,
      per_image: result.per_image.map(function (row) {
        const copy = Object.assign({}, row);
        delete copy._shape_details;
        copy.shapes = row.shapes.map(function (shape) {
          return {
            outcome: shape.outcome,
            ai_label: shape.ai_label,
            human_label: shape.human_label,
            shape_type: shape.shape_type,
            iou: shape.iou,
          };
        });
        return copy;
      }),
      warnings: result.warnings,
    };
    if (task.hasSegmentation) {
      payload.task = "segmentation";
      payload.segmentation_summary = result.segmentation_summary;
    }
    return payload;
  }

  function downloadJson() {
    const task = currentTask();
    const blob = new Blob([JSON.stringify(exportPayload(), null, 2) + "\n"], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download =
      "prelabel-" + task.id + "-metrics-iou" + fmt2(state.iou) + "-accept" + fmt2(state.accept) + ".json";
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(function () {
      URL.revokeObjectURL(url);
    }, 1200);
    const button = $("download-json");
    const original = button.dataset.label || button.textContent;
    button.dataset.label = original;
    button.textContent = "Downloaded ✓";
    window.clearTimeout(button._timer);
    button._timer = window.setTimeout(function () {
      button.textContent = original;
    }, 1700);
  }

  function fallbackCopy(text) {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.left = "-9999px";
    area.style.top = "0";
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand("copy");
    } catch (error) {
      /* Clipboard may be unavailable; the text remains selectable on the page. */
    }
    area.remove();
  }

  function copyText(text, button, defaultLabel) {
    function done() {
      button.textContent = "Copied ✓";
      window.clearTimeout(button._timer);
      button._timer = window.setTimeout(function () {
        button.textContent = defaultLabel;
      }, 1700);
    }
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(text).then(done, function () {
        fallbackCopy(text);
        done();
      });
    } else {
      fallbackCopy(text);
      done();
    }
  }

  /* ---------- Events ---------- */

  function bindEvents() {
    document.querySelectorAll(".task-tab").forEach(function (tab) {
      tab.addEventListener("click", function () {
        if (tab.dataset.task !== state.taskId) setTask(tab.dataset.task);
      });
    });

    document.querySelectorAll(".mode-tab").forEach(function (tab) {
      tab.addEventListener("click", function () {
        setMode(tab.dataset.mode);
      });
    });

    document.querySelectorAll(".scenario-chip").forEach(function (chip) {
      chip.addEventListener("click", function () {
        applyUseCase(chip.dataset.usecase, false);
      });
    });

    document.querySelectorAll("[data-usecase].btn, .usecase-card [data-usecase]").forEach(function (button) {
      if (button.classList.contains("scenario-chip")) return;
      button.addEventListener("click", function () {
        applyUseCase(button.dataset.usecase, true);
      });
    });

    $("iou-threshold").addEventListener("input", onIouInput);
    $("accept-iou-threshold").addEventListener("input", onAcceptInput);
    $("reset-thresholds").addEventListener("click", function () {
      setThresholds(DEFAULTS.iou_threshold, DEFAULTS.accept_iou_threshold);
    });
    $("threshold-strict").addEventListener("click", function () {
      setThresholds(0.85, 0.95);
    });
    $("threshold-lenient").addEventListener("click", function () {
      setThresholds(0.3, 0.7);
    });

    $("thumb-strip").addEventListener("click", function (event) {
      const thumb = event.target.closest(".thumb");
      if (!thumb) return;
      setImageIndex(Number(thumb.dataset.index));
    });

    $("per-image-body").addEventListener("click", function (event) {
      const row = event.target.closest("tr[data-image-index]");
      if (!row) return;
      setImageIndex(Number(row.dataset.imageIndex));
    });

    $("outcome-list").addEventListener("click", function (event) {
      const row = event.target.closest(".outcome-row");
      if (!row) return;
      selectOutcomeKey(Number(row.dataset.shapeKey), null);
    });

    canvas.addEventListener("pointermove", function (event) {
      if (event.pointerType === "touch") return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const image = currentImage();
      const cssX = event.clientX - rect.left;
      const cssY = event.clientY - rect.top;
      const hit = hitTestAll((cssX / rect.width) * image.width, (cssY / rect.height) * image.height, 7);
      if (sameHit(hit, state.hoverHit)) {
        if (hit) {
          state.hoverPos = { x: cssX, y: cssY };
          refreshTooltip();
        }
        return;
      }
      state.hoverHit = hit;
      state.hoverPos = hit ? { x: cssX, y: cssY } : null;
      renderCanvas();
      refreshTooltip();
    });

    canvas.addEventListener("pointerleave", function () {
      if (!state.hoverHit) return;
      state.hoverHit = null;
      state.hoverPos = null;
      renderCanvas();
      refreshTooltip();
    });

    canvas.addEventListener("click", function (event) {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const image = currentImage();
      const cssX = event.clientX - rect.left;
      const cssY = event.clientY - rect.top;
      const hit = hitTestAll((cssX / rect.width) * image.width, (cssY / rect.height) * image.height, 9);
      if (!hit) {
        state.hoverHit = null;
        state.hoverPos = null;
        selectOutcomeKey(null, null);
        return;
      }
      const resultImage = state.result.per_image[state.imageIndex];
      const outcome = findOutcome(resultImage, hit);
      const key = outcome ? resultImage.shapes.indexOf(outcome) : -1;
      state.hoverHit = null;
      state.hoverPos = null;
      if (key < 0) {
        selectOutcomeKey(null, null);
        return;
      }
      setSelectionState(key, { x: cssX, y: cssY }, hit);
      renderAll();
    });

    window.addEventListener("resize", function () {
      state.pinnedPos = null;
      refreshTooltip();
    });

    window.addEventListener("keydown", function (event) {
      if (event.key !== "Escape") return;
      state.hoverHit = null;
      state.hoverPos = null;
      state.pinnedHit = null;
      state.pinnedPos = null;
      renderCanvas();
      refreshTooltip();
    });

    $("download-json").addEventListener("click", downloadJson);
    $("copy-cli").addEventListener("click", function () {
      copyText($("cli-command").textContent, $("copy-cli"), "Copy CLI");
    });
    $("copy-install").addEventListener("click", function () {
      const text = $("install-commands").textContent;
      copyText(text, $("copy-install"), "Copy commands");
    });
  }

  window.__prelabelDemo.exportPayload = exportPayload;
  window.__prelabelDemo.applyUseCase = applyUseCase;
  window.__prelabelDemo.renderAll = renderAll;

  function init() {
    if (!DATA.tasks[state.taskId]) {
      state.taskId = Object.keys(DATA.tasks)[0];
    }
    bindEvents();
    if (recompute()) renderAll();
    ensureMedia(currentTask());
  }

  init();
})();
