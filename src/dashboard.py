"""Generate a self-contained, offline HTML dashboard from `reports/metrics.json`."""

from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Any

from .io_utils import PipelineError, load_json


def _fmt_pct(value: float | None, is_fraction: bool = True) -> str:
    if value is None:
        return "N/A"
    return f"{(value * 100.0 if is_fraction else value):.1f}%"


def _fmt_num(value: float | None, decimals: int = 3, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}{suffix}"


def _build_seg_chart_svg(per_image: list[dict[str, Any]]) -> str:
    """Grouped vertical bar chart showing semantic mIoU and mean Dice per image."""
    rows = [row for row in per_image if isinstance(row.get("segmentation"), dict)]
    if not rows:
        return '<p class="muted">No semantic segmentation metrics available.</p>'

    n = len(rows)
    left, right, top, bottom = 46, 20, 22, 46
    plot_h = 190
    group_w = max(72, int(640 / max(n, 1)))
    plot_w = group_w * n
    svg_w = left + plot_w + right
    svg_h = top + plot_h + bottom

    lines: list[str] = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + plot_h * (1.0 - tick)
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" font-size="11">'
            f"{tick * 100:.0f}%</text>"
        )

    bar_w = min(22, int(group_w * 0.3))
    gap = 6
    for idx, row in enumerate(rows):
        seg = row["segmentation"]
        cx = left + idx * group_w + group_w / 2
        miou_val = seg.get("mean_iou") if seg.get("mean_iou") is not None else 0.0
        dice_val = seg.get("mean_dice") if seg.get("mean_dice") is not None else 0.0
        h_miou = miou_val * plot_h
        h_dice = dice_val * plot_h
        img_label = html.escape(row["image"].replace(".png", ""))

        lines.append(
            f'<rect x="{cx - bar_w - gap / 2:.1f}" y="{top + plot_h - h_miou:.1f}" width="{bar_w}" '
            f'height="{h_miou:.1f}" rx="4" fill="#7c3aed">'
            f"<title>{html.escape(row['image'])} Semantic mIoU: {_fmt_num(seg.get('mean_iou'))}</title></rect>"
        )
        lines.append(
            f'<rect x="{cx + gap / 2:.1f}" y="{top + plot_h - h_dice:.1f}" width="{bar_w}" '
            f'height="{h_dice:.1f}" rx="4" fill="#0f766e">'
            f"<title>{html.escape(row['image'])} Mean Dice: {_fmt_num(seg.get('mean_dice'))}</title></rect>"
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 20}" text-anchor="middle" '
            f'fill="#334155" font-size="11">{img_label}</text>'
        )

    legend = (
        '<div class="legend">'
        '<span class="legend-item"><span class="swatch" style="background:#7c3aed"></span>Semantic mIoU</span>'
        '<span class="legend-item"><span class="swatch" style="background:#0f766e"></span>Mean Dice</span>'
        "</div>"
    )
    return (
        f'<svg viewBox="0 0 {svg_w} {svg_h}" class="svg-wide" role="img" '
        f'aria-label="Semantic segmentation mIoU and Dice per image">{"".join(lines)}</svg>{legend}'
    )


def _build_seg_class_table_html(seg_summary: dict[str, Any]) -> str:
    """Render per-class semantic segmentation stats table."""
    per_class = seg_summary.get("per_class") or []
    if not per_class:
        return '<p class="muted">No foreground classes found in segmentation annotations.</p>'
    rows = []
    for row in per_class:
        rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(row.get('label', '')))}</strong></td>"
            f"<td>{_fmt_num(row.get('iou'), 3)}</td>"
            f"<td>{_fmt_num(row.get('dice'), 3)}</td>"
            f"<td>{_fmt_num(row.get('precision'), 3)}</td>"
            f"<td>{_fmt_num(row.get('recall'), 3)}</td>"
            f"<td>{int(row.get('gt_pixels') or 0):,}</td>"
            f"<td>{int(row.get('pred_pixels') or 0):,}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap">'
        '<table class="compact">'
        "<thead><tr>"
        "<th>Class</th><th>IoU</th><th>Dice</th><th>Precision</th><th>Recall</th>"
        "<th>GT Px</th><th>Pred Px</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def _build_outcome_bar_svg(summary: dict[str, Any]) -> str:
    """Stacked horizontal SVG bar for shape outcomes."""
    segments = [
        ("Accepted", int(summary["accepted"]), "#15803d"),
        ("Edited", int(summary["edited"]), "#0284c7"),
        ("Relabeled", int(summary["relabeled"]), "#d97706"),
        ("Rejected (FP)", int(summary["rejected"]), "#dc2626"),
        ("Added (FN)", int(summary["added"]), "#7c3aed"),
    ]
    total = sum(count for _, count, _ in segments)
    if total == 0:
        return '<p class="muted">No shapes to display.</p>'

    bar_w = 720
    bar_h = 34
    x = 0.0
    rects: list[str] = []
    for label, count, color in segments:
        if count <= 0:
            continue
        w = (count / total) * bar_w
        rects.append(
            f'<rect x="{x:.1f}" y="0" width="{w:.1f}" height="{bar_h}" fill="{color}">'
            f"<title>{html.escape(label)}: {count} ({count / total * 100:.1f}%)</title></rect>"
        )
        if w >= 36:
            rects.append(
                f'<text x="{x + w / 2:.1f}" y="22" text-anchor="middle" fill="#ffffff" '
                f'font-size="12" font-weight="600">{count}</text>'
            )
        x += w

    legend_items = "".join(
        f'<span class="legend-item"><span class="swatch" style="background:{color}"></span>'
        f"{html.escape(label)}: <strong>{count}</strong></span>"
        for label, count, color in segments
    )
    return (
        f'<svg viewBox="0 0 {bar_w} {bar_h}" class="svg-wide" role="img" '
        f'aria-label="Shape outcome breakdown">'
        f'<clipPath id="outcome-clip"><rect x="0" y="0" width="{bar_w}" height="{bar_h}" rx="8"/></clipPath>'
        f'<g clip-path="url(#outcome-clip)">{"".join(rects)}</g></svg>'
        f'<div class="legend">{legend_items}</div>'
    )


def _build_iou_chart_svg(per_image: list[dict[str, Any]]) -> str:
    """Grouped vertical bar chart showing Mean IoU and Acceptance Rate per image."""
    if not per_image:
        return '<p class="muted">No image metrics available.</p>'

    n = len(per_image)
    left, right, top, bottom = 46, 20, 22, 46
    plot_h = 190
    group_w = max(72, int(640 / max(n, 1)))
    plot_w = group_w * n
    svg_w = left + plot_w + right
    svg_h = top + plot_h + bottom

    lines: list[str] = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = top + plot_h * (1.0 - tick)
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" font-size="11">'
            f"{tick * 100:.0f}%</text>"
        )

    bar_w = min(22, int(group_w * 0.3))
    gap = 6
    for idx, row in enumerate(per_image):
        cx = left + idx * group_w + group_w / 2
        iou_val = row["mean_iou"] if row["mean_iou"] is not None else 0.0
        acc_val = row["acceptance_rate"] if row["acceptance_rate"] is not None else 0.0

        h_acc = iou_h = 0.0
        h_acc = acc_val * plot_h
        iou_h = iou_val * plot_h

        acc_x = cx - bar_w - gap / 2
        iou_x = cx + gap / 2
        img_label = html.escape(row["image"].replace(".png", ""))

        lines.append(
            f'<rect x="{acc_x:.1f}" y="{top + plot_h - h_acc:.1f}" width="{bar_w}" '
            f'height="{h_acc:.1f}" rx="4" fill="#15803d">'
            f"<title>{html.escape(row['image'])} Acceptance Rate: {_fmt_pct(row['acceptance_rate'])}</title></rect>"
        )
        lines.append(
            f'<rect x="{iou_x:.1f}" y="{top + plot_h - iou_h:.1f}" width="{bar_w}" '
            f'height="{iou_h:.1f}" rx="4" fill="#0284c7">'
            f"<title>{html.escape(row['image'])} Mean IoU: {_fmt_num(row['mean_iou'])}</title></rect>"
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 20}" text-anchor="middle" '
            f'fill="#334155" font-size="11">{img_label}</text>'
        )

    legend = (
        '<div class="legend">'
        '<span class="legend-item"><span class="swatch" style="background:#15803d"></span>Acceptance Rate</span>'
        '<span class="legend-item"><span class="swatch" style="background:#0284c7"></span>Mean IoU (as %)</span>'
        "</div>"
    )
    return (
        f'<svg viewBox="0 0 {svg_w} {svg_h}" class="svg-wide" role="img" '
        f'aria-label="Acceptance rate and mean IoU per image">{"".join(lines)}</svg>{legend}'
    )


def _build_time_chart_svg(per_image: list[dict[str, Any]]) -> str:
    """Grouped bar chart comparing manual baseline time vs AI-assisted correction time."""
    timed = [r for r in per_image if r["baseline_sec"] is not None or r["corrected_sec"] is not None]
    if not timed:
        return '<p class="muted">No timing data available.</p>'

    max_sec = max(
        max(r["baseline_sec"] or 0.0, r["corrected_sec"] or 0.0)
        for r in timed
    )
    max_sec = max(max_sec * 1.15, 10.0)

    n = len(timed)
    left, right, top, bottom = 50, 20, 22, 46
    plot_h = 190
    group_w = max(72, int(640 / max(n, 1)))
    plot_w = group_w * n
    svg_w = left + plot_w + right
    svg_h = top + plot_h + bottom

    lines: list[str] = []
    for step in range(5):
        val = max_sec * (step / 4.0)
        y = top + plot_h * (1.0 - step / 4.0)
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#64748b" font-size="11">'
            f"{val:.0f}s</text>"
        )

    bar_w = min(22, int(group_w * 0.3))
    gap = 6
    for idx, row in enumerate(timed):
        cx = left + idx * group_w + group_w / 2
        base_s = row["baseline_sec"] or 0.0
        corr_s = row["corrected_sec"] or 0.0
        h_base = (base_s / max_sec) * plot_h
        h_corr = (corr_s / max_sec) * plot_h
        img_label = html.escape(row["image"].replace(".png", ""))

        lines.append(
            f'<rect x="{cx - bar_w - gap / 2:.1f}" y="{top + plot_h - h_base:.1f}" width="{bar_w}" '
            f'height="{h_base:.1f}" rx="4" fill="#94a3b8">'
            f"<title>{html.escape(row['image'])} Manual Baseline: {_fmt_num(row['baseline_sec'], 1, 's')}</title></rect>"
        )
        lines.append(
            f'<rect x="{cx + gap / 2:.1f}" y="{top + plot_h - h_corr:.1f}" width="{bar_w}" '
            f'height="{h_corr:.1f}" rx="4" fill="#0f766e">'
            f"<title>{html.escape(row['image'])} AI-Assisted Correction: {_fmt_num(row['corrected_sec'], 1, 's')}</title></rect>"
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{top + plot_h + 20}" text-anchor="middle" '
            f'fill="#334155" font-size="11">{img_label}</text>'
        )

    legend = (
        '<div class="legend">'
        '<span class="legend-item"><span class="swatch" style="background:#94a3b8"></span>Manual Baseline</span>'
        '<span class="legend-item"><span class="swatch" style="background:#0f766e"></span>AI-Assisted Correction</span>'
        "</div>"
    )
    return (
        f'<svg viewBox="0 0 {svg_w} {svg_h}" class="svg-wide" role="img" '
        f'aria-label="Manual baseline versus AI-assisted correction time">{"".join(lines)}</svg>{legend}'
    )


def render_dashboard_html(metrics: dict[str, Any]) -> str:
    """Render a standalone HTML dashboard string from computed metrics."""
    s = metrics["summary"]
    thresholds = metrics["thresholds"]
    per_image = metrics["per_image"]
    warnings = metrics.get("warnings", [])
    timing_source = str(metrics.get("timing_source", "unknown"))
    seg_summary = metrics.get("segmentation_summary")
    has_seg = isinstance(seg_summary, dict)

    source_badge = (
        '<span class="badge badge-sample">Sample / Simulated Data</span>'
        if timing_source == "simulated"
        else f'<span class="badge badge-live">Timing: {html.escape(timing_source)}</span>'
    )
    task_badge = (
        '<span class="badge badge-seg">Segmentation + Instance</span>' if has_seg else ""
    )

    seg_kpi_html = ""
    seg_charts_html = ""
    seg_defs_html = ""
    seg_table_headers = ""

    if has_seg:
        seg_per_class = seg_summary.get("per_class") or []
        seg_kpi_html = f"""
      <div class="kpi">
        <div class="kpi-label">Semantic mIoU</div>
        <div class="kpi-value" style="color: #7c3aed;">{_fmt_num(seg_summary.get("mean_iou"), 3)}</div>
        <div class="kpi-sub">Mean per-class pixel IoU over {len(seg_per_class)} foreground classes</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Mean Dice (F1)</div>
        <div class="kpi-value" style="color: var(--teal);">{_fmt_num(seg_summary.get("mean_dice"), 3)}</div>
        <div class="kpi-sub">Frequency-weighted IoU: {_fmt_num(seg_summary.get("frequency_weighted_iou"), 3)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Pixel Accuracy</div>
        <div class="kpi-value" style="color: var(--blue);">{_fmt_pct(seg_summary.get("pixel_accuracy"))}</div>
        <div class="kpi-sub">{int(seg_summary.get("pixels_correct") or 0):,} of {int(seg_summary.get("pixels_total") or 0):,} pixels match human labels</div>
      </div>"""
        seg_charts_html = f"""
    <div class="chart-grid">
      <section class="card">
        <h2>Semantic Segmentation by Image (mIoU &amp; Dice)</h2>
        {_build_seg_chart_svg(per_image)}
      </section>
      <section class="card">
        <h2>Semantic Segmentation by Class</h2>
        {_build_seg_class_table_html(seg_summary)}
      </section>
    </div>"""
        seg_defs_html = """
        <div><strong>Semantic mIoU:</strong> Mean per-class pixel IoU between AI pre-label maps and human-corrected maps over foreground classes.</div>
        <div><strong>Mean Dice:</strong> Mean per-class Dice/F1 (2 &times; intersection / (AI pixels + human pixels)).</div>
        <div><strong>Pixel Accuracy:</strong> Fraction of all image pixels whose class label matches between AI and human maps.</div>
        <div><strong>Mask IoU:</strong> LabelMe <code>mask</code> shapes (base64 PNG + frame points) and polygons are rasterized on a shared canvas for shape matching.</div>"""
        seg_table_headers = (
            "<th>Seg mIoU</th><th>Dice</th><th>Px Acc</th>"
        )
    compact_class = ' class="compact"' if has_seg else ""

    time_saved_sub = (
        f"{_fmt_num(s['total_time_saved_sec'], 1, 's')} saved vs "
        f"{_fmt_num(s['total_baseline_sec'], 1, 's')} baseline"
        if s["total_time_saved_sec"] is not None
        else "No paired timing data"
    )

    rows_html = []
    for row in per_image:
        saved_cls = ""
        if row["time_saved_sec"] is not None:
            saved_cls = "pos" if row["time_saved_sec"] >= 0 else "neg"
        seg_cells = ""
        if has_seg:
            seg_row = row.get("segmentation") if isinstance(row.get("segmentation"), dict) else {}
            seg_cells = (
                f"<td>{_fmt_num(seg_row.get('mean_iou'), 3)}</td>"
                f"<td>{_fmt_num(seg_row.get('mean_dice'), 3)}</td>"
                f"<td>{_fmt_pct(seg_row.get('pixel_accuracy'))}</td>"
            )
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(row['image'])}</strong></td>"
            f"<td>{row['total_ai_shapes']} / {row['total_human_shapes']}</td>"
            f"<td>{row['accepted']}</td>"
            f"<td>{row['edited']}</td>"
            f"<td>{row['relabeled']}</td>"
            f"<td>{row['rejected']}</td>"
            f"<td>{row['added']}</td>"
            f"<td>{_fmt_pct(row['acceptance_rate'])}</td>"
            f"<td>{_fmt_num(row['mean_iou'], 3)}</td>"
            f"<td>{_fmt_num(row['baseline_sec'], 1, 's')}</td>"
            f"<td>{_fmt_num(row['corrected_sec'], 1, 's')}</td>"
            f'<td class="{saved_cls}">{_fmt_num(row["time_saved_sec"], 1, "s")} '
            f'({_fmt_pct(row["time_saved_pct"], is_fraction=False)})</td>'
            f"{seg_cells}"
            "</tr>"
        )

    warnings_html = ""
    if warnings:
        items = "".join(f"<li>{html.escape(w)}</li>" for w in warnings)
        warnings_html = (
            '<section class="card card-warn">'
            "<h2>Warnings</h2>"
            f"<ul>{items}</ul>"
            "</section>"
        )

    accept_thr_pct = thresholds["accept_iou_threshold"] * 100.0
    iou_thr_pct = thresholds["iou_threshold"] * 100.0

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Pre-Labeling Pipeline Dashboard</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --green: #15803d;
      --blue: #0284c7;
      --teal: #0f766e;
      --amber: #b45309;
      --red: #b91c1c;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; padding: 28px 20px 48px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: flex-start; gap: 12px; margin-bottom: 24px;
    }}
    h1 {{ margin: 0; font-size: 1.65rem; letter-spacing: -0.02em; }}
    h2 {{ margin: 0 0 12px; font-size: 1.05rem; color: var(--text); }}
    .subtitle {{ margin: 4px 0 0; color: var(--muted); font-size: 0.92rem; }}
    .badge {{
      display: inline-block; padding: 5px 12px; border-radius: 999px;
      font-size: 0.8rem; font-weight: 600;
    }}
    .badge-sample {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
    .badge-live {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
    .badge-seg {{ background: #ede9fe; color: #5b21b6; border: 1px solid #c4b5fd; margin-left: 6px; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px; margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 18px 20px;
    }}
    .kpi-label {{ font-size: 0.82rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-value {{ font-size: 2rem; font-weight: 700; margin: 6px 0 2px; letter-spacing: -0.03em; }}
    .kpi-sub {{ font-size: 0.84rem; color: var(--muted); }}
    .card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 12px; padding: 20px; margin-bottom: 20px;
    }}
    .card-warn {{ border-color: #fcd34d; background: #fffbeb; }}
    .card-warn ul {{ margin: 0; padding-left: 20px; font-size: 0.9rem; color: #78350f; }}
    .chart-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 20px;
    }}
    .svg-wide {{ width: 100%; height: auto; display: block; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 12px; font-size: 0.84rem; color: #334155; }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
    .swatch {{ width: 11px; height: 11px; border-radius: 3px; display: inline-block; }}
    .table-wrap {{ overflow-x: auto; }}
    table.compact th, table.compact td {{ padding: 8px 4px; font-size: 11.5px; white-space: nowrap; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ padding: 10px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ font-weight: 600; color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }}
    tr:last-child td {{ border-bottom: none; }}
    .pos {{ color: var(--green); font-weight: 600; }}
    .neg {{ color: var(--red); font-weight: 600; }}
    .muted {{ color: var(--muted); font-size: 0.88rem; margin: 0; }}
    .defs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; font-size: 0.85rem; color: #334155; }}
    .defs strong {{ color: var(--text); }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Pre-Labeling Quality &amp; Efficiency Dashboard</h1>
        <p class="subtitle">AI pre-labels vs. human-corrected LabelMe annotations across {s["images_evaluated"]} images ({s["images_with_timing"]} with paired timing)</p>
      </div>
      <div>{source_badge}{task_badge}</div>
    </header>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Acceptance Rate</div>
        <div class="kpi-value" style="color: var(--green);">{_fmt_pct(s["acceptance_rate"])}</div>
        <div class="kpi-sub">{s["accepted"]} of {s["total_ai_shapes"]} AI shapes accepted (IoU &ge; {accept_thr_pct:.0f}%)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Match Rate (Kept)</div>
        <div class="kpi-value" style="color: var(--blue);">{_fmt_pct(s["match_rate"])}</div>
        <div class="kpi-sub">{s["accepted"] + s["edited"]} of {s["total_ai_shapes"]} kept same-label (IoU &ge; {iou_thr_pct:.0f}%)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Mean IoU (AI vs Human)</div>
        <div class="kpi-value">{_fmt_num(s["mean_iou"], 3)}</div>
        <div class="kpi-sub">Matched same-label shapes (incl. relabels: {_fmt_num(s["mean_geo_iou_including_relabels"], 3)})</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Time Saved</div>
        <div class="kpi-value" style="color: var(--teal);">{_fmt_pct(s["time_saved_pct"], is_fraction=False)}</div>
        <div class="kpi-sub">{html.escape(time_saved_sub)}</div>
      </div>{seg_kpi_html}
    </section>

    <section class="card">
      <h2>Shape Outcome Breakdown</h2>
      {_build_outcome_bar_svg(s)}
    </section>

    <div class="chart-grid">
      <section class="card">
        <h2>Acceptance Rate &amp; Mean IoU by Image</h2>
        {_build_iou_chart_svg(per_image)}
      </section>
      <section class="card">
        <h2>Time Comparison (Baseline vs. AI-Assisted)</h2>
        {_build_time_chart_svg(per_image)}
      </section>
    </div>{seg_charts_html}

    <section class="card">
      <h2>Per-Image Breakdown</h2>
      <div class="table-wrap">
        <table{compact_class}>
          <thead>
            <tr>
              <th>Image</th>
              <th>AI / Human</th>
              <th>Accepted</th>
              <th>Edited</th>
              <th>Relabeled</th>
              <th>Rejected</th>
              <th>Added</th>
              <th>Accept Rate</th>
              <th>Mean IoU</th>
              <th>Baseline</th>
              <th>Corrected</th>
              <th>Time Saved</th>{seg_table_headers}
            </tr>
          </thead>
          <tbody>
            {"".join(rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    {warnings_html}

    <section class="card">
      <h2>Metric Definitions</h2>
      <div class="defs">
        <div><strong>Acceptance Rate:</strong> AI shapes matched to the same human label with IoU &ge; {accept_thr_pct:.0f}% divided by total AI shapes.</div>
        <div><strong>Edited:</strong> Same-label matches with {iou_thr_pct:.0f}% &le; IoU &lt; {accept_thr_pct:.0f}% (human adjusted geometry).</div>
        <div><strong>Relabeled / Rejected / Added:</strong> Relabeled = IoU &ge; {iou_thr_pct:.0f}% with changed class; Rejected = unmatched AI false positive; Added = unmatched human shape missed by AI.</div>
        <div><strong>Time Saved:</strong> Paired <code>manual_baseline_sec - corrected_sec</code> summed across images having both timings.</div>{seg_defs_html}
      </div>
    </section>
  </div>
</body>
</html>
"""


def generate_dashboard(metrics_path: Path, output_path: Path) -> Path:
    """Read `metrics_path` and write the standalone HTML dashboard to `output_path`."""
    metrics = load_json(metrics_path)
    if not isinstance(metrics, dict) or "summary" not in metrics or "per_image" not in metrics:
        raise PipelineError(f"Invalid metrics JSON structure in {metrics_path}")
    html_text = render_dashboard_html(metrics)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build HTML dashboard from reports/metrics.json.")
    parser.add_argument("--metrics", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/dashboard.html"))
    args = parser.parse_args(argv)

    out = generate_dashboard(args.metrics, args.output)
    print(f"Dashboard written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
