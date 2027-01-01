<div align="center">

# Pre-Label Pipeline

**Human-in-the-loop AI pre-labeling, LabelMe correction, IoU quality evaluation, and annotation time-saved dashboard for both object detection/annotation and segmentation (polygon + mask) — all offline, reproducible, and safe for original datasets.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Try%20it%20online-0f766e)](https://sidtyagi001.github.io/prelabel-pipeline/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Format: LabelMe JSON](https://img.shields.io/badge/Format-LabelMe%20JSON-0f766e)](#usage-guide)
[![Tasks: Detection + Segmentation](https://img.shields.io/badge/Tasks-Detection%20%2B%20Segmentation-7c3aed)](#segmentation-mode)
[![Dependencies: Pillow](https://img.shields.io/badge/Core%20Deps-Stdlib%20%2B%20Pillow-15803d)](requirements.txt)
[![Tests: 51 Passing](https://img.shields.io/badge/Tests-51%20passing-15803d)](#running-tests)
[![Dashboard: Offline HTML](https://img.shields.io/badge/Dashboard-Offline%20HTML%20%2B%20SVG-0284c7)](#screenshots)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate)](LICENSE)

[**Try Live Demo**](https://sidtyagi001.github.io/prelabel-pipeline/) · [Quick Start](#quick-start) · [Screenshots](#screenshots) · [How It Works](#how-it-works) · [Metrics](#metric-definitions) · [Real Model Hook](#plugging-in-a-real-vision-model) · [FAQ](#frequently-asked-questions)

</div>

---

### [▶ Try it live in your browser →](https://sidtyagi001.github.io/prelabel-pipeline/)

**No install, sign-up, or API keys required.** The GitHub Pages demo runs the evaluation logic entirely in your browser on the repository's bundled sample images, LabelMe JSON outputs, and generated reports. The sample scenes and human corrections are **synthetic/simulated** and labelled as such on the page. Prefer to run it yourself? Jump to [Installation](#installation) and [Quick Start](#quick-start).

> **TL;DR:** `prelabel-pipeline` is a lightweight Python computer-vision workflow where a vision model pre-labels images into **LabelMe JSON** format, a human annotator reviews and corrects them in **labelme**, and a standalone offline HTML dashboard measures **acceptance rate**, **AI-vs-human IoU** (rectangles, polygons, and segmentation masks), **semantic segmentation mIoU / Dice / pixel accuracy**, and **time saved** against a manual baseline—while keeping original input files strictly read-only with SHA-256 verification.

> **Segmentation support:** Run `python run_pipeline.py --task segmentation` (or `--task both`) for polygon + LabelMe `mask` (base64 PNG) pre-labeling, simulated/interactive correction, instance + semantic segmentation metrics, and a dedicated segmentation dashboard. See [Segmentation Mode](#segmentation-mode).

## Live Demo

**Try it live:** **https://sidtyagi001.github.io/prelabel-pipeline/**

The static GitHub Pages site in [`docs/`](docs/index.html) lets you explore real sample results before installing anything:

- **Interactive annotation viewer** — switch between detection and segmentation scenes, toggle Overlay / AI only / Human only, and hover or tap a shape to see its label, IoU, and outcome (`Accepted`, `Edited`, `Relabeled`, `Rejected`, or `Added`).
- **Live threshold explorer** — drag the match and accept IoU sliders (defaults `0.50` / `0.90`) and watch KPIs, the outcome breakdown, semantic panel, per-image table, and the matching CLI command recompute instantly.
- **Exact default results** — pairwise shape IoUs were precomputed by the real Python `compute_shape_iou`; the browser applies the same greedy matching, outcome rules, timing aggregation, and rounding as `src/metrics.py`. At default thresholds, both tasks reproduce `reports/metrics.json` and `reports/segmentation/metrics.json` exactly. A status line confirms this live.
- **Semantic segmentation** — per-scene and batch pixel metrics (mIoU, Dice, pixel accuracy, frequency-weighted IoU, per-class stats) computed by `src/segmentation.py`, alongside the instance-level breakdown.
- **One-click scenarios** — six guided use cases load the right task, image, thresholds, and a highlighted shape: QA a detection batch, find missed objects, review mask boundary drift, audit a segmentation class mix-up, inspect time saved, and test strict thresholds.
- **Download & real reports** — download the current metrics JSON for any threshold pair, or open the copied offline HTML dashboards and JSON/CSV reports directly from the demo.
- **Works on desktop and mobile** — no frameworks, no external fonts/CDNs, and no network requests beyond the static files.

![Pre-Label Pipeline live browser demo](docs/screenshots/live-demo.png)

### Use cases you can try in the demo

| Scenario | What to look for |
| :--- | :--- |
| **QA a detection batch before handoff** | Open `scene_03.png`: one accepted box, one edited box, a relabeled bottle→cup, and a hallucinated cup that the reviewer rejected. |
| **Find missed objects (false negatives)** | Open `scene_02.png`: the AI missed a cup, counted under **Added**. A pure time-saved view hides this recall gap. |
| **Review mask boundary drift** | Open `seg_03.png`: a shifted car mask is **Edited**, a hallucinated person mask is **Rejected**, and the scene's semantic mIoU reflects the pixel error. |
| **Audit a class mix-up in segmentation** | Open `seg_02.png`: a tree is mislabeled as a person and a car is missed. Instance mean IoU still reads `1.000`, while the selected scene's semantic mIoU is `0.319` (batch mIoU `0.743`). |
| **Measure annotation ROI** | Compare the simulated manual baseline against AI-assisted correction time. All timing values in the demo are sample data, not live measurements. |
| **Balance review budget vs. strictness** | Apply strict `0.85 / 0.95` thresholds to `scene_06.png` and watch borderline shapes move out of **Accepted** without changing the predictions. |

### Demo vs. installed pipeline

| Area | Live browser demo (`/docs` on GitHub Pages) | Installed pipeline (Python CLI / library) |
| :--- | :--- | :--- |
| **Input data** | Bundled synthetic sample scenes and sample LabelMe JSONs — **simulated**, nothing is uploaded. | Your images and LabelMe JSONs under `data/raw/`, `prelabeled/`, and `corrected/`. |
| **Pre-labeling** | Outputs already produced by the deterministic `mock` / `mock-seg` providers, bundled as static data. | `mock` / `mock-seg` for offline samples, or your own `PrelabelProvider` (YOLO, GroundingDINO, SAM, etc.). |
| **Human correction** | Simulated corrections from the sample run; nothing is saved or edited. | `labelme` GUI with real wall-clock timing per image, or `--simulate-human` for headless/CI runs. |
| **Evaluation** | Browser port of matching, outcomes, timing, and semantic aggregation from `src/metrics.py` / `src/segmentation.py`; pairwise shape IoUs were computed by the real Python engine. | Full Python engine for arbitrary shapes, images, and thresholds, including mask/polygon rasterization at evaluation time. |
| **Outputs** | Interactive canvas, live threshold exploration, downloadable current-results JSON, and links to copied reports. | `metrics.json`, `metrics.csv`, offline HTML dashboard, and SHA-256 manifest verification that raw inputs never change. |

To rebuild the demo data after changing sample data or reports, and to preview the static site locally:

```bash
python -m src.demo_export                  # refresh docs/assets/demo-data.js, samples, and reports
python -m http.server 8000 --directory docs   # open http://localhost:8000/
```

**GitHub Pages setup (one-time, if not already enabled):** open the repository **Settings → Pages**, set **Source** to **Deploy from a branch**, choose branch **`main`** and folder **`/docs`**, then save. The included `docs/.nojekyll` file makes Pages serve the static files as-is without Jekyll processing. No build step or GitHub Actions workflow is required at deploy time.

## Screenshots

### Quality & Efficiency Dashboard (`reports/dashboard.html`)

Zero external CDNs, zero web server needed — opens directly in any browser with KPI cards, shape outcome breakdown, per-image IoU/acceptance charts, manual baseline vs. AI-assisted timing comparison, and a full breakdown table.

![Pre-Labeling Quality and Efficiency Dashboard showing 57.1% acceptance rate, 85.7% match rate, 0.918 mean IoU, and 65.8% time saved](docs/screenshots/dashboard.png)

### Segmentation Dashboard (`reports/segmentation/dashboard.html`)

The segmentation dashboard adds semantic KPI cards (mIoU, Dice, pixel accuracy), an mIoU/Dice per-image chart, a per-class pixel metric table, and extra per-image segmentation columns alongside the original instance-level shape outcome metrics.

![Segmentation dashboard showing 70.6% acceptance rate, 0.743 semantic mIoU, 0.843 mean Dice, and 94.8% pixel accuracy](docs/screenshots/segmentation-dashboard.png)

### AI Pre-Labels vs. Human-Corrected LabelMe Annotations

Side-by-side comparison generated directly from the included sample run (`data/raw/`, `data/prelabeled/`, and `data/corrected/`), illustrating polygon offsets, missed objects (FN), class confusion (`cup → bottle`), box shifts, and hallucinated false positives (FP).

![Side-by-side comparison of AI pre-labels and human-corrected LabelMe annotations on synthetic sample scenes](docs/screenshots/annotation-comparison.png)

---

## Table of Contents

- [Live Demo](#live-demo)
- [Why Pre-Label Pipeline?](#why-pre-label-pipeline)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
- [Segmentation Mode](#segmentation-mode)
- [Sample Output Results](#sample-output-results)
- [Metric Definitions](#metric-definitions)
- [Plugging in a Real Vision Model](#plugging-in-a-real-vision-model)
- [Input Immutability & Data Safety](#input-immutability--data-safety)
- [Running Tests](#running-tests)
- [Troubleshooting](#troubleshooting)
- [Frequently Asked Questions](#frequently-asked-questions)
- [Known Limits](#known-limits)
- [Related Tools](#related-tools)
- [License](#license)

---

## Why Pre-Label Pipeline?

Teams adopting model-assisted image labeling often ask *"Is our pre-labeler actually saving time and improving quality, or are annotators spending just as long fixing bad boxes?"*

This tool answers that question with auditable, repeatable numbers:

- **Measures real annotation ROI** by pairing every image's AI-assisted correction time against its manual-from-scratch baseline.
- **Separates geometry errors from class errors** by tracking `accepted`, `edited`, `relabeled`, `rejected` (false positive), and `added` (false negative) shapes individually.
- **Protects source datasets** by copying annotations into separate stage directories and verifying SHA-256 hashes of `data/raw/` before and after execution.
- **Works out of the box** with synthetic sample data, an offline deterministic mock vision model, and zero heavy ML or frontend framework dependencies.

---

## Key Features

| Capability | Details |
| :--- | :--- |
| **LabelMe-Native Output** | Produces standard LabelMe JSON files (`imageData: null`, relative `imagePath`) for rectangles, polygons, and segmentation `mask` shapes (base64-encoded PNG + frame-corner points, matching LabelMe's mask format). |
| **Segmentation Pre-Labeling** | `--task segmentation` runs an offline `mock-seg` provider over synthetic polygon/mask scenes (`data/segmentation/`) with realistic errors, or plug in your own `PrelabelProvider` returning polygon/rectangle/mask shapes. |
| **Semantic Segmentation Metrics** | Pixel accuracy, per-class and mean IoU (mIoU), Dice/F1, precision, recall, frequency-weighted IoU, and per-image segmentation breakdown in JSON, CSV, and HTML dashboard. |
| **Pluggable Vision Model Hook** | Clean `PrelabelProvider` base class for YOLO, GroundingDINO, SAM, VLMs, or custom REST detectors; ships with offline `mock` (detection) and `mock-seg` (segmentation) providers for instant testing. |
| **Human-in-the-Loop Wrapper** | Copies pre-labels to a working directory, launches `labelme`, and records wall-clock review time per image (plus `--simulate-human` for headless/CI runs). |
| **Exact & Rasterized IoU** | Exact continuous area IoU for `rectangle` pairs; memory-bounded rasterized IoU via Pillow for `polygon`, `mask`, and mixed pairs. |
| **Acceptance & Error Taxonomy** | Tracks `accepted`, `edited`, `relabeled`, `rejected` (FP), and `added` (FN) using configurable IoU thresholds. |
| **Paired Time-Saved Tracking** | Compares `manual_baseline_sec` vs. `corrected_sec` strictly over paired images and warns on missing or zero baselines. |
| **Offline HTML Dashboard** | Self-contained `reports/dashboard.html` with inline SVG charts, responsive layout, HTML escaping, and clear `Sample / Simulated Data` labeling. |
| **Interactive Browser Demo** | Zero-install GitHub Pages site in `docs/` with an annotation canvas, live IoU threshold sliders, outcome breakdown, semantic metrics, guided use cases, and JSON download — clearly labelled simulated sample data. Generated by `python -m src.demo_export`. |
| **Strict Input Immutability** | `data/raw/manifest.json` stores SHA-256 digests and fails loudly if any original input file is altered or removed. |
| **Machine-Readable Reports** | Exports both `reports/metrics.json` (nested shape-level audit) and `reports/metrics.csv` (spreadsheet-ready per-image summary). |
| **Error Handling & Tests** | Validates malformed JSON, missing fields, invalid coordinates, malformed mask payloads, unknown providers, and unsupported shape types (`51/51` tests passing). |

---

## How It Works

```mermaid
flowchart LR
    A["data/raw/<br/>Original Images<br/>+ manual_baseline.json<br/>+ SHA-256 manifest.json"] -->|read-only| B["prelabel.py<br/>PrelabelProvider<br/>(mock / real model)"]
    B --> C["data/prelabeled/<br/>AI LabelMe JSONs"]
    C -->|copy working files| D["annotate.py<br/>labelme GUI or<br/>--simulate-human"]
    D --> E["data/corrected/<br/>Human LabelMe JSONs<br/>+ correction_times.json"]
    C --> F["metrics.py<br/>IoU, Acceptance Rate,<br/>Time Saved"]
    E --> F
    A -.->|baseline timings| F
    F --> G["reports/<br/>metrics.json<br/>metrics.csv"]
    G --> H["dashboard.py<br/>reports/dashboard.html<br/>(Offline SVG Dashboard)"]
```

Every stage writes only to its own directory. `data/raw/` is strictly read-only and verified via `manifest.json` at the start and end of pipeline runs.

The exact same flow runs for **segmentation** (`--task segmentation`): the raw root defaults to `data/segmentation/`, the provider emits polygon and LabelMe `mask` shapes, the human correction stage preserves mask payloads, and evaluation adds pixel-level **semantic metrics** (mIoU, Dice, pixel accuracy, per-class stats) alongside instance-level shape outcomes. Use `--task both` to run detection/annotation and segmentation together.

---

## Project Structure

```text
prelabel-pipeline/
├── run_pipeline.py                 # End-to-end 5-stage CLI runner
├── requirements.txt                # Core dependency: Pillow>=10.0.0
├── LICENSE                         # MIT License
├── README.md
├── docs/                           # GitHub Pages static site (served at /prelabel-pipeline/)
│   ├── index.html                  # Live demo page
│   ├── .nojekyll                   # Serve static files without Jekyll processing
│   ├── assets/
│   │   ├── app.js                  # Demo UI, canvas viewer, interactions
│   │   ├── pipeline.js             # Browser port of matching/outcome/semantic evaluation
│   │   ├── demo-data.js            # Generated sample data + precomputed pairwise IoUs
│   │   ├── styles.css              # Responsive styles (no external fonts/CDNs)
│   │   └── samples/                # Copied sample images (scene_01–06, seg_01–04)
│   ├── reports/                    # Copied generated dashboards + JSON/CSV reports
│   └── screenshots/
│       ├── live-demo.png           # GitHub Pages demo screenshot
│       ├── dashboard.png           # Rendered dashboard screenshot
│       ├── segmentation-dashboard.png # Rendered segmentation dashboard screenshot
│       └── annotation-comparison.png # AI vs. human sample comparison
├── src/
│   ├── __init__.py
│   ├── io_utils.py                 # Validation, atomic JSON I/O, SHA-256 manifest guard
│   ├── sample_data.py              # Synthetic scenes + manual_baseline.json generator
│   ├── prelabel.py                 # PrelabelProvider interface + mock detector
│   ├── annotate.py                 # labelme wrapper + --simulate-human mode
│   ├── metrics.py                  # IoU, greedy matching, time-saved engine (+ semantic metrics hook)
│   ├── segmentation.py             # Mask encode/decode, mask/polygon rasterization IoU, semantic metrics
│   ├── segmentation_data.py        # Synthetic segmentation images, truth metadata & baseline generator
│   ├── dashboard.py                # Self-contained HTML/SVG dashboard builder (+ segmentation views)
│   └── demo_export.py              # Exports sample data/images/reports for the static GitHub Pages demo
├── tests/
│   ├── test_pipeline.py            # 13 original unit & integration tests (unittest/pytest)
│   ├── test_segmentation.py        # 27 segmentation/mask/semantic tests (unittest/pytest)
│   └── test_demo_export.py         # 11 static-demo export, parity & reproducibility tests (unittest/pytest)
├── data/
│   ├── raw/                        # Read-only sample images, baseline & manifest.json
│   ├── sample_meta/                # Synthetic metadata (mock/simulation only)
│   ├── prelabeled/                 # AI-generated LabelMe JSONs
│   ├── corrected/                  # Human-corrected LabelMe JSONs + timings
│   └── segmentation/               # Same layout for the segmentation sample pipeline
│       ├── raw/                    # Read-only seg_01..04.png, baseline & manifest.json
│       ├── sample_meta/            # segmentation_truth.json (polygon + mask truth)
│       ├── prelabeled/             # AI-generated mask/polygon LabelMe JSONs
│       └── corrected/              # Human-corrected segmentation JSONs + timings
└── reports/
    ├── metrics.json                # Full nested metrics & per-shape outcomes
    ├── metrics.csv                 # Per-image summary table for Excel/BI tools
    ├── dashboard.html              # Offline interactive-tooltip SVG dashboard
    └── segmentation/               # Segmentation metrics.json, metrics.csv & dashboard.html
```

---

## Installation

### Prerequisites

- **Python 3.10+** (verified on Python 3.15 on Windows)
- Core runtime dependency: **Pillow** (`>= 10.0.0`) — no `numpy`, `pandas`, or Node.js required
- Optional: **`labelme`** (only needed for interactive GUI correction) and **`pytest`** (optional test runner)

### Windows (PowerShell)

```powershell
git clone https://github.com/Sidtyagi001/prelabel-pipeline.git
cd prelabel-pipeline
python -m pip install -r requirements.txt
```

### macOS / Linux (Bash)

```bash
git clone https://github.com/Sidtyagi001/prelabel-pipeline.git
cd prelabel-pipeline
python3 -m pip install -r requirements.txt
```

### Optional Interactive GUI Support (`labelme`)

```bash
python -m pip install labelme
```

---

## Quick Start

Run the complete sample workflow in one command (uses synthetic sample data and simulated human corrections — works completely offline):

```bash
python run_pipeline.py
```

Then open **`reports/dashboard.html`** directly in your browser (Chrome, Brave, Edge, Firefox, or Safari).

Run the **segmentation** sample workflow (polygon + LabelMe mask pre-labeling with pixel-level metrics):

```bash
python run_pipeline.py --task segmentation
```

Then open **`reports/segmentation/dashboard.html`**. Run both tasks back-to-back with:

```bash
python run_pipeline.py --task both
```

---

## Usage Guide

### 1. Run Each Stage Individually

```bash
# Stage 1: Generate 6 synthetic sample images, baseline timings, and SHA-256 manifest
python -m src.sample_data

# Stage 2: Pre-label raw images into LabelMe JSON format (data/prelabeled/)
python -m src.prelabel --provider mock

# Stage 3: Human correction step (choose ONE)
python -m src.annotate --simulate-human   # Offline simulated corrections on sample data
python -m src.annotate                    # Interactive labelme GUI + wall-clock timer

# Stage 4: Compute IoU, acceptance rate, and time saved -> JSON & CSV
python -m src.metrics --iou-threshold 0.50 --accept-iou-threshold 0.90

# Stage 5: Build the standalone HTML dashboard
python -m src.dashboard --metrics reports/metrics.json --output reports/dashboard.html
```

### 1b. Run the Segmentation Pipeline (per stage)

```bash
# Generate 4 synthetic segmentation scenes (polygon + mask truth) in data/segmentation/raw/
python -m src.segmentation_data

# Pre-label with the offline segmentation provider (polygon + LabelMe mask shapes)
python -m src.prelabel --provider mock --task segmentation --data-dir data/segmentation

# Human correction (simulated offline; omit --simulate-human for labelme GUI)
# Short form:
python -m src.annotate --simulate-human --task segmentation --data-dir data/segmentation
# Equivalent explicit paths:
python -m src.annotate --simulate-human \
  --raw-dir data/segmentation/raw \
  --prelabeled-dir data/segmentation/prelabeled \
  --corrected-dir data/segmentation/corrected \
  --truth data/segmentation/sample_meta/segmentation_truth.json

# Metrics with pixel-level semantic segmentation (mIoU, Dice, pixel accuracy)
python -m src.metrics --task segmentation \
  --data-dir data/segmentation --reports-dir reports/segmentation

# Offline segmentation dashboard
python -m src.dashboard --metrics reports/segmentation/metrics.json \
  --output reports/segmentation/dashboard.html
```

> Tip: `python run_pipeline.py --task segmentation` runs all of the above in one command using the exact defaults shown.

### 2. Interactive Human Correction with `labelme`

Once `labelme` is installed:

```bash
python run_pipeline.py --interactive
```

What happens automatically:
1. Pre-labeled JSONs are copied from `data/prelabeled/` into `data/corrected/`.
2. Each original image in `data/raw/` opens read-only in `labelme` with `--output data/corrected/<name>.json`.
3. Closing `labelme` records the elapsed wall-clock duration in `data/corrected/correction_times.json` with `"source": "interactive"`.
4. `metrics.py` and `dashboard.py` regenerate all reports and confirm `data/raw/manifest.json` is unchanged.

### 3. CLI Options (`run_pipeline.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--task` | `detection` | `detection` (annotation boxes/polygons), `segmentation` (polygon + mask shapes with semantic metrics), or `both`. |
| `--data-dir` | `data` (`data/segmentation` for segmentation) | Root directory containing `raw/`, `prelabeled/`, and `corrected/`. |
| `--reports-dir` | `reports` (`reports/segmentation` for segmentation) | Output directory for `metrics.json`, `metrics.csv`, and `dashboard.html`. |
| `--provider` | `mock` | Registered pre-label provider name from `build_provider(...)` (`mock` or `mock-seg`). |
| `--interactive` | `False` | Launch `labelme` GUI for manual corrections instead of simulation. |
| `--force-sample` | `False` | Explicitly regenerate synthetic sample data in `data/raw/`. |
| `--iou-threshold` | `0.50` | Minimum IoU required to match an AI shape with a human shape. |
| `--accept-iou-threshold` | `0.90` | Minimum IoU (same label) to count an AI shape as `accepted` without edits. |

---

## Segmentation Mode

`prelabel-pipeline` supports instance-level segmentation shapes and pixel-level semantic segmentation evaluation in addition to bounding boxes/polygons:

- **Supported LabelMe shapes:** `rectangle`, `polygon`, and `mask`.
- **LabelMe mask format:** `shape_type: "mask"`, exactly two frame-corner `points` (`[[x0, y0], [x1, y1]]`), and `mask` as a base64-encoded PNG (0/255 or 0/1 single-channel; both are handled and normalized). This matches LabelMe's native mask representation, so masks round-trip through `labelme` and can be converted to polygons there.
- **Mask ↔ polygon interoperability:** `make_mask_shape_from_polygon(...)` in `src/segmentation.py` converts any polygon/rectangle truth to a tight LabelMe mask shape, and IoU between a mask and a polygon/rectangle rasterizes both on a shared canvas.
- **Instance metrics:** masks participate in the same greedy IoU matching and `accepted / edited / relabeled / rejected / added` taxonomy as boxes and polygons.
- **Semantic metrics:** with `--task segmentation` (or `include_segmentation=True`), every image gets a semantic label map built from its polygon/rectangle/mask shapes and compared against the human-corrected map:
  - **Pixel Accuracy** — fraction of all image pixels with matching class labels.
  - **mIoU** — mean per-class pixel IoU over all foreground classes present in either map.
  - **Mean Dice (F1)** — mean per-class `2·TP / (2·TP + FP + FN)`.
  - **Frequency-weighted IoU** — per-class IoU weighted by ground-truth pixel count.
  - **Per-class stats** — IoU, Dice, precision, recall, GT pixels, predicted pixels.
- **Reports:** segmentation runs write `metrics.json` (including `task: "segmentation"`, per-image `segmentation` blocks, and dataset `segmentation_summary`), `metrics.csv` (adds `seg_miou`, `seg_mean_dice`, `seg_pixel_accuracy` columns), and an offline dashboard with semantic KPI cards, an mIoU/Dice per-image chart, a per-class table, and extra per-image columns.
- **Synthetic sample data:** `python -m src.segmentation_data` generates 4 deterministic scenes (`seg_01.png`–`seg_04.png`) with ground truth in both polygon and mask form, plus `manual_baseline.json` and a SHA-256 `manifest.json` under `data/segmentation/raw/`. The default `mock-seg` provider injects realistic errors: shifted polygons/masks, a missed car instance, a mislabeled tree (`tree → person`), and a hallucinated person mask.
- **Immutability:** the segmentation pipeline enforces the exact same read-only manifest verification on `data/segmentation/raw/`.

```bash
# Run segmentation sample pipeline (defaults: data/segmentation + reports/segmentation)
python run_pipeline.py --task segmentation

# Run detection/annotation and segmentation together
python run_pipeline.py --task both
```

---

## Sample Output Results

Output from the included 6-image synthetic sample dataset (`reports/metrics.csv`):

| Image | AI / Human | Accepted | Edited | Relabeled | Rejected (FP) | Added (FN) | Accept Rate | Mean IoU | Baseline | Corrected | Time Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `scene_01.png` | 3 / 3 | 2 | 1 | 0 | 0 | 0 | 66.7% | 0.885 | 72.0s | 16.5s | **55.5s (77.1%)** |
| `scene_02.png` | 3 / 4 | 2 | 1 | 0 | 0 | 1 | 66.7% | 0.960 | 88.0s | 34.0s | **54.0s (61.4%)** |
| `scene_03.png` | 4 / 3 | 1 | 1 | 1 | 1 | 0 | 25.0% | 0.856 | 64.0s | 38.5s | **25.5s (39.8%)** |
| `scene_04.png` | 4 / 5 | 3 | 1 | 0 | 0 | 1 | 75.0% | 0.918 | 95.0s | 29.0s | **66.0s (69.5%)** |
| `scene_05.png` | 3 / 2 | 2 | 0 | 0 | 1 | 0 | 66.7% | 1.000 | 56.0s | 14.0s | **42.0s (75.0%)** |
| `scene_06.png` | 4 / 4 | 2 | 2 | 0 | 0 | 0 | 50.0% | 0.902 | 80.0s | 23.5s | **56.5s (70.6%)** |
| **Total / Mean** | **21 / 21** | **12** | **6** | **1** | **2** | **2** | **57.1%** | **0.918** | **455.0s** | **155.5s** | **299.5s (65.8%)** |

Output from the included 4-image synthetic **segmentation** sample dataset (`reports/segmentation/metrics.csv`):

| Image | AI / Human | Accepted | Edited | Relabeled | Rejected (FP) | Added (FN) | Accept Rate | Mean IoU | Seg mIoU | Dice | Pixel Acc | Time Saved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `seg_01.png` | 4 / 4 | 3 | 1 | 0 | 0 | 0 | 75.0% | 0.939 | 0.937 | 0.965 | 98.8% | **91.5s (83.2%)** |
| `seg_02.png` | 3 / 4 | 2 | 0 | 1 | 0 | 1 | 66.7% | 1.000 | 0.319 | 0.359 | 85.1% | **63.0s (66.3%)** |
| `seg_03.png` | 6 / 5 | 4 | 1 | 0 | 1 | 0 | 66.7% | 0.942 | 0.866 | 0.921 | 96.4% | **79.0s (65.8%)** |
| `seg_04.png` | 4 / 4 | 3 | 1 | 0 | 0 | 0 | 75.0% | 0.975 | 0.975 | 0.987 | 98.8% | **81.0s (77.1%)** |
| **Total / Mean** | **17 / 17** | **12** | **3** | **1** | **1** | **1** | **70.6%** | **0.958** | **0.743** | **0.843** | **94.8%** | **314.5s (73.1%)** |

Per-class semantic results across the segmentation sample (micro-aggregated pixels): `car` IoU 0.699 / Dice 0.823, `person` 0.552 / 0.711, `road` 0.986 / 0.993, `tree` 0.734 / 0.847.

---

## Metric Definitions

Shapes are paired per image using **greedy highest-IoU matching** (same-label pass first, then cross-label pass for relabels):

| Metric | Definition / Formula |
| :--- | :--- |
| **Accepted (`accepted`)** | Same label and $\text{IoU} \ge 0.90$ (`--accept-iou-threshold`). Kept as-is by the human reviewer. |
| **Edited (`edited`)** | Same label and $0.50 \le \text{IoU} < 0.90$. Human adjusted box/polygon geometry. |
| **Relabeled (`relabeled`)** | Different label and $\text{IoU} \ge 0.50$. Geometry was right, class label was corrected. |
| **Rejected (`rejected`)** | Unmatched AI shape — false positive deleted by the human annotator. |
| **Added (`added`)** | Unmatched human shape — missed object drawn from scratch. |
| **Acceptance Rate** | $\text{accepted} / \text{total\_ai\_shapes}$ |
| **Match Rate (Kept)** | $(\text{accepted} + \text{edited}) / \text{total\_ai\_shapes}$ |
| **Mean IoU** | Mean IoU across matched same-label shapes (`accepted + edited`). Reports also include `mean_geo_iou_including_relabels`. |
| **Time Saved (sec & %)** | Paired sum of $\text{baseline\_sec} - \text{corrected\_sec}$ across images having **both** valid timings. |
| **Mask IoU** | LabelMe `mask` shapes (decoded from base64 PNG, placed at their frame origin) and polygon/rectangle shapes are rasterized on a shared union-bounded canvas (capped at 2048 px per side) before computing IoU. |
| **Semantic Pixel Accuracy** | $\text{correctly labeled pixels} / \text{total image pixels}$, where each pixel takes the foreground class of the topmost shape covering it (0 = background). |
| **Semantic mIoU** | Mean over foreground classes present in either AI or human label maps of $\text{TP} / (\text{TP} + \text{FP} + \text{FN})$ at pixel level. |
| **Semantic Mean Dice** | Mean over foreground classes of $2\text{TP} / (2\text{TP} + \text{FP} + \text{FN})$ (equivalently $2\,\text{IoU}/(1+\text{IoU})$ per class). |
| **Frequency-Weighted IoU** | $\sum_c w_c \cdot \text{IoU}_c$ with $w_c = \text{GT pixels}_c / \sum_k \text{GT pixels}_k$. |

---

## Plugging in a Real Vision Model

The pre-labeling stage is decoupled via the `PrelabelProvider` abstract class in [`src/prelabel.py`](src/prelabel.py):

```python
from pathlib import Path
from src.io_utils import make_labelme_shape
from src.prelabel import PrelabelProvider

class MyDetectorProvider(PrelabelProvider):
    name = "my-detector"

    def predict(self, image_path: Path, width: int, height: int) -> list[dict]:
        # Run your model (YOLO, GroundingDINO, SAM, VLM API, etc.) here
        return [
            make_labelme_shape("person", "rectangle", [[120, 40], [280, 390]]),
        ]
```

Register your provider inside `build_provider(...)` in [`src/prelabel.py`](src/prelabel.py) and run:

```bash
python run_pipeline.py --provider my-detector --interactive
```

### Segmentation / Mask Provider Example

For segmentation, return `polygon` shapes and/or LabelMe `mask` shapes (e.g. from SAM, YOLO-seg, or Mask R-CNN):

```python
from pathlib import Path
from src.prelabel import PrelabelProvider
from src.segmentation import make_mask_shape_from_polygon
from src.io_utils import make_labelme_shape

class MySegmenterProvider(PrelabelProvider):
    name = "my-segmenter"

    def predict(self, image_path: Path, width: int, height: int) -> list[dict]:
        polygon = [[120, 40], [280, 48], [270, 390], [130, 380]]
        return [
            make_labelme_shape("person", "polygon", polygon),
            # Or emit a LabelMe mask shape (base64 PNG + frame-corner points):
            make_mask_shape_from_polygon("person", polygon),
        ]
```

Then register it in `build_provider(...)` (for example as `"my-segmenter"`) and run `python run_pipeline.py --task segmentation --provider my-segmenter --interactive`, or call `run_all(..., task="segmentation")` directly.

---

## Input Immutability & Data Safety

Original inputs are protected by three safeguards:

1. **Separated directories:** `data/raw/` is read-only; AI drafts go to `data/prelabeled/`, human edits go to `data/corrected/`, and reports go to `reports/`.
2. **Overwrite refusal:** `sample_data.py` refuses to overwrite a non-empty `data/raw/` directory unless `--force` is explicitly provided.
3. **SHA-256 verification:** `data/raw/manifest.json` records hashes for every original file. `prelabel.py`, `annotate.py`, and `run_pipeline.py` verify these hashes before and after execution and raise `ImmutabilityError` if any file changes or disappears.

---

## Running Tests

Runs cleanly with Python's built-in `unittest` (or `pytest` if installed):

```bash
python -m unittest discover -s tests -v
```

Test coverage (`51/51` passing: 13 original detection tests + 27 segmentation/mask/semantic tests + 11 static-demo export tests) includes:
- Exact rectangle IoU (identical, reversed corners, partial overlap, disjoint, zero-area degenerate)
- Polygon and rectangle-vs-polygon rasterized IoU; polygon↔mask equivalence, mask-vs-mask shifted/disjoint/overlap IoU, large-mask scaling, and mask-vs-rectangle IoU
- LabelMe mask validation (2 frame points required, non-empty base64 PNG, malformed base64/PNG rejected, 0/1 binary masks normalized) and mask round-trip decoding
- Semantic segmentation metrics against hand-computed confusion matrices (pixel accuracy, mIoU, Dice, precision, recall, frequency-weighted IoU, empty predictions / empty ground truth)
- Semantic rasterization of `polygon`, `rectangle`, and `mask` shapes; negative-origin masks clipped to image bounds; out-of-canvas clipping
- Segmentation sample generation, SHA-256 tamper detection, `--force` regeneration refusal, and CLI
- Deterministic `mock-seg` provider output (polygon + mask shapes, injected errors) and directory pre-labeling
- Mask preservation through `--simulate-human` correction with pre-labeled JSON hashes unchanged
- End-to-end `run_pipeline.py --task segmentation` and `--task both` CLI runs, CSV segmentation columns, and dashboard segmentation sections
- Detection pipeline regression test confirming original KPIs/outputs are unchanged
- Outcome classification (`accepted`, `edited`, `relabeled`, `rejected`, `added`), empty scenes, and negative time-saved values
- Malformed JSON, missing required fields, non-numeric coordinates, unknown providers
- Unsupported shape-type warnings, missing baseline warnings, and zero-baseline division guards
- HTML escaping in dashboard output (XSS-safe filenames, warnings, and class labels)
- Full end-to-end sample run + SHA-256 tamper detection
- Static demo export: metadata/default schema, exact parity between embedded expectations and generated reports, sample/report counts, full pairwise IoU coverage, valid base64 mask PNGs, byte-identical report copies, deterministic rebuilds, CLI exit status, missing-input errors, and freshness of the checked-in `docs/` assets

---

## Troubleshooting

- **`labelme CLI is not installed on PATH`**: Install it with `python -m pip install labelme`, or use `--simulate-human` / omit `--interactive` to run on sample data.
- **`Missing manual baseline time` warning**: Add the image filename key (e.g., `"scene_01.png": 72.0`) under `"images"` in `data/raw/manual_baseline.json`. Missing entries are safely excluded from time-saved totals instead of treated as zero.
- **`Original input file was modified` (`ImmutabilityError`)**: A file inside `data/raw/` changed relative to `data/raw/manifest.json`. Restore the original file before continuing.
- **Skipped shape warnings**: Non-area LabelMe shapes (`point`, `line`, `linestrip`, `circle`) are skipped from IoU calculation with an explicit warning in both `reports/metrics.json` and the dashboard.
- **Mask validation errors (`DataValidationError`)**: LabelMe `mask` shapes must have exactly two frame-corner points and a non-empty base64 PNG `mask` field. Regenerate masks with `labelme`, `make_mask_shape_from_polygon(...)`, or fix malformed base64/PNG data.

---

## Frequently Asked Questions

### How do you measure AI pre-labeling quality in LabelMe?
Compare the AI-generated LabelMe JSON (`data/prelabeled/`) against the human-corrected LabelMe JSON (`data/corrected/`) by matching shapes on class label and **Intersection over Union (IoU)**. This pipeline reports **Acceptance Rate** (`IoU ≥ 0.90`, same label), **Match Rate** (`IoU ≥ 0.50`, same label), **Mean IoU**, plus counts of **relabeled**, **rejected** (false positives), and **added** (missed) shapes.

### How is labeling time saved calculated?
For every image that has both a manual-from-scratch baseline (`manual_baseline.json`) and a recorded AI-assisted correction time (`correction_times.json`), the pipeline computes `baseline_sec - corrected_sec`, sums paired images, and reports both absolute seconds saved and percentage reduction.

### Can I try it without installing anything?

Yes. Open **https://sidtyagi001.github.io/prelabel-pipeline/** to use the browser demo on the bundled synthetic sample data — adjust IoU thresholds, inspect shapes, and download live metrics JSON with no install, sign-up, or API keys. For your own images and real pre-label providers, install and run the Python pipeline locally.

### Does this tool modify my original images or annotations?
No. Original images and baseline files stay in `data/raw/` and are never edited. Every pipeline stage writes to a separate folder and verifies SHA-256 file hashes using `data/raw/manifest.json`.

### Can I run this without installing PyTorch, OpenCV, NumPy, or Node.js?
Yes. The core pipeline, metrics engine, test suite, and offline HTML dashboard run using only the Python standard library and **Pillow**. `labelme` is optional and required only for interactive GUI editing.

### How do I evaluate a real detector like YOLO, GroundingDINO, or SAM?
Subclass `PrelabelProvider` in `src/prelabel.py`, return LabelMe-compatible shape dicts from `predict(image_path, width, height)`, register it in `build_provider(...)`, and invoke `python run_pipeline.py --provider <name> --interactive`.

### Does it work for segmentation, not just bounding boxes?
Yes. The pipeline supports polygon and LabelMe `mask` shapes end to end: segmentation sample generation, pre-labeling (`--task segmentation` / `--provider mock-seg`), mask-preserving human correction, instance-level matching with mask IoU, and pixel-level semantic metrics (mIoU, Dice, pixel accuracy, per-class stats) in JSON, CSV, and the offline HTML dashboard.

### What does `python run_pipeline.py --task both` do?
It runs the original detection/annotation pipeline into `data/` + `reports/`, then the segmentation pipeline into `data/segmentation/` + `reports/segmentation/`, verifying the read-only manifest of each raw input directory. Existing files from previous runs are regenerated from immutable raw inputs; original raw images/baselines are never modified.

---

## Known Limits

- **Sample data & mock model by default:** The built-in `mock` provider reads synthetic metadata from `data/sample_meta/synthetic_truth.json` and injects deterministic errors to demonstrate metrics without downloading ML weights.
- **Simulated timings in default mode:** `manual_baseline.json` and `--simulate-human` timings are illustrative. Interactive timing measures total wall-clock time while `labelme` is open (including pauses).
- **Shape type coverage:** IoU supports `rectangle` (exact continuous area), `polygon` (1-pixel rasterization on a clipped canvas, capped at `2048 px` per side), and `mask` (base64 PNG decoded and rasterized on the same shared canvas, also capped at `2048 px` per side). Other shape types are skipped with a logged warning.
- **Semantic overlap precedence:** Semantic label maps are painted in annotation order, so later shapes win on overlapping pixels (matching LabelMe's topmost-shape convention). Up to 255 foreground classes are supported per image.
- **Matching algorithm:** Uses greedy highest-IoU matching instead of Hungarian optimal assignment; results can differ slightly in densely packed overlapping same-class clusters.
- **Static dashboard:** `reports/dashboard.html` is regenerated on demand rather than served as a live multi-user web app with review queues.
- **Static browser demo limits:** The GitHub Pages demo replays bundled synthetic sample data and precomputed pairwise IoUs; it does not upload images, run a pre-label model, launch LabelMe, or save annotation edits. Rebuild it with `python -m src.demo_export` after changing sample data or reports. Use the installed pipeline for real datasets.
- **Manifest protection level:** SHA-256 verification detects accidental edits during pipeline runs; it does not modify OS-level file permissions.

---

## Related Tools

More open-source computer vision & LabelMe workflow tools by [@Sidtyagi001](https://github.com/Sidtyagi001):

- **[LabelmeUp](https://github.com/Sidtyagi001/LabelmeUp)** — Offline-first centralized image & video annotation platform with FastAPI dashboards and LabelMe batch client.
- **[labelcheck](https://github.com/Sidtyagi001/labelcheck)** — Zero-dependency Python CLI to validate LabelMe JSON datasets and generate HTML QA reports.
- **[CVDatasetconv](https://github.com/Sidtyagi001/CVDatasetconv)** — Convert between LabelMe, COCO, YOLO, and Pascal VOC with per-shape loss reports.
- **[annotation-tracker](https://github.com/Sidtyagi001/annotation-tracker)** — Local-first annotation progress tracker with team dashboards and Excel export.
- **[annota](https://github.com/Sidtyagi001/annota)** — Desktop computer-vision annotation, boolean geometry & dataset QC studio.
- **[cv-folder-sorter](https://github.com/Sidtyagi001/cv-folder-sorter)** — Zero-dependency dataset organizer with SHA-256 deduplication and train/val leakage detection.

---

## License

Released under the [MIT License](LICENSE) © 2026 Siddharth Tyagi.
