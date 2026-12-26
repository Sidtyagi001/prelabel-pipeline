<div align="center">

# Pre-Label Pipeline

**Human-in-the-loop AI pre-labeling, LabelMe correction, IoU quality evaluation, and annotation time-saved dashboard — all offline, reproducible, and safe for original datasets.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Format: LabelMe JSON](https://img.shields.io/badge/Format-LabelMe%20JSON-0f766e)](#usage-guide)
[![Dependencies: Pillow](https://img.shields.io/badge/Core%20Deps-Stdlib%20%2B%20Pillow-15803d)](requirements.txt)
[![Tests: 13 Passing](https://img.shields.io/badge/Tests-13%20passing-15803d)](#running-tests)
[![Dashboard: Offline HTML](https://img.shields.io/badge/Dashboard-Offline%20HTML%20%2B%20SVG-0284c7)](#screenshots)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate)](LICENSE)

[Quick Start](#quick-start) · [Screenshots](#screenshots) · [How It Works](#how-it-works) · [Metrics](#metric-definitions) · [Real Model Hook](#plugging-in-a-real-vision-model) · [FAQ](#frequently-asked-questions)

</div>

---

> **TL;DR:** `prelabel-pipeline` is a lightweight Python computer-vision workflow where a vision model pre-labels images into **LabelMe JSON** format, a human annotator reviews and corrects them in **labelme**, and a standalone offline HTML dashboard measures **acceptance rate**, **AI-vs-human IoU** (rectangles and polygons), and **time saved** against a manual baseline—while keeping original input files strictly read-only with SHA-256 verification.

## Screenshots

### Quality & Efficiency Dashboard (`reports/dashboard.html`)

Zero external CDNs, zero web server needed — opens directly in any browser with KPI cards, shape outcome breakdown, per-image IoU/acceptance charts, manual baseline vs. AI-assisted timing comparison, and a full breakdown table.

![Pre-Labeling Quality and Efficiency Dashboard showing 57.1% acceptance rate, 85.7% match rate, 0.918 mean IoU, and 65.8% time saved](docs/screenshots/dashboard.png)

### AI Pre-Labels vs. Human-Corrected LabelMe Annotations

Side-by-side comparison generated directly from the included sample run (`data/raw/`, `data/prelabeled/`, and `data/corrected/`), illustrating polygon offsets, missed objects (FN), class confusion (`cup → bottle`), box shifts, and hallucinated false positives (FP).

![Side-by-side comparison of AI pre-labels and human-corrected LabelMe annotations on synthetic sample scenes](docs/screenshots/annotation-comparison.png)

---

## Table of Contents

- [Why Pre-Label Pipeline?](#why-pre-label-pipeline)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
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
| **LabelMe-Native Output** | Produces standard LabelMe JSON files (`imageData: null`, relative `imagePath`) for rectangles and polygons. |
| **Pluggable Vision Model Hook** | Clean `PrelabelProvider` base class for YOLO, GroundingDINO, SAM, VLMs, or custom REST detectors; ships with an offline `mock` provider for instant testing. |
| **Human-in-the-Loop Wrapper** | Copies pre-labels to a working directory, launches `labelme`, and records wall-clock review time per image (plus `--simulate-human` for headless/CI runs). |
| **Exact & Rasterized IoU** | Exact continuous area IoU for `rectangle` pairs; memory-bounded bounding-box rasterized IoU via Pillow for `polygon` and mixed pairs. |
| **Acceptance & Error Taxonomy** | Tracks `accepted`, `edited`, `relabeled`, `rejected` (FP), and `added` (FN) using configurable IoU thresholds. |
| **Paired Time-Saved Tracking** | Compares `manual_baseline_sec` vs. `corrected_sec` strictly over paired images and warns on missing or zero baselines. |
| **Offline HTML Dashboard** | Self-contained `reports/dashboard.html` with inline SVG charts, responsive layout, HTML escaping, and clear `Sample / Simulated Data` labeling. |
| **Strict Input Immutability** | `data/raw/manifest.json` stores SHA-256 digests and fails loudly if any original input file is altered or removed. |
| **Machine-Readable Reports** | Exports both `reports/metrics.json` (nested shape-level audit) and `reports/metrics.csv` (spreadsheet-ready per-image summary). |
| **Error Handling & Tests** | Validates malformed JSON, missing fields, invalid coordinates, unknown providers, and unsupported shape types (`13/13` tests passing). |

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

---

## Project Structure

```text
prelabel-pipeline/
├── run_pipeline.py                 # End-to-end 5-stage CLI runner
├── requirements.txt                # Core dependency: Pillow>=10.0.0
├── LICENSE                         # MIT License
├── README.md
├── docs/
│   └── screenshots/
│       ├── dashboard.png           # Rendered dashboard screenshot
│       └── annotation-comparison.png # AI vs. human sample comparison
├── src/
│   ├── __init__.py
│   ├── io_utils.py                 # Validation, atomic JSON I/O, SHA-256 manifest guard
│   ├── sample_data.py              # Synthetic scenes + manual_baseline.json generator
│   ├── prelabel.py                 # PrelabelProvider interface + mock detector
│   ├── annotate.py                 # labelme wrapper + --simulate-human mode
│   ├── metrics.py                  # IoU, greedy matching, time-saved engine
│   └── dashboard.py                # Self-contained HTML/SVG dashboard builder
├── tests/
│   └── test_pipeline.py            # 13 unit & integration tests (unittest/pytest)
├── data/
│   ├── raw/                        # Read-only sample images, baseline & manifest.json
│   ├── sample_meta/                # Synthetic metadata (mock/simulation only)
│   ├── prelabeled/                 # AI-generated LabelMe JSONs
│   └── corrected/                  # Human-corrected LabelMe JSONs + timings
└── reports/
    ├── metrics.json                # Full nested metrics & per-shape outcomes
    ├── metrics.csv                 # Per-image summary table for Excel/BI tools
    └── dashboard.html              # Offline interactive-tooltip SVG dashboard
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
| `--data-dir` | `data` | Root directory containing `raw/`, `prelabeled/`, and `corrected/`. |
| `--reports-dir` | `reports` | Output directory for `metrics.json`, `metrics.csv`, and `dashboard.html`. |
| `--provider` | `mock` | Registered pre-label provider name from `build_provider(...)`. |
| `--interactive` | `False` | Launch `labelme` GUI for manual corrections instead of simulation. |
| `--force-sample` | `False` | Explicitly regenerate synthetic sample data in `data/raw/`. |
| `--iou-threshold` | `0.50` | Minimum IoU required to match an AI shape with a human shape. |
| `--accept-iou-threshold` | `0.90` | Minimum IoU (same label) to count an AI shape as `accepted` without edits. |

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

Test coverage (`13/13` passing) includes:
- Exact rectangle IoU (identical, reversed corners, partial overlap, disjoint, zero-area degenerate)
- Polygon and rectangle-vs-polygon rasterized IoU
- Outcome classification (`accepted`, `edited`, `relabeled`, `rejected`, `added`), empty scenes, and negative time-saved values
- Malformed JSON, missing required fields, non-numeric coordinates, unknown providers
- Unsupported shape-type warnings, missing baseline warnings, and zero-baseline division guards
- HTML escaping in dashboard output (XSS-safe filenames/warnings)
- Full end-to-end sample run + SHA-256 tamper detection

---

## Troubleshooting

- **`labelme CLI is not installed on PATH`**: Install it with `python -m pip install labelme`, or use `--simulate-human` / omit `--interactive` to run on sample data.
- **`Missing manual baseline time` warning**: Add the image filename key (e.g., `"scene_01.png": 72.0`) under `"images"` in `data/raw/manual_baseline.json`. Missing entries are safely excluded from time-saved totals instead of treated as zero.
- **`Original input file was modified` (`ImmutabilityError`)**: A file inside `data/raw/` changed relative to `data/raw/manifest.json`. Restore the original file before continuing.
- **Skipped shape warnings**: Non-area LabelMe shapes (`point`, `line`, `linestrip`, `circle`) are skipped from IoU calculation with an explicit warning in both `reports/metrics.json` and the dashboard.

---

## Frequently Asked Questions

### How do you measure AI pre-labeling quality in LabelMe?
Compare the AI-generated LabelMe JSON (`data/prelabeled/`) against the human-corrected LabelMe JSON (`data/corrected/`) by matching shapes on class label and **Intersection over Union (IoU)**. This pipeline reports **Acceptance Rate** (`IoU ≥ 0.90`, same label), **Match Rate** (`IoU ≥ 0.50`, same label), **Mean IoU**, plus counts of **relabeled**, **rejected** (false positives), and **added** (missed) shapes.

### How is labeling time saved calculated?
For every image that has both a manual-from-scratch baseline (`manual_baseline.json`) and a recorded AI-assisted correction time (`correction_times.json`), the pipeline computes `baseline_sec - corrected_sec`, sums paired images, and reports both absolute seconds saved and percentage reduction.

### Does this tool modify my original images or annotations?
No. Original images and baseline files stay in `data/raw/` and are never edited. Every pipeline stage writes to a separate folder and verifies SHA-256 file hashes using `data/raw/manifest.json`.

### Can I run this without installing PyTorch, OpenCV, NumPy, or Node.js?
Yes. The core pipeline, metrics engine, test suite, and offline HTML dashboard run using only the Python standard library and **Pillow**. `labelme` is optional and required only for interactive GUI editing.

### How do I evaluate a real detector like YOLO, GroundingDINO, or SAM?
Subclass `PrelabelProvider` in `src/prelabel.py`, return LabelMe-compatible shape dicts from `predict(image_path, width, height)`, register it in `build_provider(...)`, and invoke `python run_pipeline.py --provider <name> --interactive`.

---

## Known Limits

- **Sample data & mock model by default:** The built-in `mock` provider reads synthetic metadata from `data/sample_meta/synthetic_truth.json` and injects deterministic errors to demonstrate metrics without downloading ML weights.
- **Simulated timings in default mode:** `manual_baseline.json` and `--simulate-human` timings are illustrative. Interactive timing measures total wall-clock time while `labelme` is open (including pauses).
- **Shape type coverage:** IoU supports `rectangle` (exact continuous area) and `polygon` (1-pixel rasterization on a clipped canvas, capped at `2048 px` per side). Other shape types are skipped with a logged warning.
- **Matching algorithm:** Uses greedy highest-IoU matching instead of Hungarian optimal assignment; results can differ slightly in densely packed overlapping same-class clusters.
- **Static dashboard:** `reports/dashboard.html` is regenerated on demand rather than served as a live multi-user web app with review queues.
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
