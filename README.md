# Geo-Coded Image Interpretation for Watershed Development

College project combining geo-tagged field photography, 10 m–30 m satellite indices, machine-learning photo classification, automated photo-vs-satellite cross-checks, and a Leaflet web dashboard for watershed monitoring.

## Team Split

- **Member 1 (Field, Satellite & GIS)**: Field photos (`src/photos/`), Sentinel-2 / SRISHTI-DRISHTI indices, land-use & drainage layers (`src/satellite/`), `data/photos.geojson`, `data/processed/*.tif`, `data/samples.csv`.
- **Member 2 (ML, Integration, Dashboard & Enhancement)**:
  - Phase 4: Structure and condition classifiers (`src/model/`) producing `data/predictions.csv`.
  - Phase 5 (flags): Photo-vs-satellite disagreement flags (`src/link/`) producing `data/flags.csv`.
  - Phase 6: Flask + Leaflet dashboard, thematic map exports, ranked inspection list, and top-10 PDF report (`src/dashboard/`).
  - Phase 8: Visual-only Sentinel-2 super-resolution enhancement (`src/enhance/`).

## Setup (Python 3.11)

Create and activate a Python 3.11 virtual environment, then install all open-source dependencies (including TensorFlow, geospatial packages, Flask, and `SEN2SR` / `mlstac`):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

All file paths, label lists, flag thresholds, and priority weights are configured in [config.yaml](config.yaml) (for real data) or [tests/dummy/config_dummy.yaml](tests/dummy/config_dummy.yaml) (for dummy testing).

## Agreed Data Formats

All point files use **EPSG:4326** (longitude, latitude). `photo_id` must match identically across every file (for example, the image file name without extension).

| File | Written by | Read by | Required Columns / Properties |
| --- | --- | --- | --- |
| `data/photos.geojson` | Member 1 | Member 2 | `photo_id`, `site_id`, `date`, `lat`, `lon`, `file`, `structure`, `condition` (`condition` may be blank) |
| `data/samples.csv` | Member 1 | Member 2 | `photo_id`, `date`, `ndvi`, `ndwi`, `mndwi`, `landuse`, `ndvi_change`, `ndwi_change` |
| `data/predictions.csv` | Member 2 | Member 2 | `photo_id`, `structure`, `confidence`, `condition`, `condition_confidence` |
| `data/flags.csv` | Member 2 | Member 2 | `photo_id`, `reason` |

### Allowed Label Sets

- **Structure (`structure`)**: `check_dam`, `farm_pond`, `trench`, `drainage_line`, `other`
- **Condition (`condition`)**: `intact`, `damaged`, `silted` (may be blank in `photos.geojson` for unlabelled condition)
- **Land Use (`landuse`)**: `water`, `vegetation`, `crop_or_open`, `built_up`, `barren`

## Sites to Inspect First — Priority Scoring Rule

Each photo/site receives a priority score (`priority_score`) computed from `config.yaml` (`dashboard.scoring`) so officers know which sites to inspect first:

1. **Flagged disagreement (`+3.0`)**: Add `3.0` if `photo_id` has one or more entries in `flags.csv`.
2. **Degraded condition (`+2.5` or `+2.0`)**: Add `2.5` if condition is `damaged`, or `2.0` if condition is `silted` (uses predicted condition when available, falling back to hand label).
3. **Low classifier confidence (`+1.5`)**: Add `1.5` if `min(confidence, condition_confidence) < 0.60` (ignoring missing condition confidence if condition was blank).
4. **Large satellite change (`+1.5`)**: Add `1.5` if `max(|ndvi_change|, |ndwi_change|) >= 0.15`.

Sites are ranked in descending order of `priority_score` (ties broken by higher change magnitude, then lower confidence).

## Running Member 2 Stages (Stages 1–5)

### Option A: Dummy-Data Pipeline (when Member 1's real files are not ready yet)

Dummy fixtures live strictly inside `tests/dummy/` and write outputs only to `tests/dummy/output/`. Never report accuracy or results from dummy data as real project outcomes.

1. **Stage 1 — Regenerate dummy fixtures (optional, already tracked in `tests/dummy/`)**:
   ```powershell
   .\.venv\Scripts\python.exe -m tests.dummy.make_dummy_data
   ```
2. **Stage 2 (Phase 4) — Train dummy structure & condition models and grouped-CV `predictions.csv`**:
   ```powershell
   .\.venv\Scripts\python.exe -m src.model.train --config tests/dummy/config_dummy.yaml --dummy
   ```
3. **Stage 3 (Phase 5) — Cross-check dummy predictions vs. satellite samples into `flags.csv`**:
   ```powershell
   .\.venv\Scripts\python.exe -m src.link.flags --config tests/dummy/config_dummy.yaml
   ```
4. **Stage 5 (Phase 8) — Visually enhance dummy RGB+NIR scene with `SEN2SR` (visual aid only)**:
   ```powershell
   .\.venv\Scripts\python.exe -m src.enhance.superres --config tests/dummy/config_dummy.yaml
   ```
5. **Stage 4 (Phase 6) — Export thematic maps/Top-10 PDF or launch the dashboard (`http://127.0.0.1:5000/`)**:
   ```powershell
   .\.venv\Scripts\python.exe -m src.dashboard.app --config tests/dummy/config_dummy.yaml --export-only
   .\.venv\Scripts\python.exe -m src.dashboard.app --config tests/dummy/config_dummy.yaml --port 5000
   ```

### Option B: Real Project Pipeline (once Member 1 delivers `data/` inputs)

Ensure Member 1's real files (`data/photos.geojson`, `data/raw/photos/`, `data/samples.csv`, `data/watershed.geojson`, `data/drainage.geojson`, and `data/processed/*.tif`) are placed at the paths configured in [config.yaml](config.yaml).

1. **Stage 1 — Verify `config.yaml` and inputs** (automated checks run via `pytest`; missing inputs fail safely without inventing data).
2. **Stage 2 (Phase 4) — Train MobileNetV2 classifiers (split by `site_id`) and generate `data/predictions.csv`**:
   ```powershell
   .\.venv\Scripts\python.exe -m src.model.train --config config.yaml
   ```
3. **Stage 3 (Phase 5) — Generate `data/flags.csv` from `config.yaml` thresholds**:
   ```powershell
   .\.venv\Scripts\python.exe -m src.link.flags --config config.yaml
   ```
4. **Stage 5 (Phase 8) — Visually enhance one clipped Sentinel-2 RGB+NIR scene (never used for NDVI/NDWI/MNDWI)**:
   ```powershell
   .\.venv\Scripts\python.exe -m src.enhance.superres --config config.yaml
   ```
   *(First run downloads `SEN2SRLite` weights via `mlstac` into `models/`; review `reports/enhanced_hallucination_check.png` and `reports/enhanced_hallucination_notes.csv` against field photos.)*
5. **Stage 4 (Phase 6) — Export PNG maps & Top-10 PDF or run the Flask + Leaflet dashboard**:
   ```powershell
   .\.venv\Scripts\python.exe -m src.dashboard.app --config config.yaml --export-only
   .\.venv\Scripts\python.exe -m src.dashboard.app --config config.yaml --port 5000
   ```

## Automated Test Suite (68 Tests)

Run the complete test suite covering all 5 stages (config/schema validation, dummy fixtures, MobileNetV2 site-split training & grouped CV, flagging rules, Flask dashboard/maps/PDF, and `SEN2SR` visual enhancement):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

All **68 tests** run using `tests/dummy/` and temporary directories without touching real `data/`.
