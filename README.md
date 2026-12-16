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

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

All paths, label lists, flag thresholds, and priority weights are stored in [config.yaml](config.yaml).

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

## Testing with Dummy Data

Because Member 1's real field and satellite files may not exist yet, synthetic dummy test fixtures live strictly inside `tests/dummy/` (configured via `tests/dummy/config_dummy.yaml`).

Run Stage 1 validation tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

> **Note:** Dummy data in `tests/dummy/` is strictly for verifying code behavior. Never report accuracy or results obtained on dummy data as real project outcomes.
