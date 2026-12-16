# Project Rules

Project: Geo-Coded Image Interpretation for Watershed Development (college project).
Goal: classify geo-tagged field photos of watershed structures, link each photo to satellite layers, flag disagreements, show results on a web map.

## Rules

- Free, open-source libraries only. Python 3.11.
- Never invent data, labels or accuracy numbers. If data is missing, say so.
- Follow the file formats in the README.
- Split train and test photos by `site_id`, never at random.
- Keep each change small. Explain the plan before editing files.
- One docstring and one test per function.
- Keep data paths in `config.yaml`.
- Do not build Member 1's work (`src/photos/`, `src/satellite/`, `samples.csv` generation). Only build Member 2's work (Phase 4, the flags part of Phase 5, Phase 6, and Phase 8).
- When testing without Member 1's data, use small dummy fixtures in `tests/dummy/` and never report accuracy from dummy data as a real result.
- For photos used in training, generate `data/predictions.csv` using models that did not train on that photo's `site_id` (grouped cross-validation).
- Never delete files without asking the user first.
- For Phase 8 (satellite image enhancement), never feed enhanced images into NDVI, NDWI, or MNDWI calculations, and always check enhanced outputs against field photos for hallucinated detail.
