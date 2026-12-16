"""Configuration loading and data-format validation helpers for Member 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import yaml

REQUIRED_CONFIG_SECTIONS = (
    "paths",
    "labels",
    "model",
    "flags",
    "dashboard",
    "enhance",
)

PHOTOS_REQUIRED_FIELDS = (
    "photo_id",
    "site_id",
    "date",
    "lat",
    "lon",
    "file",
    "structure",
    "condition",
)

SAMPLES_REQUIRED_COLUMNS = (
    "photo_id",
    "date",
    "ndvi",
    "ndwi",
    "mndwi",
    "landuse",
    "ndvi_change",
    "ndwi_change",
)

PREDICTIONS_REQUIRED_COLUMNS = (
    "photo_id",
    "structure",
    "confidence",
    "condition",
    "condition_confidence",
)

FLAGS_REQUIRED_COLUMNS = (
    "photo_id",
    "reason",
)

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load a YAML configuration file and verify all required sections exist."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError(f"Config file must parse to a YAML mapping: {path}")

    missing = [key for key in REQUIRED_CONFIG_SECTIONS if key not in config]
    if missing:
        raise ValueError(f"Config file {path} is missing sections: {missing}")
    return config


def resolve_project_path(
    path_value: str | Path,
    project_root: str | Path | None = None,
) -> Path:
    """Resolve a configured file or directory path against the project root."""
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    return (root / candidate).resolve()


def validate_csv_schema(
    csv_path: str | Path,
    required_columns: Sequence[str],
    file_label: str = "CSV",
) -> pd.DataFrame:
    """Read a CSV file and verify that all required columns are present."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"{file_label} file not found: {path}")

    df = pd.read_csv(path, dtype={"photo_id": str})
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"{file_label} {path} is missing columns: {missing}")
    return df


def validate_photos_geojson(geojson_path: str | Path) -> pd.DataFrame:
    """Validate an EPSG:4326 photos GeoJSON file and return its properties table."""
    path = Path(geojson_path)
    if not path.is_file():
        raise FileNotFoundError(f"photos.geojson file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
        raise ValueError(f"{path} must be a GeoJSON FeatureCollection")

    crs_info = payload.get("crs")
    if crs_info is not None:
        crs_name = str(crs_info.get("properties", {}).get("name", ""))
        if "4326" not in crs_name and "CRS84" not in crs_name:
            raise ValueError(f"{path} must use EPSG:4326, got CRS: {crs_name}")

    features = payload.get("features")
    if not isinstance(features, list) or len(features) == 0:
        raise ValueError(f"{path} contains no GeoJSON features")

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, feat in enumerate(features):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point" or len(geom.get("coordinates", [])) < 2:
            raise ValueError(f"Feature {idx} in {path} must have a Point [lon, lat]")

        props = dict(feat.get("properties") or {})
        missing = [field for field in PHOTOS_REQUIRED_FIELDS if field not in props]
        if missing:
            raise ValueError(f"Feature {idx} in {path} missing properties: {missing}")

        photo_id = str(props["photo_id"]).strip()
        site_id = str(props["site_id"]).strip()
        if not photo_id or not site_id:
            raise ValueError(f"Feature {idx} in {path} has empty photo_id or site_id")
        if photo_id in seen_ids:
            raise ValueError(f"Duplicate photo_id '{photo_id}' in {path}")
        seen_ids.add(photo_id)

        lat = float(props["lat"])
        lon = float(props["lon"])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise ValueError(f"Feature '{photo_id}' has out-of-range lat/lon: {lat}, {lon}")

        props["photo_id"] = photo_id
        props["site_id"] = site_id
        props["lat"] = lat
        props["lon"] = lon
        props["condition"] = "" if props["condition"] is None else str(props["condition"]).strip()
        rows.append(props)

    return pd.DataFrame(rows)


def validate_samples_csv(csv_path: str | Path) -> pd.DataFrame:
    """Validate samples.csv schema and ensure satellite index columns are numeric."""
    df = validate_csv_schema(csv_path, SAMPLES_REQUIRED_COLUMNS, file_label="samples.csv")
    numeric_cols = ("ndvi", "ndwi", "mndwi", "ndvi_change", "ndwi_change")
    for col in numeric_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any():
            raise ValueError(f"Column '{col}' in {csv_path} contains non-numeric values")
        df[col] = converted
    return df


def validate_predictions_csv(csv_path: str | Path) -> pd.DataFrame:
    """Validate predictions.csv schema and verify confidence values lie in [0, 1]."""
    df = validate_csv_schema(
        csv_path,
        PREDICTIONS_REQUIRED_COLUMNS,
        file_label="predictions.csv",
    )
    for col in ("confidence", "condition_confidence"):
        converted = pd.to_numeric(df[col], errors="coerce")
        valid_mask = converted.notna()
        out_of_bounds = converted[valid_mask & ((converted < 0.0) | (converted > 1.0))]
        if not out_of_bounds.empty:
            raise ValueError(f"Column '{col}' in {csv_path} must be within [0.0, 1.0]")
        df[col] = converted
    return df


def validate_flags_csv(csv_path: str | Path) -> pd.DataFrame:
    """Validate flags.csv schema and ensure every flagged row has a non-empty reason."""
    df = validate_csv_schema(csv_path, FLAGS_REQUIRED_COLUMNS, file_label="flags.csv")
    if not df.empty:
        empty_photo = df["photo_id"].isna() | (df["photo_id"].astype(str).str.strip() == "")
        empty_reason = df["reason"].isna() | (df["reason"].astype(str).str.strip() == "")
        if empty_photo.any() or empty_reason.any():
            raise ValueError(f"flags.csv {csv_path} contains blank photo_id or reason")
    return df
