"""Dashboard data integration and site-inspection priority scoring (Phase 6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config_utils import (
    DEFAULT_PROJECT_ROOT,
    resolve_project_path,
    validate_flags_csv,
    validate_photos_geojson,
    validate_predictions_csv,
)
from src.link.flags import load_samples_safe, merge_photo_predictions_samples
from src.model.dataset import resolve_photo_path


def _to_clean_float(value: Any) -> float | None:
    """Convert numeric values to plain Python float, mapping NaN/None to None."""
    if value is None or pd.isna(value):
        return None
    num = float(value)
    return num if np.isfinite(num) else None


def _to_clean_str(value: Any) -> str:
    """Convert values to stripped strings, mapping NaN/None to empty string."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def read_optional_geojson(path: Path) -> dict[str, Any] | None:
    """Read a GeoJSON file if it exists on disk, otherwise return None."""
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or "features" not in payload:
        raise ValueError(f"Invalid GeoJSON structure in {path}")
    return payload


def compute_priority_score(
    record: dict[str, Any],
    scoring_cfg: dict[str, Any],
) -> tuple[float, list[str]]:
    """Score a photo site for inspection priority using the README rule and config.yaml weights."""
    score = 0.0
    reasons: list[str] = []

    flags = record.get("flags") or []
    if flags:
        weight = float(scoring_cfg["flag_weight"])
        score += weight
        reasons.append(f"+{weight:.1f} flagged ({len(flags)})")

    condition = record.get("pred_condition") or record.get("hand_condition") or ""
    if condition == "damaged":
        weight = float(scoring_cfg["damaged_weight"])
        score += weight
        reasons.append(f"+{weight:.1f} damaged")
    elif condition == "silted":
        weight = float(scoring_cfg["silted_weight"])
        score += weight
        reasons.append(f"+{weight:.1f} silted")

    conf_thresh = float(scoring_cfg["low_confidence_threshold"])
    conf_values = [
        c for c in (record.get("confidence"), record.get("condition_confidence")) if c is not None
    ]
    if conf_values and min(conf_values) < conf_thresh:
        weight = float(scoring_cfg["low_confidence_weight"])
        score += weight
        reasons.append(f"+{weight:.1f} low confidence ({min(conf_values):.2f})")

    change_thresh = float(scoring_cfg["large_change_threshold"])
    change_values = [
        abs(v)
        for v in (record.get("ndvi_change"), record.get("ndwi_change"))
        if v is not None
    ]
    if change_values and max(change_values) >= change_thresh:
        weight = float(scoring_cfg["large_change_weight"])
        score += weight
        reasons.append(f"+{weight:.1f} large change ({max(change_values):.2f})")

    return round(score, 2), reasons


def rank_sites_for_inspection(
    records: list[dict[str, Any]],
    scoring_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compute priority scores for all photo sites and return them sorted highest-first."""
    ranked: list[dict[str, Any]] = []
    for rec in records:
        enriched = dict(rec)
        score, score_reasons = compute_priority_score(enriched, scoring_cfg)
        enriched["priority_score"] = score
        enriched["score_reasons"] = score_reasons
        ranked.append(enriched)

    def _sort_key(item: dict[str, Any]) -> tuple[float, float, float, str]:
        changes = [
            abs(v) for v in (item.get("ndvi_change"), item.get("ndwi_change")) if v is not None
        ]
        max_change = max(changes) if changes else 0.0
        confs = [
            c for c in (item.get("confidence"), item.get("condition_confidence")) if c is not None
        ]
        min_conf = min(confs) if confs else 1.0
        return (-item["priority_score"], -max_change, min_conf, item["photo_id"])

    ranked.sort(key=_sort_key)
    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx
    return ranked


def load_dashboard_data(
    config: dict[str, Any],
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load and merge available project data files cleanly without inventing missing data."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    paths_cfg = config["paths"]

    photos_path = resolve_project_path(paths_cfg["photos_geojson"], root)
    photos_dir = resolve_project_path(paths_cfg["photos_dir"], root)
    preds_path = resolve_project_path(paths_cfg["predictions_csv"], root)
    samples_path = resolve_project_path(paths_cfg["samples_csv"], root)
    flags_path = resolve_project_path(paths_cfg["flags_csv"], root)
    watershed_path = resolve_project_path(paths_cfg["watershed_geojson"], root)
    drainage_path = resolve_project_path(paths_cfg["drainage_geojson"], root)

    is_dummy = "dummy" in str(photos_path).lower()
    missing_files: list[str] = []
    available_files: list[str] = []

    watershed = read_optional_geojson(watershed_path)
    if watershed is None:
        missing_files.append("watershed.geojson")
    else:
        available_files.append("watershed.geojson")

    drainage = read_optional_geojson(drainage_path)
    if drainage is None:
        missing_files.append("drainage.geojson")
    else:
        available_files.append("drainage.geojson")

    if not photos_path.is_file():
        missing_files.append("photos.geojson")
        return {
            "is_dummy": is_dummy,
            "has_photos": False,
            "available_files": available_files,
            "missing_files": missing_files,
            "status_message": (
                "Member 1's photos.geojson is not available yet. "
                "No maps, photos, or predictions are fabricated."
            ),
            "records": [],
            "ranked_sites": [],
            "watershed": watershed,
            "drainage": drainage,
            "scoring_rule": config["dashboard"]["scoring"],
            "labels": config["labels"],
            "summary": {"total_photos": 0, "flagged_photos": 0, "total_flags": 0},
        }

    available_files.append("photos.geojson")
    photos_df = validate_photos_geojson(photos_path)

    if preds_path.is_file():
        available_files.append("predictions.csv")
        preds_df = validate_predictions_csv(preds_path)
    else:
        missing_files.append("predictions.csv")
        preds_df = pd.DataFrame(
            columns=["photo_id", "structure", "confidence", "condition", "condition_confidence"]
        )

    if samples_path.is_file():
        available_files.append("samples.csv")
        samples_df = load_samples_safe(samples_path)
    else:
        missing_files.append("samples.csv")
        samples_df = pd.DataFrame(
            columns=[
                "photo_id",
                "date",
                "ndvi",
                "ndwi",
                "mndwi",
                "landuse",
                "ndvi_change",
                "ndwi_change",
            ]
        )

    flags_by_photo: dict[str, list[str]] = {}
    total_flags = 0
    if flags_path.is_file():
        available_files.append("flags.csv")
        flags_df = validate_flags_csv(flags_path)
        total_flags = len(flags_df)
        for _, flag_row in flags_df.iterrows():
            pid = _to_clean_str(flag_row["photo_id"])
            flags_by_photo.setdefault(pid, []).append(_to_clean_str(flag_row["reason"]))
    else:
        missing_files.append("flags.csv")

    merged = merge_photo_predictions_samples(photos_df, preds_df, samples_df)
    records: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        photo_id = _to_clean_str(row["photo_id"])
        photo_file = _to_clean_str(row.get("file"))
        try:
            resolved_img = str(resolve_photo_path(photo_file, photos_dir))
            photo_exists = True
        except FileNotFoundError:
            resolved_img = ""
            photo_exists = False

        flags_list = flags_by_photo.get(photo_id, [])
        records.append(
            {
                "photo_id": photo_id,
                "site_id": _to_clean_str(row.get("site_id")),
                "date": _to_clean_str(row.get("photo_date")),
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "file": photo_file,
                "photo_path": resolved_img,
                "photo_exists": photo_exists,
                "photo_url": f"/api/photos/{photo_id}" if photo_exists else None,
                "hand_structure": _to_clean_str(row.get("hand_structure")),
                "hand_condition": _to_clean_str(row.get("hand_condition")),
                "pred_structure": _to_clean_str(row.get("pred_structure")),
                "confidence": _to_clean_float(row.get("confidence")),
                "pred_condition": _to_clean_str(row.get("pred_condition")),
                "condition_confidence": _to_clean_float(row.get("condition_confidence")),
                "ndvi": _to_clean_float(row.get("ndvi")),
                "ndwi": _to_clean_float(row.get("ndwi")),
                "mndwi": _to_clean_float(row.get("mndwi")),
                "landuse": _to_clean_str(row.get("landuse")),
                "ndvi_change": _to_clean_float(row.get("ndvi_change")),
                "ndwi_change": _to_clean_float(row.get("ndwi_change")),
                "flags": flags_list,
                "is_flagged": bool(flags_list),
            }
        )

    ranked_sites = rank_sites_for_inspection(records, config["dashboard"]["scoring"])
    flagged_count = sum(1 for r in ranked_sites if r["is_flagged"])

    return {
        "is_dummy": is_dummy,
        "has_photos": True,
        "available_files": available_files,
        "missing_files": missing_files,
        "status_message": (
            "Loaded with partial inputs; missing: " + ", ".join(missing_files)
            if missing_files
            else "All dashboard inputs loaded."
        ),
        "records": ranked_sites,
        "ranked_sites": ranked_sites,
        "watershed": watershed,
        "drainage": drainage,
        "scoring_rule": config["dashboard"]["scoring"],
        "labels": config["labels"],
        "summary": {
            "total_photos": len(ranked_sites),
            "flagged_photos": flagged_count,
            "total_flags": total_flags,
            "unique_sites": len({r["site_id"] for r in ranked_sites}),
        },
    }
