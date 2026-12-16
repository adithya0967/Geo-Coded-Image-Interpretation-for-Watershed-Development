"""Photo-vs-satellite cross-check flagging module (Phase 5, Member 2)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.config_utils import (
    DEFAULT_PROJECT_ROOT,
    SAMPLES_REQUIRED_COLUMNS,
    load_config,
    resolve_project_path,
    validate_csv_schema,
    validate_flags_csv,
    validate_photos_geojson,
    validate_predictions_csv,
)

SATELLITE_NUMERIC_COLUMNS = (
    "ndvi",
    "ndwi",
    "mndwi",
    "ndvi_change",
    "ndwi_change",
)


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a non-null finite number."""
    if value is None or pd.isna(value):
        return False
    return bool(np.isfinite(float(value)))


def _clean_text(value: Any) -> str:
    """Return stripped text or empty string for null/NaN values."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def load_samples_safe(csv_path: str | Path) -> pd.DataFrame:
    """Validate samples.csv columns and parse satellite metrics while preserving missing NaN values."""
    df = validate_csv_schema(csv_path, SAMPLES_REQUIRED_COLUMNS, file_label="samples.csv")
    df["photo_id"] = df["photo_id"].astype(str).str.strip()

    for col in SATELLITE_NUMERIC_COLUMNS:
        raw_series = df[col]
        converted = pd.to_numeric(raw_series, errors="coerce")
        non_blank = raw_series.notna() & (raw_series.astype(str).str.strip() != "")
        invalid_mask = non_blank & converted.isna()
        if invalid_mask.any():
            raise ValueError(f"Column '{col}' in {csv_path} contains non-numeric text")
        df[col] = converted
    return df


def merge_photo_predictions_samples(
    photos_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    samples_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge photos, model predictions, and satellite samples on photo_id without inventing missing values."""
    photos_clean = photos_df.copy()
    photos_clean["photo_id"] = photos_clean["photo_id"].astype(str).str.strip()
    photos_clean = photos_clean.rename(
        columns={
            "structure": "hand_structure",
            "condition": "hand_condition",
            "date": "photo_date",
        }
    )

    preds_clean = predictions_df.copy()
    preds_clean["photo_id"] = preds_clean["photo_id"].astype(str).str.strip()
    preds_clean = preds_clean.drop_duplicates(subset=["photo_id"], keep="first").rename(
        columns={
            "structure": "pred_structure",
            "condition": "pred_condition",
        }
    )

    samples_clean = samples_df.copy()
    samples_clean["photo_id"] = samples_clean["photo_id"].astype(str).str.strip()
    samples_clean = samples_clean.rename(columns={"date": "sample_date"})
    if samples_clean["photo_id"].duplicated().any():
        date_lookup = dict(zip(photos_clean["photo_id"], photos_clean["photo_date"]))
        samples_clean["_date_match"] = (
            samples_clean["sample_date"].astype(str)
            == samples_clean["photo_id"].map(date_lookup).astype(str)
        )
        samples_clean = (
            samples_clean.sort_values(
                by=["photo_id", "_date_match", "sample_date"],
                ascending=[True, False, False],
            )
            .drop_duplicates(subset=["photo_id"], keep="first")
            .drop(columns=["_date_match"])
        )

    merged = photos_clean.merge(preds_clean, on="photo_id", how="left")
    merged = merged.merge(samples_clean, on="photo_id", how="left")
    return merged.reset_index(drop=True)


def evaluate_row_disagreements(row: pd.Series, flag_cfg: dict[str, Any]) -> list[str]:
    """Identify plain-English disagreements between photo predictions and satellite values for one photo."""
    reasons: list[str] = []

    pred_structure = _clean_text(row.get("pred_structure"))
    pred_condition = _clean_text(row.get("pred_condition"))
    conf_struct = row.get("confidence")
    conf_cond = row.get("condition_confidence")

    ndvi = row.get("ndvi")
    ndwi = row.get("ndwi")
    mndwi = row.get("mndwi")
    ndvi_change = row.get("ndvi_change")
    ndwi_change = row.get("ndwi_change")

    has_any_satellite = any(
        _is_finite_number(val) for val in (ndvi, ndwi, mndwi, ndvi_change, ndwi_change)
    )
    if not has_any_satellite:
        reasons.append(
            "Missing satellite measurements in samples.csv; cannot cross-check photo against satellite indices."
        )

    water_structures = set(flag_cfg["water_structures"])
    water_min_ndwi = float(flag_cfg["water_min_ndwi"])
    water_min_mndwi = float(flag_cfg["water_min_mndwi"])
    if (
        pred_structure in water_structures
        and _is_finite_number(ndwi)
        and _is_finite_number(mndwi)
        and float(ndwi) < water_min_ndwi
        and float(mndwi) < water_min_mndwi
    ):
        reasons.append(
            f"Predicted water structure '{pred_structure}', but satellite water indices are low "
            f"(NDWI={float(ndwi):.2f} < {water_min_ndwi:.2f} and "
            f"MNDWI={float(mndwi):.2f} < {water_min_mndwi:.2f})."
        )

    veg_structures = set(flag_cfg["vegetation_structures"])
    veg_min_ndvi = float(flag_cfg["vegetation_min_ndvi"])
    if (
        pred_structure in veg_structures
        and _is_finite_number(ndvi)
        and float(ndvi) < veg_min_ndvi
    ):
        reasons.append(
            f"Predicted '{pred_structure}', but satellite vegetation index is low "
            f"(NDVI={float(ndvi):.2f} < {veg_min_ndvi:.2f})."
        )

    degraded_conditions = set(flag_cfg["silted_or_damaged_conditions"])
    min_change_degraded = float(flag_cfg["min_expected_change_for_degraded"])
    if (
        pred_condition in degraded_conditions
        and _is_finite_number(ndvi_change)
        and _is_finite_number(ndwi_change)
        and abs(float(ndvi_change)) < min_change_degraded
        and abs(float(ndwi_change)) < min_change_degraded
    ):
        reasons.append(
            f"Predicted condition '{pred_condition}', but satellite buffer shows minimal change "
            f"(|dNDVI|={abs(float(ndvi_change)):.2f} and |dNDWI|={abs(float(ndwi_change)):.2f} "
            f"< {min_change_degraded:.2f})."
        )

    large_change_thresh = float(flag_cfg["large_change_threshold"])
    if pred_condition == "intact":
        large_parts: list[str] = []
        if _is_finite_number(ndvi_change) and abs(float(ndvi_change)) >= large_change_thresh:
            large_parts.append(f"dNDVI={float(ndvi_change):.2f}")
        if _is_finite_number(ndwi_change) and abs(float(ndwi_change)) >= large_change_thresh:
            large_parts.append(f"dNDWI={float(ndwi_change):.2f}")
        if large_parts:
            reasons.append(
                f"Predicted condition 'intact', but satellite shows large change "
                f"({', '.join(large_parts)}; threshold={large_change_thresh:.2f})."
            )

    low_conf_thresh = float(flag_cfg["low_confidence_threshold"])
    low_conf_parts: list[str] = []
    if _is_finite_number(conf_struct) and float(conf_struct) < low_conf_thresh:
        low_conf_parts.append(f"structure={float(conf_struct):.2f}")
    if _is_finite_number(conf_cond) and float(conf_cond) < low_conf_thresh:
        low_conf_parts.append(f"condition={float(conf_cond):.2f}")
    if low_conf_parts:
        reasons.append(
            f"Low classifier confidence ({', '.join(low_conf_parts)} < {low_conf_thresh:.2f}); "
            "inspect photo manually."
        )

    return reasons


def generate_flags_table(
    merged_df: pd.DataFrame,
    flag_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate all merged photo rows and return a flags DataFrame (photo_id, reason)."""
    records: list[dict[str, str]] = []
    for _, row in merged_df.iterrows():
        photo_id = _clean_text(row.get("photo_id"))
        for reason in evaluate_row_disagreements(row, flag_cfg):
            records.append({"photo_id": photo_id, "reason": reason})

    return pd.DataFrame(records, columns=["photo_id", "reason"])


def cross_check_flags(
    config_path: str | Path = "config.yaml",
    project_root: str | Path | None = None,
) -> Path:
    """Read photos.geojson, predictions.csv, and samples.csv, apply config thresholds, and write flags.csv."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    config = load_config(resolve_project_path(config_path, root))

    paths_cfg = config["paths"]
    photos_path = resolve_project_path(paths_cfg["photos_geojson"], root)
    predictions_path = resolve_project_path(paths_cfg["predictions_csv"], root)
    samples_path = resolve_project_path(paths_cfg["samples_csv"], root)
    flags_path = resolve_project_path(paths_cfg["flags_csv"], root)

    photos_df = validate_photos_geojson(photos_path)
    predictions_df = validate_predictions_csv(predictions_path)
    samples_df = load_samples_safe(samples_path)

    merged_df = merge_photo_predictions_samples(photos_df, predictions_df, samples_df)
    flags_df = generate_flags_table(merged_df, config["flags"])

    flags_path.parent.mkdir(parents=True, exist_ok=True)
    flags_df.to_csv(flags_path, index=False)
    validate_flags_csv(flags_path)

    n_flagged_photos = int(flags_df["photo_id"].nunique()) if not flags_df.empty else 0
    print(
        f"Cross-check complete: checked {len(merged_df)} photos, "
        f"wrote {len(flags_df)} flags across {n_flagged_photos} photos to {flags_path}."
    )
    return flags_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for generating photo-vs-satellite flags (Phase 5, Member 2)."""
    parser = argparse.ArgumentParser(
        description="Cross-check predictions.csv against satellite samples.csv and write flags.csv."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration (default: config.yaml).",
    )
    args = parser.parse_args(argv)

    try:
        cross_check_flags(config_path=args.config)
    except FileNotFoundError as exc:
        print(f"[INFO] Missing required input file: {exc}")
        print(
            "[INFO] Ensure Member 1's photos.geojson/samples.csv and Phase 4 predictions.csv exist, "
            "or pass --config tests/dummy/config_dummy.yaml for dummy testing."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
