"""Stage 3 unit and dummy-pipeline tests for src/link/ (Phase 5 flagging)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config_utils import load_config, validate_flags_csv, validate_photos_geojson
from src.link.flags import (
    _clean_text,
    _is_finite_number,
    cross_check_flags,
    evaluate_row_disagreements,
    generate_flags_table,
    load_samples_safe,
    main,
    merge_photo_predictions_samples,
)


def test_is_finite_number() -> None:
    """Verify _is_finite_number accepts finite floats and rejects None, NaN, and inf."""
    assert _is_finite_number(0.25) is True
    assert _is_finite_number(-1) is True
    assert _is_finite_number(None) is False
    assert _is_finite_number(np.nan) is False
    assert _is_finite_number(np.inf) is False


def test_clean_text() -> None:
    """Verify _clean_text strips whitespace and maps null/NaN values to empty string."""
    assert _clean_text("  farm_pond ") == "farm_pond"
    assert _clean_text(None) == ""
    assert _clean_text(np.nan) == ""


def test_load_samples_safe(tmp_path: Path) -> None:
    """Verify load_samples_safe preserves blank NaN cells while rejecting non-numeric text."""
    csv_ok = tmp_path / "samples_missing.csv"
    csv_ok.write_text(
        "photo_id,date,ndvi,ndwi,mndwi,landuse,ndvi_change,ndwi_change\n"
        "p1,2026-01-10,0.45,-0.10,-0.08,vegetation,,\n",
        encoding="utf-8",
    )
    df = load_samples_safe(csv_ok)
    assert float(df.loc[0, "ndvi"]) == pytest.approx(0.45)
    assert pd.isna(df.loc[0, "ndvi_change"])
    assert pd.isna(df.loc[0, "ndwi_change"])

    csv_bad = tmp_path / "samples_bad.csv"
    csv_bad.write_text(
        "photo_id,date,ndvi,ndwi,mndwi,landuse,ndvi_change,ndwi_change\n"
        "p1,2026-01-10,bad_val,-0.10,-0.08,vegetation,0.0,0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-numeric"):
        load_samples_safe(csv_bad)


def test_merge_photo_predictions_samples() -> None:
    """Verify merge_photo_predictions_samples aligns photos, predictions, and samples by photo_id."""
    photos_df = validate_photos_geojson("tests/dummy/photos.geojson").head(3)
    preds_df = pd.DataFrame(
        [
            {
                "photo_id": "dummy_001",
                "structure": "check_dam",
                "confidence": 0.91,
                "condition": "intact",
                "condition_confidence": 0.88,
            },
            {
                "photo_id": "dummy_002",
                "structure": "farm_pond",
                "confidence": 0.85,
                "condition": "intact",
                "condition_confidence": 0.80,
            },
        ]
    )
    samples_df = pd.DataFrame(
        [
            {
                "photo_id": "dummy_001",
                "date": "2026-01-01",
                "ndvi": 0.10,
                "ndwi": 0.10,
                "mndwi": 0.10,
                "landuse": "water",
                "ndvi_change": 0.0,
                "ndwi_change": 0.0,
            },
            {
                "photo_id": "dummy_001",
                "date": "2026-01-10",
                "ndvi": 0.18,
                "ndwi": 0.22,
                "mndwi": 0.25,
                "landuse": "water",
                "ndvi_change": 0.02,
                "ndwi_change": 0.01,
            },
        ]
    )

    merged = merge_photo_predictions_samples(photos_df, preds_df, samples_df)
    assert len(merged) == 3
    row1 = merged.loc[merged["photo_id"] == "dummy_001"].iloc[0]
    assert row1["sample_date"] == "2026-01-10"
    assert row1["pred_structure"] == "check_dam"
    row3 = merged.loc[merged["photo_id"] == "dummy_003"].iloc[0]
    assert pd.isna(row3["ndvi"])


def test_evaluate_row_disagreements() -> None:
    """Verify config thresholds trigger clear flags and handle partial/all NaN safely."""
    flag_cfg = load_config("tests/dummy/config_dummy.yaml")["flags"]

    # Consistent water row -> 0 flags
    clean_row = pd.Series(
        {
            "photo_id": "p_ok",
            "pred_structure": "check_dam",
            "pred_condition": "intact",
            "confidence": 0.90,
            "condition_confidence": 0.85,
            "ndvi": 0.20,
            "ndwi": 0.20,
            "mndwi": 0.22,
            "ndvi_change": 0.01,
            "ndwi_change": 0.02,
        }
    )
    assert evaluate_row_disagreements(clean_row, flag_cfg) == []

    # Multiple disagreements: water structure with low water indices + silted with ~0 change + low conf
    multi_row = pd.Series(
        {
            "photo_id": "p_multi",
            "pred_structure": "farm_pond",
            "pred_condition": "silted",
            "confidence": 0.45,
            "condition_confidence": 0.80,
            "ndvi": 0.15,
            "ndwi": -0.15,
            "mndwi": -0.12,
            "ndvi_change": 0.01,
            "ndwi_change": -0.01,
        }
    )
    reasons = evaluate_row_disagreements(multi_row, flag_cfg)
    assert len(reasons) == 3
    assert any("water indices are low" in r for r in reasons)
    assert any("minimal change" in r for r in reasons)
    assert any("Low classifier confidence" in r for r in reasons)

    # Partial NaN change values must NOT falsely trigger minimal-change or invent 0.0
    partial_nan_row = pd.Series(
        {
            "photo_id": "p_partial",
            "pred_structure": "trench",
            "pred_condition": "damaged",
            "confidence": 0.85,
            "condition_confidence": 0.82,
            "ndvi": 0.45,
            "ndwi": -0.10,
            "mndwi": -0.08,
            "ndvi_change": np.nan,
            "ndwi_change": np.nan,
        }
    )
    assert evaluate_row_disagreements(partial_nan_row, flag_cfg) == []

    # All-missing satellite row must flag missing measurements rather than guessing
    missing_sat_row = pd.Series(
        {
            "photo_id": "p_nosat",
            "pred_structure": "check_dam",
            "pred_condition": "intact",
            "confidence": 0.90,
            "condition_confidence": 0.90,
            "ndvi": np.nan,
            "ndwi": np.nan,
            "mndwi": np.nan,
            "ndvi_change": np.nan,
            "ndwi_change": np.nan,
        }
    )
    missing_reasons = evaluate_row_disagreements(missing_sat_row, flag_cfg)
    assert len(missing_reasons) == 1
    assert "Missing satellite measurements" in missing_reasons[0]

    # Thresholds come strictly from flag_cfg (changing threshold changes behavior)
    relaxed_cfg = dict(flag_cfg)
    relaxed_cfg["vegetation_min_ndvi"] = 0.01
    low_ndvi_row = pd.Series(
        {
            "photo_id": "p_veg",
            "pred_structure": "trench",
            "pred_condition": "intact",
            "confidence": 0.90,
            "condition_confidence": 0.90,
            "ndvi": 0.05,
            "ndwi": -0.10,
            "mndwi": -0.08,
            "ndvi_change": 0.01,
            "ndwi_change": 0.01,
        }
    )
    assert len(evaluate_row_disagreements(low_ndvi_row, flag_cfg)) == 1
    assert evaluate_row_disagreements(low_ndvi_row, relaxed_cfg) == []


def test_generate_flags_table() -> None:
    """Verify generate_flags_table produces exact (photo_id, reason) columns even when empty."""
    flag_cfg = load_config("tests/dummy/config_dummy.yaml")["flags"]
    empty_merged = pd.DataFrame(
        [
            {
                "photo_id": "p_clean",
                "pred_structure": "trench",
                "pred_condition": "intact",
                "confidence": 0.95,
                "condition_confidence": 0.92,
                "ndvi": 0.50,
                "ndwi": -0.10,
                "mndwi": -0.08,
                "ndvi_change": 0.02,
                "ndwi_change": 0.01,
            }
        ]
    )
    empty_flags = generate_flags_table(empty_merged, flag_cfg)
    assert list(empty_flags.columns) == ["photo_id", "reason"]
    assert empty_flags.empty


def test_cross_check_flags(tmp_path: Path) -> None:
    """Verify cross_check_flags integrates dummy photos.geojson, predictions, and samples into flags.csv."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    repo_root = Path.cwd().resolve()
    photos_df = validate_photos_geojson("tests/dummy/photos.geojson")

    # Build matching predictions table inside tmp_path (simulating Phase 4 output)
    preds_rows = []
    for _, row in photos_df.iterrows():
        cond = row["condition"] if row["condition"] else "intact"
        preds_rows.append(
            {
                "photo_id": row["photo_id"],
                "structure": row["structure"],
                "confidence": 0.88,
                "condition": cond,
                "condition_confidence": 0.84,
            }
        )
    preds_path = tmp_path / "predictions.csv"
    pd.DataFrame(preds_rows).to_csv(preds_path, index=False)

    flags_path = tmp_path / "flags.csv"
    cfg["paths"]["photos_geojson"] = str((repo_root / cfg["paths"]["photos_geojson"]).resolve())
    cfg["paths"]["samples_csv"] = str((repo_root / cfg["paths"]["samples_csv"]).resolve())
    cfg["paths"]["predictions_csv"] = str(preds_path)
    cfg["paths"]["flags_csv"] = str(flags_path)
    cfg_path = tmp_path / "cfg_stage3.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out_path = cross_check_flags(config_path=cfg_path)
    assert out_path == flags_path.resolve()
    flags_df = validate_flags_csv(out_path)
    assert list(flags_df.columns) == ["photo_id", "reason"]

    # Expected flagged dummy photos from tests/dummy/samples.csv planted disagreements
    flagged_ids = set(flags_df["photo_id"])
    assert {"dummy_006", "dummy_010", "dummy_012", "dummy_015"}.issubset(flagged_ids)
    assert "dummy_001" not in flagged_ids


def test_link_main_missing_files_returns_nonzero(tmp_path: Path) -> None:
    """Verify CLI main exits with code 1 when required input files do not exist yet."""
    cfg = load_config("config.yaml")
    cfg["paths"]["photos_geojson"] = str(tmp_path / "missing_photos.geojson")
    cfg_path = tmp_path / "missing_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    exit_code = main(["--config", str(cfg_path)])
    assert exit_code == 1
