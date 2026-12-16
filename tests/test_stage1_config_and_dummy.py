"""Stage 1 unit tests: config loading, schema validators, and dummy fixture generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import rasterio

from src.config_utils import (
    load_config,
    resolve_project_path,
    validate_csv_schema,
    validate_flags_csv,
    validate_photos_geojson,
    validate_predictions_csv,
    validate_samples_csv,
)
from tests.dummy.make_dummy_data import (
    DUMMY_RECORDS,
    build_all_dummy_fixtures,
    create_dummy_gis_vectors,
    create_dummy_photo,
    create_dummy_photos_geojson,
    create_dummy_rasters,
    create_dummy_samples_csv,
)


def test_load_config(tmp_path: Path) -> None:
    """Verify load_config parses main config and rejects missing required sections."""
    cfg = load_config("config.yaml")
    assert set(["paths", "labels", "model", "flags", "dashboard", "enhance"]).issubset(cfg.keys())
    assert cfg["enhance"]["allow_index_computation"] is False

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("paths: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing sections"):
        load_config(bad_cfg)


def test_resolve_project_path(tmp_path: Path) -> None:
    """Verify relative paths resolve against project root and absolute paths stay intact."""
    rel = resolve_project_path("data/photos.geojson", project_root=tmp_path)
    assert rel == (tmp_path / "data" / "photos.geojson").resolve()

    abs_target = (tmp_path / "custom.txt").resolve()
    assert resolve_project_path(abs_target, project_root=tmp_path) == abs_target


def test_validate_csv_schema(tmp_path: Path) -> None:
    """Verify generic CSV validator enforces required column presence."""
    good = tmp_path / "good.csv"
    pd.DataFrame([{"photo_id": "p1", "val": 1}]).to_csv(good, index=False)
    df = validate_csv_schema(good, ("photo_id", "val"), file_label="test")
    assert list(df["photo_id"]) == ["p1"]

    bad = tmp_path / "bad.csv"
    pd.DataFrame([{"photo_id": "p1"}]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        validate_csv_schema(bad, ("photo_id", "val"), file_label="test")


def test_validate_photos_geojson(tmp_path: Path) -> None:
    """Verify photos.geojson validator parses valid EPSG:4326 records and catches duplicates."""
    df = validate_photos_geojson("tests/dummy/photos.geojson")
    assert len(df) == len(DUMMY_RECORDS)
    assert "site_id" in df.columns
    assert (df["condition"] == "").sum() == 3

    dup_geo = tmp_path / "dup.geojson"
    payload = json.loads(Path("tests/dummy/photos.geojson").read_text(encoding="utf-8"))
    payload["features"][1]["properties"]["photo_id"] = payload["features"][0]["properties"]["photo_id"]
    dup_geo.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate photo_id"):
        validate_photos_geojson(dup_geo)


def test_validate_samples_csv(tmp_path: Path) -> None:
    """Verify samples.csv validator checks agreed columns and numeric satellite fields."""
    df = validate_samples_csv("tests/dummy/samples.csv")
    assert len(df) == len(DUMMY_RECORDS)

    bad = tmp_path / "bad_samples.csv"
    pd.DataFrame(
        [
            {
                "photo_id": "p1",
                "date": "2026-01-10",
                "ndvi": "not_a_number",
                "ndwi": 0.1,
                "mndwi": 0.1,
                "landuse": "water",
                "ndvi_change": 0.0,
                "ndwi_change": 0.0,
            }
        ]
    ).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="non-numeric"):
        validate_samples_csv(bad)


def test_validate_predictions_csv(tmp_path: Path) -> None:
    """Verify predictions.csv validator checks agreed columns and [0, 1] confidence bounds."""
    good = tmp_path / "predictions.csv"
    pd.DataFrame(
        [
            {
                "photo_id": "p1",
                "structure": "check_dam",
                "confidence": 0.85,
                "condition": "intact",
                "condition_confidence": 0.72,
            }
        ]
    ).to_csv(good, index=False)
    df = validate_predictions_csv(good)
    assert float(df.loc[0, "confidence"]) == pytest.approx(0.85)

    bad = tmp_path / "bad_predictions.csv"
    pd.DataFrame(
        [
            {
                "photo_id": "p1",
                "structure": "check_dam",
                "confidence": 1.25,
                "condition": "intact",
                "condition_confidence": 0.72,
            }
        ]
    ).to_csv(bad, index=False)
    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        validate_predictions_csv(bad)


def test_validate_flags_csv(tmp_path: Path) -> None:
    """Verify flags.csv validator checks schema and rejects blank reasons."""
    good = tmp_path / "flags.csv"
    pd.DataFrame([{"photo_id": "p1", "reason": "Low NDWI for farm pond"}]).to_csv(good, index=False)
    df = validate_flags_csv(good)
    assert len(df) == 1

    bad = tmp_path / "bad_flags.csv"
    pd.DataFrame([{"photo_id": "p1", "reason": "   "}]).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="blank"):
        validate_flags_csv(bad)


def test_create_dummy_photo(tmp_path: Path) -> None:
    """Verify create_dummy_photo writes a readable RGB JPEG of requested dimensions."""
    img_path = create_dummy_photo(tmp_path / "sample.jpg", "check_dam", "intact", seed=7, size=(64, 64))
    assert img_path.is_file()
    assert img_path.stat().st_size > 0


def test_create_dummy_photos_geojson(tmp_path: Path) -> None:
    """Verify create_dummy_photos_geojson writes all photos and valid FeatureCollection."""
    out = create_dummy_photos_geojson(tmp_path)
    df = validate_photos_geojson(out)
    assert len(df) == len(DUMMY_RECORDS)
    for filename in df["file"]:
        assert (tmp_path / "photos" / filename).is_file()


def test_create_dummy_samples_csv(tmp_path: Path) -> None:
    """Verify create_dummy_samples_csv generates valid samples matching dummy photo IDs."""
    out = create_dummy_samples_csv(tmp_path)
    df = validate_samples_csv(out)
    assert len(df) == len(DUMMY_RECORDS)


def test_create_dummy_gis_vectors(tmp_path: Path) -> None:
    """Verify create_dummy_gis_vectors writes valid polygon and drainage GeoJSON files."""
    watershed_path, drainage_path = create_dummy_gis_vectors(tmp_path)
    ws = json.loads(watershed_path.read_text(encoding="utf-8"))
    dr = json.loads(drainage_path.read_text(encoding="utf-8"))
    assert ws["features"][0]["geometry"]["type"] == "Polygon"
    assert len(dr["features"]) == 2


def test_create_dummy_rasters(tmp_path: Path) -> None:
    """Verify create_dummy_rasters creates EPSG:4326 GeoTIFF layers and 4-band scene."""
    rasters = create_dummy_rasters(tmp_path)
    assert len(rasters) == 7
    with rasterio.open(tmp_path / "rasters" / "s2_rgbnir.tif") as src:
        assert src.count == 4
        assert str(src.crs) == "EPSG:4326"


def test_build_all_dummy_fixtures(tmp_path: Path) -> None:
    """Verify build_all_dummy_fixtures creates all expected dummy assets in target folder."""
    result = build_all_dummy_fixtures(tmp_path)
    assert Path(result["photos_geojson"]).is_file()
    assert Path(result["samples_csv"]).is_file()
    assert Path(result["watershed_geojson"]).is_file()
    assert Path(result["drainage_geojson"]).is_file()
    assert len(result["rasters"]) == 7


def test_repo_dummy_fixtures_and_config_consistency() -> None:
    """Verify committed config.yaml and tests/dummy/ fixtures align cleanly."""
    dummy_cfg = load_config("tests/dummy/config_dummy.yaml")
    photos_df = validate_photos_geojson(dummy_cfg["paths"]["photos_geojson"])
    samples_df = validate_samples_csv(dummy_cfg["paths"]["samples_csv"])

    assert set(photos_df["photo_id"]) == set(samples_df["photo_id"])
    assert photos_df["site_id"].nunique() >= 5
    for filename in photos_df["file"]:
        assert (Path(dummy_cfg["paths"]["photos_dir"]) / filename).is_file()
    for raster_path in dummy_cfg["paths"]["rasters"].values():
        assert Path(raster_path).is_file()
    assert Path(dummy_cfg["paths"]["watershed_geojson"]).is_file()
    assert Path(dummy_cfg["paths"]["drainage_geojson"]).is_file()
