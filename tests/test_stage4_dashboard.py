"""Stage 4 unit and integration tests for src/dashboard/ (Phase 6)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_bounds
import yaml

from src.config_utils import load_config, validate_photos_geojson
from src.dashboard.app import create_app, main
from src.dashboard.data_loader import (
    _to_clean_float,
    _to_clean_str,
    compute_priority_score,
    load_dashboard_data,
    rank_sites_for_inspection,
    read_optional_geojson,
)
from src.dashboard.maps import (
    _plot_geojson_vectors,
    add_scale_bar_and_north_arrow,
    build_all_overlays,
    export_all_thematic_maps,
    export_raster_thematic_map,
    export_vector_thematic_map,
    raster_to_overlay_png,
    reproject_raster_to_epsg4326,
)
from src.dashboard.report_pdf import _ascii_safe, _fmt_num, build_top10_pdf
from src.link.flags import cross_check_flags


def _make_stage4_dummy_config(tmp_path: Path) -> Path:
    """Create a complete dummy config inside tmp_path with predictions.csv and flags.csv."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    repo_root = Path.cwd().resolve()

    photos_df = validate_photos_geojson(repo_root / cfg["paths"]["photos_geojson"])
    preds_rows = []
    for idx, (_, row) in enumerate(photos_df.iterrows()):
        cond = row["condition"] if row["condition"] else "intact"
        preds_rows.append(
            {
                "photo_id": row["photo_id"],
                "structure": row["structure"],
                "confidence": 0.45 if idx == 0 else 0.88,
                "condition": cond,
                "condition_confidence": 0.85,
            }
        )
    preds_path = tmp_path / "predictions.csv"
    pd.DataFrame(preds_rows).to_csv(preds_path, index=False)

    flags_path = tmp_path / "flags.csv"
    cfg["paths"]["photos_geojson"] = str((repo_root / cfg["paths"]["photos_geojson"]).resolve())
    cfg["paths"]["photos_dir"] = str((repo_root / cfg["paths"]["photos_dir"]).resolve())
    cfg["paths"]["samples_csv"] = str((repo_root / cfg["paths"]["samples_csv"]).resolve())
    cfg["paths"]["watershed_geojson"] = str((repo_root / cfg["paths"]["watershed_geojson"]).resolve())
    cfg["paths"]["drainage_geojson"] = str((repo_root / cfg["paths"]["drainage_geojson"]).resolve())
    cfg["paths"]["predictions_csv"] = str(preds_path)
    cfg["paths"]["flags_csv"] = str(flags_path)
    cfg["paths"]["reports_dir"] = str((tmp_path / "reports").resolve())
    cfg["paths"]["overlays_dir"] = str((tmp_path / "overlays").resolve())
    cfg["paths"]["enhanced_dir"] = str((tmp_path / "enhanced").resolve())
    for key, val in cfg["paths"]["rasters"].items():
        cfg["paths"]["rasters"][key] = str((repo_root / val).resolve())

    cfg_path = tmp_path / "dummy_dashboard_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    cross_check_flags(config_path=cfg_path)
    return cfg_path


def test_to_clean_float() -> None:
    """Verify _to_clean_float converts valid numbers and maps NaN/None/inf to None."""
    assert _to_clean_float("0.75") == pytest.approx(0.75)
    assert _to_clean_float(None) is None
    assert _to_clean_float(np.nan) is None
    assert _to_clean_float(np.inf) is None


def test_to_clean_str() -> None:
    """Verify _to_clean_str strips strings and converts NaN/None to empty string."""
    assert _to_clean_str(" check_dam ") == "check_dam"
    assert _to_clean_str(None) == ""
    assert _to_clean_str(np.nan) == ""


def test_read_optional_geojson(tmp_path: Path) -> None:
    """Verify read_optional_geojson returns parsed dict when present and None when missing."""
    assert read_optional_geojson(tmp_path / "missing.geojson") is None
    ws = read_optional_geojson(Path("tests/dummy/watershed.geojson"))
    assert ws is not None and len(ws["features"]) == 1


def test_compute_priority_score() -> None:
    """Verify compute_priority_score sums flag, condition, confidence, and change weights."""
    scoring_cfg = load_config("tests/dummy/config_dummy.yaml")["dashboard"]["scoring"]
    record = {
        "flags": ["Low NDWI"],
        "pred_condition": "damaged",
        "hand_condition": "damaged",
        "confidence": 0.40,
        "condition_confidence": 0.80,
        "ndvi_change": -0.25,
        "ndwi_change": 0.02,
    }
    score, reasons = compute_priority_score(record, scoring_cfg)
    assert score == pytest.approx(3.0 + 2.5 + 1.5 + 1.5)
    assert len(reasons) == 4


def test_rank_sites_for_inspection() -> None:
    """Verify rank_sites_for_inspection orders records highest priority first and assigns ranks."""
    scoring_cfg = load_config("tests/dummy/config_dummy.yaml")["dashboard"]["scoring"]
    items = [
        {"photo_id": "p_low", "flags": [], "pred_condition": "intact", "confidence": 0.9, "condition_confidence": 0.9, "ndvi_change": 0.01, "ndwi_change": 0.01},
        {"photo_id": "p_high", "flags": ["flag1"], "pred_condition": "damaged", "confidence": 0.9, "condition_confidence": 0.9, "ndvi_change": 0.01, "ndwi_change": 0.01},
    ]
    ranked = rank_sites_for_inspection(items, scoring_cfg)
    assert [r["photo_id"] for r in ranked] == ["p_high", "p_low"]
    assert [r["rank"] for r in ranked] == [1, 2]


def test_load_dashboard_data(tmp_path: Path) -> None:
    """Verify load_dashboard_data merges dummy inputs and handles missing real files gracefully."""
    cfg_path = _make_stage4_dummy_config(tmp_path)
    data = load_dashboard_data(load_config(cfg_path))
    assert data["is_dummy"] is True
    assert data["has_photos"] is True
    assert data["summary"]["total_photos"] == 24
    assert data["summary"]["flagged_photos"] >= 4

    # Missing real files must return empty records without inventing anything
    real_cfg = load_config("config.yaml")
    missing_data = load_dashboard_data(real_cfg)
    assert missing_data["has_photos"] is False
    assert missing_data["records"] == []
    assert "photos.geojson" in missing_data["missing_files"]


def test_reproject_raster_to_epsg4326(tmp_path: Path) -> None:
    """Verify reproject_raster_to_epsg4326 handles both EPSG:4326 and projected UTM GeoTIFFs."""
    arr, bounds = reproject_raster_to_epsg4326(Path("tests/dummy/rasters/ndvi.tif"))
    assert arr.shape == (20, 20)
    assert bounds[0] < bounds[2] and bounds[1] < bounds[3]

    utm_path = tmp_path / "utm_raster.tif"
    utm_transform = from_bounds(770000, 1425000, 772000, 1427000, 10, 10)
    with rasterio.open(
        utm_path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="float32",
        crs="EPSG:32643",
        transform=utm_transform,
    ) as dst:
        dst.write(np.ones((10, 10), dtype=np.float32) * 0.4, 1)

    rep_arr, rep_bounds = reproject_raster_to_epsg4326(utm_path)
    assert np.isfinite(rep_arr).any()
    assert 70.0 < rep_bounds[0] < 85.0
    assert 5.0 < rep_bounds[1] < 20.0


def test_raster_to_overlay_png(tmp_path: Path) -> None:
    """Verify raster_to_overlay_png creates transparent RGBA PNG and EPSG:4326 Leaflet bounds."""
    out_png = tmp_path / "ndvi.png"
    meta = raster_to_overlay_png(Path("tests/dummy/rasters/ndvi.tif"), out_png, "ndvi")
    assert out_png.is_file()
    assert meta["available"] is True
    assert len(meta["bounds"]) == 2


def test_build_all_overlays(tmp_path: Path) -> None:
    """Verify build_all_overlays produces raster overlays plus the Stage 5 enhanced placeholder."""
    cfg_path = _make_stage4_dummy_config(tmp_path)
    manifest = build_all_overlays(load_config(cfg_path))
    for key in ("landuse", "ndvi", "ndwi", "change"):
        assert manifest[key]["available"] is True
        assert (tmp_path / "overlays" / f"{key}.png").is_file()
    assert manifest["enhanced"]["available"] is False


def test_add_scale_bar_and_north_arrow(tmp_path: Path) -> None:
    """Verify add_scale_bar_and_north_arrow annotates a matplotlib plot without errors."""
    fig, ax = plt.subplots()
    add_scale_bar_and_north_arrow(ax, (77.50, 12.90, 77.52, 12.92))
    assert len(ax.lines) >= 1
    assert len(ax.texts) >= 2
    plt.close(fig)


def test_plot_geojson_vectors() -> None:
    """Verify _plot_geojson_vectors draws watershed and drainage lines and computes bounds."""
    ws = read_optional_geojson(Path("tests/dummy/watershed.geojson"))
    dr = read_optional_geojson(Path("tests/dummy/drainage.geojson"))
    fig, ax = plt.subplots()
    bounds = _plot_geojson_vectors(ax, ws, dr)
    assert bounds is not None
    assert len(ax.lines) == 3
    plt.close(fig)


def test_export_raster_thematic_map(tmp_path: Path) -> None:
    """Verify export_raster_thematic_map creates a readable PNG file with legend and scale bar."""
    ws = read_optional_geojson(Path("tests/dummy/watershed.geojson"))
    out_png = export_raster_thematic_map(
        raster_path=Path("tests/dummy/rasters/landuse.tif"),
        output_png=tmp_path / "landuse_map.png",
        layer_key="landuse",
        title="Land Use Map",
        watershed_geojson=ws,
        is_dummy=True,
    )
    assert out_png.is_file() and out_png.stat().st_size > 1000


def test_export_vector_thematic_map(tmp_path: Path) -> None:
    """Verify export_vector_thematic_map creates interventions and top10 overview PNG maps."""
    cfg_path = _make_stage4_dummy_config(tmp_path)
    data = load_dashboard_data(load_config(cfg_path))
    out_png = export_vector_thematic_map(
        output_png=tmp_path / "top10_overview.png",
        mode="top10",
        title="Top 10 Sites",
        watershed_geojson=data["watershed"],
        drainage_geojson=data["drainage"],
        records=data["ranked_sites"],
        is_dummy=True,
    )
    assert out_png.is_file() and out_png.stat().st_size > 1000


def test_export_all_thematic_maps(tmp_path: Path) -> None:
    """Verify export_all_thematic_maps exports all 7 thematic PNGs on dummy data."""
    cfg_path = _make_stage4_dummy_config(tmp_path)
    exported = export_all_thematic_maps(load_config(cfg_path))
    expected_keys = {"landuse", "ndvi", "ndwi", "change", "drainage", "interventions", "top10_overview"}
    assert set(exported.keys()) == expected_keys
    for path in exported.values():
        assert path.is_file()


def test_fmt_num() -> None:
    """Verify _fmt_num formats numbers cleanly and returns N/A for None."""
    assert _fmt_num(0.1234, 2) == "0.12"
    assert _fmt_num(None) == "N/A"


def test_ascii_safe() -> None:
    """Verify _ascii_safe strips or replaces unsupported characters for FPDF core fonts."""
    assert _ascii_safe("Check dam — intact") == "Check dam ? intact"


def test_build_top10_pdf(tmp_path: Path) -> None:
    """Verify build_top10_pdf generates valid PDFs for both dummy data and missing-real-data state."""
    cfg_path = _make_stage4_dummy_config(tmp_path)
    cfg = load_config(cfg_path)
    data = load_dashboard_data(cfg)
    maps = export_all_thematic_maps(cfg, dashboard_data=data)
    pdf_path = build_top10_pdf(data, tmp_path / "top10.pdf", overview_map_png=maps["top10_overview"])
    assert pdf_path.is_file()
    assert pdf_path.read_bytes().startswith(b"%PDF")

    empty_data = load_dashboard_data(load_config("config.yaml"))
    empty_pdf = build_top10_pdf(empty_data, tmp_path / "empty_top10.pdf")
    assert empty_pdf.is_file() and empty_pdf.read_bytes().startswith(b"%PDF")


def test_flask_app_routes(tmp_path: Path) -> None:
    """Verify all Flask dashboard API, overlay, photo, map-export, and PDF routes respond cleanly."""
    cfg_path = _make_stage4_dummy_config(tmp_path)
    app = create_app(config_path=cfg_path)
    client = app.test_client()

    assert client.get("/health").get_json()["status"] == "ok"

    home = client.get("/")
    assert home.status_code == 200
    assert b"Watershed Geo-Coded Photo Dashboard" in home.data

    api_resp = client.get("/api/data")
    assert api_resp.status_code == 200
    payload = api_resp.get_json()
    assert payload["is_dummy"] is True
    assert len(payload["records"]) == 24
    assert payload["overlays"]["ndvi"]["available"] is True
    assert payload["overlays"]["enhanced"]["available"] is False
    assert "photo_path" not in payload["records"][0]

    first_id = payload["records"][0]["photo_id"]
    assert client.get(f"/api/photos/{first_id}").status_code == 200
    assert client.get("/api/photos/nonexistent_id").status_code == 404
    assert client.get("/overlays/ndvi.png").status_code == 200

    export_resp = client.post("/api/export-maps")
    assert export_resp.status_code == 200
    assert export_resp.get_json()["exported_count"] == 7

    pdf_resp = client.get("/report/top10.pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data.startswith(b"%PDF")


def test_dashboard_main_export_only(tmp_path: Path) -> None:
    """Verify CLI main --export-only generates thematic maps and PDF cleanly."""
    cfg_path = _make_stage4_dummy_config(tmp_path)
    exit_code = main(["--config", str(cfg_path), "--export-only"])
    assert exit_code == 0
    assert (tmp_path / "reports" / "top10_priority_report.pdf").is_file()
    assert (tmp_path / "reports" / "maps" / "ndvi_map.png").is_file()
