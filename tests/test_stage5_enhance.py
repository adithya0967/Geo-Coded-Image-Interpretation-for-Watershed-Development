"""Stage 5 unit and integration tests for src/enhance/ (Phase 8)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_bounds
import torch
import yaml

from src.config_utils import load_config
from src.dashboard.maps import build_all_overlays
from src.enhance.superres import (
    array_to_rgb_uint8,
    assert_visual_only_guard,
    enhance_sentinel2_scene,
    export_hallucination_check,
    load_sen2sr_model,
    main,
    read_rgbnir_scene,
    save_enhanced_geotiff,
    save_side_by_side_png,
    super_resolve_array,
    write_dashboard_enhanced_overlay,
)


class _DummyUpsampleSR(torch.nn.Module):
    """Lightweight 4x bilinear module used for fast deterministic unit tests."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample input tensor 4x spatially for unit testing tiling and shapes."""
        return torch.nn.functional.interpolate(
            x, scale_factor=4, mode="bilinear", align_corners=False
        )


def _make_stage5_dummy_config(tmp_path: Path) -> Path:
    """Create a dummy config writing all Stage 5 outputs inside tmp_path."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    repo_root = Path.cwd().resolve()
    cfg["paths"]["photos_geojson"] = str((repo_root / cfg["paths"]["photos_geojson"]).resolve())
    cfg["paths"]["photos_dir"] = str((repo_root / cfg["paths"]["photos_dir"]).resolve())
    cfg["paths"]["samples_csv"] = str((repo_root / cfg["paths"]["samples_csv"]).resolve())
    cfg["paths"]["enhanced_dir"] = str((tmp_path / "enhanced").resolve())
    cfg["paths"]["models_dir"] = str((tmp_path / "models").resolve())
    cfg["paths"]["reports_dir"] = str((tmp_path / "reports").resolve())
    cfg["paths"]["overlays_dir"] = str((tmp_path / "overlays").resolve())
    for key, val in cfg["paths"]["rasters"].items():
        cfg["paths"]["rasters"][key] = str((repo_root / val).resolve())

    cfg_path = tmp_path / "stage5_dummy_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_assert_visual_only_guard() -> None:
    """Verify assert_visual_only_guard blocks index usage or allow_index_computation=True."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    assert_visual_only_guard(cfg)

    bad_cfg = dict(cfg)
    bad_cfg["enhance"] = dict(cfg["enhance"], allow_index_computation=True)
    with pytest.raises(ValueError, match="allow_index_computation"):
        assert_visual_only_guard(bad_cfg)

    with pytest.raises(ValueError, match="Refusing index calculation"):
        assert_visual_only_guard(cfg, target_path="data/processed/enhanced/enhanced_rgbnir.tif")


def test_load_sen2sr_model(tmp_path: Path) -> None:
    """Verify load_sen2sr_model downloads/loads pretrained SEN2SRLite RGBN x4 and runs on 128x128."""
    model = load_sen2sr_model(tmp_path / "sen2sr_cache", device="cpu")
    with torch.no_grad():
        out = model(torch.rand(1, 4, 128, 128))
    assert tuple(out.shape) == (1, 4, 512, 512)


def test_read_rgbnir_scene(tmp_path: Path) -> None:
    """Verify read_rgbnir_scene scales uint16 Sentinel-2 reflectance to [0, 1] float32."""
    arr, profile, divisor = read_rgbnir_scene("tests/dummy/rasters/s2_rgbnir.tif")
    assert arr.shape == (4, 32, 32)
    assert arr.dtype == np.float32
    assert divisor == 10000.0
    assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
    assert profile["count"] == 4

    with pytest.raises(FileNotFoundError):
        read_rgbnir_scene(tmp_path / "missing_scene.tif")


def test_super_resolve_array() -> None:
    """Verify super_resolve_array handles non-square and <128 inputs with exact 4x output shape."""
    model = _DummyUpsampleSR()
    small_rect = np.random.default_rng(1).uniform(0.05, 0.5, size=(4, 30, 45)).astype(np.float32)
    out = super_resolve_array(small_rect, model=model, scale_factor=4)
    assert out.shape == (4, 120, 180)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_save_enhanced_geotiff(tmp_path: Path) -> None:
    """Verify save_enhanced_geotiff updates spatial resolution 4x while preserving outer bounds."""
    orig_arr, profile, divisor = read_rgbnir_scene("tests/dummy/rasters/s2_rgbnir.tif")
    enhanced_arr = np.repeat(np.repeat(orig_arr, 4, axis=1), 4, axis=2)
    out_tif = save_enhanced_geotiff(
        enhanced_arr,
        source_profile=profile,
        output_path=tmp_path / "enhanced_rgbnir.tif",
        scale_factor=4,
        source_dtype_scale=divisor,
    )
    assert out_tif.is_file()
    with rasterio.open("tests/dummy/rasters/s2_rgbnir.tif") as src_o, rasterio.open(out_tif) as src_e:
        assert src_e.width == src_o.width * 4
        assert src_e.height == src_o.height * 4
        assert np.allclose(list(src_e.bounds), list(src_o.bounds), atol=1e-6)
        assert src_e.tags().get("PURPOSE") == "VISUAL_AID_ONLY"
        assert src_e.tags().get("ALLOW_INDEX_COMPUTATION") == "FALSE"


def test_array_to_rgb_uint8() -> None:
    """Verify array_to_rgb_uint8 extracts RGB uint8 image and returns reusable stretch bounds."""
    sample = np.linspace(0.05, 0.45, 4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16)
    rgb, bounds = array_to_rgb_uint8(sample)
    assert rgb.shape == (16, 16, 3)
    assert rgb.dtype == np.uint8
    assert len(bounds) == 2


def test_save_side_by_side_png(tmp_path: Path) -> None:
    """Verify save_side_by_side_png creates a readable original-vs-enhanced PNG comparison."""
    orig = np.random.default_rng(2).uniform(0.05, 0.35, size=(4, 32, 32)).astype(np.float32)
    enh = np.repeat(np.repeat(orig, 4, axis=1), 4, axis=2)
    out_png = save_side_by_side_png(orig, enh, tmp_path / "side_by_side.png", is_dummy=True)
    assert out_png.is_file() and out_png.stat().st_size > 1000


def test_write_dashboard_enhanced_overlay(tmp_path: Path) -> None:
    """Verify write_dashboard_enhanced_overlay handles UTM GeoTIFFs and produces dashboard manifest inputs."""
    utm_tif = tmp_path / "enh_utm.tif"
    utm_transform = from_bounds(770000, 1425000, 772000, 1427000, 32, 32)
    with rasterio.open(
        utm_tif,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=4,
        dtype="float32",
        crs="EPSG:32643",
        transform=utm_transform,
    ) as dst:
        dst.write(np.full((4, 32, 32), 0.25, dtype=np.float32))

    info = write_dashboard_enhanced_overlay(utm_tif, tmp_path / "overlays", tmp_path / "enhanced")
    assert info["png_path"].is_file()
    assert info["meta_path"].is_file()
    meta = json.loads(info["meta_path"].read_text(encoding="utf-8"))
    assert meta["visual_aid_only"] is True
    assert 5.0 < meta["bounds"][0][0] < 20.0


def test_export_hallucination_check(tmp_path: Path) -> None:
    """Verify export_hallucination_check creates photo-vs-original-vs-enhanced sheet and review CSV."""
    orig_arr, profile, divisor = read_rgbnir_scene("tests/dummy/rasters/s2_rgbnir.tif")
    enh_arr = np.repeat(np.repeat(orig_arr, 4, axis=1), 4, axis=2)
    enh_tif = save_enhanced_geotiff(enh_arr, profile, tmp_path / "enh.tif", 4, divisor)

    png_path, csv_path = export_hallucination_check(
        orig_tif="tests/dummy/rasters/s2_rgbnir.tif",
        enhanced_tif=enh_tif,
        photos_geojson="tests/dummy/photos.geojson",
        photos_dir="tests/dummy/photos",
        output_png=tmp_path / "hallucination.png",
        output_csv=tmp_path / "hallucination_notes.csv",
        max_examples=4,
        is_dummy=True,
    )
    assert png_path.is_file()
    notes_df = pd.read_csv(csv_path)
    assert len(notes_df) == 4
    assert (notes_df["visual_check_status"] == "pending_human_review").all()


def test_enhance_sentinel2_scene(tmp_path: Path) -> None:
    """Verify enhance_sentinel2_scene runs end-to-end and activates the dashboard enhanced layer."""
    cfg_path = _make_stage5_dummy_config(tmp_path)
    res = enhance_sentinel2_scene(config_path=cfg_path, model=_DummyUpsampleSR())

    assert res["enhanced_tif"].is_file()
    assert res["metadata_json"].is_file()
    assert res["side_by_side_png"].is_file()
    assert res["overlay_png"].is_file()
    assert res["overlay_json"].is_file()
    assert res["hallucination_png"].is_file()
    assert res["hallucination_csv"].is_file()

    # Dashboard overlay manifest must now activate the enhanced layer
    manifest = build_all_overlays(load_config(cfg_path))
    assert manifest["enhanced"]["available"] is True
    assert manifest["enhanced"]["url"] == "/overlays/enhanced.png"


def test_enhance_main_missing_scene_returns_nonzero(tmp_path: Path) -> None:
    """Verify CLI main returns exit code 1 cleanly when Member 1's RGB+NIR scene is missing."""
    cfg = load_config("config.yaml")
    cfg["paths"]["rasters"]["rgb_nir_scene"] = str(tmp_path / "missing_s2.tif")
    cfg_path = tmp_path / "missing_scene_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert main(["--config", str(cfg_path)]) == 1
