"""Sentinel-2 RGB+NIR super-resolution enhancement (Phase 8, visual aid only)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

from affine import Affine
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlstac
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject
import sen2sr  # noqa: F401 - verifies sen2sr package availability
import torch

from src.config_utils import DEFAULT_PROJECT_ROOT, load_config, resolve_project_path, validate_photos_geojson
from src.model.dataset import resolve_photo_path

DEFAULT_SEN2SR_MLM_URL = (
    "https://huggingface.co/tacofoundation/sen2sr/resolve/main/"
    "SEN2SRLite/NonReference_RGBN_x4/mlm.json"
)


def assert_visual_only_guard(
    config: dict[str, Any],
    target_path: str | Path | None = None,
) -> None:
    """Enforce Phase 8 rule that enhanced imagery is visual-only and never used for indices."""
    enhance_cfg = config.get("enhance", {})
    if bool(enhance_cfg.get("allow_index_computation", False)):
        raise ValueError(
            "enhance.allow_index_computation must remain false; never compute NDVI/NDWI/MNDWI from enhanced imagery."
        )

    if target_path is not None and "enhanced" in str(target_path).lower():
        raise ValueError(
            f"Refusing index calculation on enhanced imagery path '{target_path}'. "
            "Compute NDVI, NDWI, and MNDWI strictly from original Sentinel-2 bands."
        )


def load_sen2sr_model(
    model_dir: str | Path,
    model_url: str = DEFAULT_SEN2SR_MLM_URL,
    device: str = "cpu",
) -> torch.nn.Module:
    """Download (if needed) and load the pretrained 4-band SEN2SRLite RGB+NIR model via mlstac."""
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    mlm_json = target_dir / "mlm.json"
    if not mlm_json.is_file():
        mlstac.download(file=model_url, output_dir=target_dir)

    model = mlstac.load(target_dir).compiled_model(device=device)
    model.eval()
    return model


def read_rgbnir_scene(
    scene_path: str | Path,
    band_indices: Sequence[int] = (1, 2, 3, 4),
) -> tuple[np.ndarray, dict[str, Any], float]:
    """Read 4-band RGB+NIR Sentinel-2 scene as float32 reflectance in [0, 1] plus profile."""
    path = Path(scene_path)
    if not path.is_file():
        raise FileNotFoundError(f"Sentinel-2 RGB+NIR scene not found: {path}")
    if len(band_indices) != 4:
        raise ValueError(f"Expected 4 band indices (R, G, B, NIR), got {band_indices}")

    with rasterio.open(path) as src:
        if src.count < max(band_indices):
            raise ValueError(
                f"Scene {path} has {src.count} bands, cannot read band indices {band_indices}."
            )
        raw = src.read(list(band_indices)).astype(np.float32)
        profile = dict(src.profile)
        nodata = src.nodata

    if nodata is not None:
        raw = np.where(raw == nodata, 0.0, raw)
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

    max_val = float(np.max(raw)) if raw.size else 0.0
    divisor = 10000.0 if max_val > 1.5 else 1.0
    scaled = np.clip(raw / divisor, 0.0, 1.0).astype(np.float32)
    return scaled, profile, divisor


def super_resolve_array(
    rgbnir: np.ndarray,
    model: Any,
    scale_factor: int = 4,
    tile_size: int = 128,
    overlap: int = 32,
) -> np.ndarray:
    """Super-resolve a (4, H, W) reflectance array using overlapping tiles and exact border cropping."""
    if rgbnir.ndim != 3 or rgbnir.shape[0] != 4:
        raise ValueError(f"Expected (4, H, W) array, got shape {rgbnir.shape}")

    _, height, width = rgbnir.shape
    pad_h = max(tile_size - height, 0)
    pad_w = max(tile_size - width, 0)
    padded = np.pad(rgbnir, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    padded_h, padded_w = padded.shape[1], padded.shape[2]

    step = max(tile_size - overlap, 1)
    y_starts = sorted({min(y, padded_h - tile_size) for y in range(0, padded_h, step)})
    x_starts = sorted({min(x, padded_w - tile_size) for x in range(0, padded_w, step)})

    out_h = padded_h * scale_factor
    out_w = padded_w * scale_factor
    accum = np.zeros((4, out_h, out_w), dtype=np.float32)
    weights = np.zeros((1, out_h, out_w), dtype=np.float32)

    wy = np.hanning(tile_size * scale_factor)
    wx = np.hanning(tile_size * scale_factor)
    tile_weight = np.clip(np.outer(wy, wx), 1e-3, None).astype(np.float32)[None, :, :]

    with torch.no_grad():
        for y0 in y_starts:
            for x0 in x_starts:
                patch = padded[:, y0 : y0 + tile_size, x0 : x0 + tile_size]
                tensor_in = torch.from_numpy(patch).unsqueeze(0).float()
                pred = model(tensor_in).squeeze(0).detach().cpu().numpy().astype(np.float32)

                oy0 = y0 * scale_factor
                ox0 = x0 * scale_factor
                oy1 = oy0 + tile_size * scale_factor
                ox1 = ox0 + tile_size * scale_factor
                accum[:, oy0:oy1, ox0:ox1] += pred * tile_weight
                weights[:, oy0:oy1, ox0:ox1] += tile_weight

    merged = accum / np.maximum(weights, 1e-6)
    cropped = merged[:, : height * scale_factor, : width * scale_factor]
    return np.clip(cropped, 0.0, 1.0).astype(np.float32)


def save_enhanced_geotiff(
    enhanced_arr: np.ndarray,
    source_profile: dict[str, Any],
    output_path: str | Path,
    scale_factor: int = 4,
    source_dtype_scale: float = 10000.0,
) -> Path:
    """Write enhanced 4-band GeoTIFF with updated scale_factor resolution and visual-only metadata."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    src_transform = source_profile["transform"]
    new_transform = src_transform @ Affine.scale(1.0 / scale_factor, 1.0 / scale_factor)

    profile = dict(source_profile)
    profile.update(
        driver="GTiff",
        count=4,
        height=int(enhanced_arr.shape[1]),
        width=int(enhanced_arr.shape[2]),
        transform=new_transform,
    )

    if source_dtype_scale > 1.5 and str(source_profile.get("dtype", "")).startswith("uint16"):
        data_to_write = np.clip(enhanced_arr * source_dtype_scale, 0, 65535).astype(np.uint16)
        profile["dtype"] = "uint16"
    else:
        data_to_write = enhanced_arr.astype(np.float32)
        profile["dtype"] = "float32"

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data_to_write)
        dst.update_tags(
            PURPOSE="VISUAL_AID_ONLY",
            ALLOW_INDEX_COMPUTATION="FALSE",
            SOURCE_NOTE="Enhanced by SEN2SR; never feed into NDVI/NDWI/MNDWI.",
        )
    return out_path


def array_to_rgb_uint8(
    rgbnir: np.ndarray,
    stretch_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Convert (4, H, W) [R, G, B, NIR] reflectance to displayable uint8 RGB using percentile stretch."""
    rgb = np.transpose(rgbnir[:3], (1, 2, 0)).astype(np.float32)
    if stretch_bounds is None:
        lo = np.percentile(rgb, 2, axis=(0, 1))
        hi = np.percentile(rgb, 98, axis=(0, 1))
    else:
        lo, hi = stretch_bounds

    denom = np.where((hi - lo) > 1e-6, hi - lo, 1.0)
    normed = np.clip((rgb - lo) / denom, 0.0, 1.0)
    return (normed * 255).astype(np.uint8), (lo, hi)


def save_side_by_side_png(
    orig_arr: np.ndarray,
    enhanced_arr: np.ndarray,
    output_png: str | Path,
    is_dummy: bool = False,
) -> Path:
    """Save a side-by-side Original vs Enhanced visual comparison PNG."""
    orig_rgb, stretch = array_to_rgb_uint8(orig_arr)
    enh_rgb, _ = array_to_rgb_uint8(enhanced_arr, stretch_bounds=stretch)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(orig_rgb)
    axes[0].set_title(f"Original Sentinel-2 ({orig_arr.shape[2]}x{orig_arr.shape[1]})")
    axes[0].axis("off")

    axes[1].imshow(enh_rgb)
    axes[1].set_title(
        f"Enhanced Visual Aid ({enhanced_arr.shape[2]}x{enhanced_arr.shape[1]} - SEN2SR)"
    )
    axes[1].axis("off")

    banner = " [DUMMY TEST SCENE]" if is_dummy else ""
    fig.suptitle(
        f"Sentinel-2 RGB Enhancement Comparison (Visual Aid Only - Not For Indices){banner}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path = Path(output_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_dashboard_enhanced_overlay(
    enhanced_tif: str | Path,
    overlays_dir: str | Path,
    enhanced_dir: str | Path,
) -> dict[str, Any]:
    """Reproject enhanced RGB bands to EPSG:4326 if needed and write Leaflet overlay + bounds JSON."""
    with rasterio.open(enhanced_tif) as src:
        if src.crs is None or src.crs.to_epsg() == 4326:
            rgb_bands = src.read([1, 2, 3]).astype(np.float32)
            bounds = (
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            )
        else:
            transform, width, height = calculate_default_transform(
                src.crs, "EPSG:4326", src.width, src.height, *src.bounds
            )
            rgb_bands = np.zeros((3, height, width), dtype=np.float32)
            for idx in range(3):
                reproject(
                    source=rasterio.band(src, idx + 1),
                    destination=rgb_bands[idx],
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs="EPSG:4326",
                    resampling=Resampling.bilinear,
                )
            bounds = tuple(float(v) for v in array_bounds(height, width, transform))

    max_val = float(np.max(rgb_bands)) if rgb_bands.size else 0.0
    if max_val > 1.5:
        rgb_bands = rgb_bands / 10000.0
    rgb_uint8, _ = array_to_rgb_uint8(
        np.vstack([rgb_bands, np.zeros((1, rgb_bands.shape[1], rgb_bands.shape[2]), dtype=np.float32)])
    )
    alpha = np.full((rgb_uint8.shape[0], rgb_uint8.shape[1], 1), 215, dtype=np.uint8)
    rgba = np.concatenate([rgb_uint8, alpha], axis=2)

    overlays_path = Path(overlays_dir)
    overlays_path.mkdir(parents=True, exist_ok=True)
    png_path = overlays_path / "enhanced.png"
    Image.fromarray(rgba, mode="RGBA").save(png_path)

    west, south, east, north = bounds
    meta = {
        "bounds": [[south, west], [north, east]],
        "url": "/overlays/enhanced.png",
        "visual_aid_only": True,
    }
    enh_dir = Path(enhanced_dir)
    enh_dir.mkdir(parents=True, exist_ok=True)
    meta_path = enh_dir / "enhanced_overlay.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"png_path": png_path, "meta_path": meta_path, "meta": meta}


def export_hallucination_check(
    orig_tif: str | Path,
    enhanced_tif: str | Path,
    photos_geojson: str | Path,
    photos_dir: str | Path,
    output_png: str | Path,
    output_csv: str | Path,
    max_examples: int = 6,
    is_dummy: bool = False,
) -> tuple[Path, Path]:
    """Export side-by-side field photo vs original vs enhanced patches and a review notes CSV."""
    photos_df = validate_photos_geojson(photos_geojson).head(max_examples)
    orig_arr, _, _ = read_rgbnir_scene(orig_tif)
    enh_arr, _, _ = read_rgbnir_scene(enhanced_tif)
    orig_rgb, stretch = array_to_rgb_uint8(orig_arr)
    enh_rgb, _ = array_to_rgb_uint8(enh_arr, stretch_bounds=stretch)

    with rasterio.open(orig_tif) as src_o, rasterio.open(enhanced_tif) as src_e:
        to_orig = (
            Transformer.from_crs("EPSG:4326", src_o.crs, always_xy=True)
            if src_o.crs is not None and src_o.crs.to_epsg() != 4326
            else None
        )
        to_enh = (
            Transformer.from_crs("EPSG:4326", src_e.crs, always_xy=True)
            if src_e.crs is not None and src_e.crs.to_epsg() != 4326
            else None
        )
        n_rows = len(photos_df)
        fig, axes = plt.subplots(max(n_rows, 1), 3, figsize=(10, 3.1 * max(n_rows, 1)))
        axes_grid = np.atleast_2d(axes)
        notes_rows: list[dict[str, Any]] = []

        for idx, (_, row) in enumerate(photos_df.iterrows()):
            photo_path = resolve_photo_path(row["file"], photos_dir)
            with Image.open(photo_path) as img:
                axes_grid[idx, 0].imshow(img.convert("RGB"))
            axes_grid[idx, 0].set_title(
                f"{row['photo_id']} ({row['site_id']})\n{row['structure']} | {row['condition'] or 'blank'}",
                fontsize=8,
            )
            axes_grid[idx, 0].axis("off")

            xo, yo = to_orig.transform(row["lon"], row["lat"]) if to_orig else (row["lon"], row["lat"])
            xe, ye = to_enh.transform(row["lon"], row["lat"]) if to_enh else (row["lon"], row["lat"])
            r_o, c_o = src_o.index(xo, yo)
            r_e, c_e = src_e.index(xe, ye)
            pad_o = 6
            pad_e = 24
            ro0, ro1 = max(0, r_o - pad_o), min(orig_rgb.shape[0], r_o + pad_o)
            co0, co1 = max(0, c_o - pad_o), min(orig_rgb.shape[1], c_o + pad_o)
            re0, re1 = max(0, r_e - pad_e), min(enh_rgb.shape[0], r_e + pad_e)
            ce0, ce1 = max(0, c_e - pad_e), min(enh_rgb.shape[1], c_e + pad_e)

            axes_grid[idx, 1].imshow(orig_rgb[ro0:ro1, co0:co1] if ro1 > ro0 and co1 > co0 else orig_rgb)
            axes_grid[idx, 1].set_title("Original Scene Patch", fontsize=8)
            axes_grid[idx, 1].axis("off")

            axes_grid[idx, 2].imshow(enh_rgb[re0:re1, ce0:ce1] if re1 > re0 and ce1 > ce0 else enh_rgb)
            axes_grid[idx, 2].set_title("Enhanced Patch (Check Hallucinations)", fontsize=8)
            axes_grid[idx, 2].axis("off")

            notes_rows.append(
                {
                    "photo_id": row["photo_id"],
                    "site_id": row["site_id"],
                    "structure": row["structure"],
                    "condition": row["condition"],
                    "visual_check_status": "pending_human_review",
                    "hallucinated_detail_notes": "",
                }
            )

    banner = " [DUMMY TEST]" if is_dummy else ""
    fig.suptitle(
        f"Field Photo vs Original vs SEN2SR Enhanced (Hallucination Inspection){banner}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    png_out = Path(output_png)
    png_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_out, dpi=150)
    plt.close(fig)

    csv_out = Path(output_csv)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(notes_rows).to_csv(csv_out, index=False)
    return png_out, csv_out


def enhance_sentinel2_scene(
    config_path: str | Path = "config.yaml",
    project_root: str | Path | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    """Enhance the configured clipped Sentinel-2 RGB+NIR scene and export visual aids only."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    config = load_config(resolve_project_path(config_path, root))
    assert_visual_only_guard(config)

    paths_cfg = config["paths"]
    enhance_cfg = config["enhance"]
    scale_factor = int(enhance_cfg.get("scale_factor", 4))
    is_dummy = "dummy" in str(config_path).lower()

    scene_path = resolve_project_path(paths_cfg["rasters"]["rgb_nir_scene"], root)
    orig_arr, profile, dtype_scale = read_rgbnir_scene(scene_path)

    if model is None:
        models_dir = resolve_project_path(paths_cfg["models_dir"], root)
        model = load_sen2sr_model(models_dir / "SEN2SRLite_NonReference_RGBN_x4")

    enhanced_arr = super_resolve_array(orig_arr, model=model, scale_factor=scale_factor)

    enhanced_dir = resolve_project_path(paths_cfg["enhanced_dir"], root)
    reports_dir = resolve_project_path(paths_cfg["reports_dir"], root)
    overlays_dir = resolve_project_path(paths_cfg["overlays_dir"], root)

    enhanced_tif = save_enhanced_geotiff(
        enhanced_arr,
        source_profile=profile,
        output_path=enhanced_dir / "enhanced_rgbnir.tif",
        scale_factor=scale_factor,
        source_dtype_scale=dtype_scale,
    )
    metadata_path = enhanced_dir / "enhanced_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model_name": enhance_cfg.get("model_name", "SEN2SR"),
                "scale_factor": scale_factor,
                "source_scene": str(scene_path),
                "enhanced_geotiff": str(enhanced_tif),
                "visual_aid_only": True,
                "allow_index_computation": False,
                "is_dummy": is_dummy,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    side_by_side_png = save_side_by_side_png(
        orig_arr,
        enhanced_arr,
        reports_dir / "enhanced_side_by_side.png",
        is_dummy=is_dummy,
    )
    overlay_info = write_dashboard_enhanced_overlay(
        enhanced_tif=enhanced_tif,
        overlays_dir=overlays_dir,
        enhanced_dir=enhanced_dir,
    )

    result: dict[str, Any] = {
        "is_dummy": is_dummy,
        "enhanced_tif": enhanced_tif,
        "metadata_json": metadata_path,
        "side_by_side_png": side_by_side_png,
        "overlay_png": overlay_info["png_path"],
        "overlay_json": overlay_info["meta_path"],
    }

    photos_geojson = resolve_project_path(paths_cfg["photos_geojson"], root)
    photos_dir = resolve_project_path(paths_cfg["photos_dir"], root)
    if photos_geojson.is_file():
        hall_png, hall_csv = export_hallucination_check(
            orig_tif=scene_path,
            enhanced_tif=enhanced_tif,
            photos_geojson=photos_geojson,
            photos_dir=photos_dir,
            output_png=reports_dir / "enhanced_hallucination_check.png",
            output_csv=reports_dir / "enhanced_hallucination_notes.csv",
            is_dummy=is_dummy,
        )
        result["hallucination_png"] = hall_png
        result["hallucination_csv"] = hall_csv

    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Phase 8 Sentinel-2 super-resolution enhancement."""
    parser = argparse.ArgumentParser(
        description="Enhance Sentinel-2 RGB+NIR scene visually with SEN2SR (Phase 8)."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration (default: config.yaml).",
    )
    args = parser.parse_args(argv)

    try:
        res = enhance_sentinel2_scene(config_path=args.config)
    except FileNotFoundError as exc:
        print(f"[INFO] Missing required Sentinel-2 scene: {exc}")
        print(
            "[INFO] Wait for Member 1's clipped RGB+NIR GeoTIFF or pass --config tests/dummy/config_dummy.yaml for dummy testing."
        )
        return 1

    print(f"Enhanced visual GeoTIFF written to: {res['enhanced_tif']}")
    print(f"Side-by-side comparison PNG written to: {res['side_by_side_png']}")
    print(f"Dashboard enhanced overlay written to: {res['overlay_png']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
