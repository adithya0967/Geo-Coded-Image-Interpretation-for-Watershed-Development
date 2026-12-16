"""Leaflet PNG overlay generation and printable thematic map exports (Phase 6)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject

from src.config_utils import DEFAULT_PROJECT_ROOT, resolve_project_path

LANDUSE_PALETTE = [
    ("#2b83ba", "water"),
    ("#1a9641", "vegetation"),
    ("#a6d96a", "crop_or_open"),
    ("#d7191c", "built_up"),
    ("#d8b365", "barren"),
]

STRUCTURE_COLORS = {
    "check_dam": "#1f78b4",
    "farm_pond": "#00acc1",
    "trench": "#ff7f00",
    "drainage_line": "#33a02c",
    "other": "#7570b3",
}


def reproject_raster_to_epsg4326(
    raster_path: Path,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Read a single-band GeoTIFF and reproject it to EPSG:4326 if needed."""
    with rasterio.open(raster_path) as src:
        nodata = src.nodata
        if src.crs is None or src.crs.to_epsg() == 4326:
            arr = src.read(1).astype(np.float32)
            if nodata is not None:
                arr = np.where(arr == nodata, np.nan, arr)
            bounds = (
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            )
            return arr, bounds

        transform, width, height = calculate_default_transform(
            src.crs,
            "EPSG:4326",
            src.width,
            src.height,
            *src.bounds,
        )
        dst = np.full((height, width), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=nodata,
            dst_transform=transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
        west, south, east, north = array_bounds(height, width, transform)
        return dst, (float(west), float(south), float(east), float(north))


def raster_to_overlay_png(
    raster_path: Path,
    output_png: Path,
    layer_key: str,
) -> dict[str, Any]:
    """Render a GeoTIFF into a transparent RGBA PNG aligned to EPSG:4326 bounds for Leaflet."""
    arr, (west, south, east, north) = reproject_raster_to_epsg4326(raster_path)
    valid = np.isfinite(arr)

    if layer_key == "landuse":
        cmap = ListedColormap([hex_c for hex_c, _ in LANDUSE_PALETTE])
        norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)
        rgba_float = cmap(norm(np.where(valid, arr, 1.0)))
    elif layer_key == "ndvi":
        cmap = plt.get_cmap("RdYlGn")
        normed = np.clip((np.where(valid, arr, 0.0) - (-0.2)) / 1.0, 0.0, 1.0)
        rgba_float = cmap(normed)
    elif layer_key == "ndwi":
        cmap = plt.get_cmap("YlGnBu")
        normed = np.clip((np.where(valid, arr, 0.0) - (-0.5)) / 1.2, 0.0, 1.0)
        rgba_float = cmap(normed)
    else:
        cmap = plt.get_cmap("RdBu")
        normed = np.clip((np.where(valid, arr, 0.0) - (-0.4)) / 0.8, 0.0, 1.0)
        rgba_float = cmap(normed)

    rgba_uint8 = (rgba_float * 255).astype(np.uint8)
    rgba_uint8[..., 3] = np.where(valid, 190, 0).astype(np.uint8)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba_uint8, mode="RGBA").save(output_png)

    return {
        "layer": layer_key,
        "filename": output_png.name,
        "url": f"/overlays/{output_png.name}",
        "bounds": [[south, west], [north, east]],
        "available": True,
    }


def build_all_overlays(
    config: dict[str, Any],
    project_root: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Generate Leaflet PNG overlays for available rasters plus the Stage 5 enhanced placeholder."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    paths_cfg = config["paths"]
    overlays_dir = resolve_project_path(paths_cfg["overlays_dir"], root)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    rasters_cfg = paths_cfg.get("rasters", {})
    layer_specs = [
        ("landuse", "Land Use", rasters_cfg.get("landuse")),
        ("ndvi", "Vegetation (NDVI)", rasters_cfg.get("ndvi")),
        ("ndwi", "Water (NDWI)", rasters_cfg.get("ndwi")),
        ("change", "NDVI Change", rasters_cfg.get("ndvi_change")),
    ]

    manifest: dict[str, dict[str, Any]] = {}
    for key, label, raster_rel in layer_specs:
        if raster_rel:
            raster_path = resolve_project_path(raster_rel, root)
            if raster_path.is_file():
                meta = raster_to_overlay_png(raster_path, overlays_dir / f"{key}.png", key)
                meta["label"] = label
                manifest[key] = meta
                continue
        manifest[key] = {
            "layer": key,
            "label": label,
            "filename": None,
            "url": None,
            "bounds": None,
            "available": False,
        }

    # Enhanced imagery placeholder (populated once Stage 5 creates enhanced outputs)
    enhanced_dir = resolve_project_path(paths_cfg["enhanced_dir"], root)
    enhanced_meta_file = enhanced_dir / "enhanced_overlay.json"
    enhanced_png = overlays_dir / "enhanced.png"
    if enhanced_meta_file.is_file() and enhanced_png.is_file():
        meta = json.loads(enhanced_meta_file.read_text(encoding="utf-8"))
        manifest["enhanced"] = {
            "layer": "enhanced",
            "label": "Enhanced Imagery (Visual Aid Only)",
            "filename": "enhanced.png",
            "url": "/overlays/enhanced.png",
            "bounds": meta.get("bounds"),
            "available": True,
        }
    else:
        manifest["enhanced"] = {
            "layer": "enhanced",
            "label": "Enhanced Imagery (Stage 5 — visual aid only)",
            "filename": None,
            "url": None,
            "bounds": None,
            "available": False,
        }

    manifest_path = overlays_dir / "overlays_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def add_scale_bar_and_north_arrow(
    ax: Any,
    bounds_4326: tuple[float, float, float, float],
) -> None:
    """Draw a ground-distance scale bar and north arrow onto a geographic matplotlib axes."""
    west, south, east, north = bounds_4326
    width_deg = max(east - west, 1e-5)
    height_deg = max(north - south, 1e-5)
    mid_lat = 0.5 * (south + north)
    meters_per_deg_lon = max(111320.0 * math.cos(math.radians(mid_lat)), 1.0)
    total_width_m = width_deg * meters_per_deg_lon

    nice_lengths_m = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
    target_m = total_width_m * 0.25
    bar_m = min(nice_lengths_m, key=lambda val: abs(val - target_m))
    bar_deg = bar_m / meters_per_deg_lon

    x0 = west + width_deg * 0.06
    y0 = south + height_deg * 0.06
    ax.plot([x0, x0 + bar_deg], [y0, y0], color="black", linewidth=3, zorder=10)
    label = f"{bar_m / 1000:.0f} km" if bar_m >= 1000 else f"{bar_m} m"
    ax.text(
        x0 + bar_deg * 0.5,
        y0 + height_deg * 0.025,
        label,
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.5},
        zorder=10,
    )

    nx = east - width_deg * 0.07
    ny = north - height_deg * 0.14
    ax.annotate(
        "N",
        xy=(nx, ny + height_deg * 0.08),
        xytext=(nx, ny),
        arrowprops={"facecolor": "black", "width": 2, "headwidth": 7},
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        zorder=10,
    )


def _plot_geojson_vectors(
    ax: Any,
    watershed_geojson: dict[str, Any] | None,
    drainage_geojson: dict[str, Any] | None,
) -> tuple[float, float, float, float] | None:
    """Plot optional watershed polygons and drainage lines on axes, returning combined bounds."""
    xs: list[float] = []
    ys: list[float] = []

    if watershed_geojson:
        for feat in watershed_geojson.get("features", []):
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates", [])
            rings = coords if gtype == "Polygon" else [r for poly in coords for r in poly]
            for ring in rings:
                if ring:
                    pts = np.asarray(ring, dtype=float)
                    ax.plot(pts[:, 0], pts[:, 1], color="#111111", linewidth=1.8, linestyle="--", zorder=5)
                    xs.extend(pts[:, 0].tolist())
                    ys.extend(pts[:, 1].tolist())

    if drainage_geojson:
        for feat in drainage_geojson.get("features", []):
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates", [])
            lines = [coords] if gtype == "LineString" else coords
            for line in lines:
                if line:
                    pts = np.asarray(line, dtype=float)
                    ax.plot(pts[:, 0], pts[:, 1], color="#0284c7", linewidth=1.6, zorder=6)
                    xs.extend(pts[:, 0].tolist())
                    ys.extend(pts[:, 1].tolist())

    if not xs or not ys:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def export_raster_thematic_map(
    raster_path: Path,
    output_png: Path,
    layer_key: str,
    title: str,
    watershed_geojson: dict[str, Any] | None = None,
    drainage_geojson: dict[str, Any] | None = None,
    records: list[dict[str, Any]] | None = None,
    is_dummy: bool = False,
) -> Path:
    """Export a single raster thematic map PNG with colorbar/legend, scale bar, and north arrow."""
    arr, (west, south, east, north) = reproject_raster_to_epsg4326(raster_path)

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    if layer_key == "landuse":
        cmap = ListedColormap([hex_c for hex_c, _ in LANDUSE_PALETTE])
        norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)
        ax.imshow(arr, extent=[west, east, south, north], origin="upper", cmap=cmap, norm=norm)
        patches = [Patch(facecolor=c, edgecolor="black", label=lbl) for c, lbl in LANDUSE_PALETTE]
        ax.legend(handles=patches, title="Land Use", loc="upper left", fontsize=8, framealpha=0.88)
    elif layer_key == "ndvi":
        im = ax.imshow(arr, extent=[west, east, south, north], origin="upper", cmap="RdYlGn", vmin=-0.2, vmax=0.8)
        fig.colorbar(im, ax=ax, shrink=0.75, label="NDVI")
    elif layer_key == "ndwi":
        im = ax.imshow(arr, extent=[west, east, south, north], origin="upper", cmap="YlGnBu", vmin=-0.5, vmax=0.7)
        fig.colorbar(im, ax=ax, shrink=0.75, label="NDWI")
    else:
        im = ax.imshow(arr, extent=[west, east, south, north], origin="upper", cmap="RdBu", vmin=-0.4, vmax=0.4)
        fig.colorbar(im, ax=ax, shrink=0.75, label="Change")

    _plot_geojson_vectors(ax, watershed_geojson, drainage_geojson)
    if records:
        ax.scatter(
            [r["lon"] for r in records],
            [r["lat"] for r in records],
            s=32,
            c="black",
            edgecolors="white",
            linewidths=0.7,
            zorder=8,
        )

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_xlabel("Longitude (EPSG:4326)")
    ax.set_ylabel("Latitude (EPSG:4326)")
    full_title = f"{title} [DUMMY DATA]" if is_dummy else title
    ax.set_title(full_title, fontsize=11, fontweight="bold")
    add_scale_bar_and_north_arrow(ax, (west, south, east, north))

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    return output_png


def export_vector_thematic_map(
    output_png: Path,
    mode: str,
    title: str,
    watershed_geojson: dict[str, Any] | None = None,
    drainage_geojson: dict[str, Any] | None = None,
    records: list[dict[str, Any]] | None = None,
    is_dummy: bool = False,
) -> Path:
    """Export drainage, interventions, or top-10 overview vector map PNG with legend and scale bar."""
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    vec_bounds = _plot_geojson_vectors(ax, watershed_geojson, drainage_geojson)

    legend_handles: list[Any] = []
    if watershed_geojson:
        legend_handles.append(Line2D([0], [0], color="#111111", lw=1.8, ls="--", label="Watershed boundary"))
    if drainage_geojson:
        legend_handles.append(Line2D([0], [0], color="#0284c7", lw=1.8, label="Drainage network"))

    pts_xs: list[float] = []
    pts_ys: list[float] = []
    if records:
        if mode == "top10":
            top_items = records[:10]
            for rec in top_items:
                color = "#dc2626" if rec.get("is_flagged") else "#f59e0b"
                ax.scatter(rec["lon"], rec["lat"], s=95, c=color, edgecolors="black", zorder=9)
                ax.text(
                    rec["lon"],
                    rec["lat"],
                    f"#{rec['rank']}",
                    fontsize=7,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    color="white",
                    zorder=10,
                )
            legend_handles.append(
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#dc2626", markeredgecolor="black", markersize=8, label="Top 10 (Flagged)")
            )
            legend_handles.append(
                Line2D([0], [0], marker="o", color="w", markerfacecolor="#f59e0b", markeredgecolor="black", markersize=8, label="Top 10 (Unflagged)")
            )
            pts_xs = [r["lon"] for r in top_items]
            pts_ys = [r["lat"] for r in top_items]
        elif mode == "interventions":
            seen_types: set[str] = set()
            for rec in records:
                st = rec.get("pred_structure") or rec.get("hand_structure") or "other"
                color = STRUCTURE_COLORS.get(st, "#7570b3")
                ax.scatter(rec["lon"], rec["lat"], s=55, c=color, edgecolors="black", linewidths=0.7, zorder=8)
                seen_types.add(st)
            for st in sorted(seen_types):
                legend_handles.append(
                    Line2D([0], [0], marker="o", color="w", markerfacecolor=STRUCTURE_COLORS.get(st, "#7570b3"), markeredgecolor="black", markersize=7, label=st)
                )
            pts_xs = [r["lon"] for r in records]
            pts_ys = [r["lat"] for r in records]

    all_xs = pts_xs + ([vec_bounds[0], vec_bounds[2]] if vec_bounds else [])
    all_ys = pts_ys + ([vec_bounds[1], vec_bounds[3]] if vec_bounds else [])
    if not all_xs or not all_ys:
        raise ValueError(f"Cannot export '{mode}' map without spatial features.")

    pad_x = max((max(all_xs) - min(all_xs)) * 0.08, 0.001)
    pad_y = max((max(all_ys) - min(all_ys)) * 0.08, 0.001)
    bounds = (min(all_xs) - pad_x, min(all_ys) - pad_y, max(all_xs) + pad_x, max(all_ys) + pad_y)
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])

    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper left", fontsize=8, framealpha=0.88)

    ax.set_xlabel("Longitude (EPSG:4326)")
    ax.set_ylabel("Latitude (EPSG:4326)")
    full_title = f"{title} [DUMMY DATA]" if is_dummy else title
    ax.set_title(full_title, fontsize=11, fontweight="bold")
    add_scale_bar_and_north_arrow(ax, bounds)

    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    return output_png


def export_all_thematic_maps(
    config: dict[str, Any],
    dashboard_data: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Path]:
    """Export all available thematic map PNGs (landuse, drainage, NDVI, NDWI, interventions, change, top10)."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    if dashboard_data is None:
        from src.dashboard.data_loader import load_dashboard_data

        dashboard_data = load_dashboard_data(config, project_root=root)

    maps_dir = resolve_project_path(config["paths"]["reports_dir"], root) / "maps"
    rasters_cfg = config["paths"].get("rasters", {})
    watershed = dashboard_data.get("watershed")
    drainage = dashboard_data.get("drainage")
    records = dashboard_data.get("ranked_sites", [])
    is_dummy = bool(dashboard_data.get("is_dummy", False))

    exported: dict[str, Path] = {}
    raster_map_specs = [
        ("landuse", "Land Use Map", "landuse_map.png", rasters_cfg.get("landuse")),
        ("ndvi", "Vegetation Index (NDVI)", "ndvi_map.png", rasters_cfg.get("ndvi")),
        ("ndwi", "Water Index (NDWI)", "ndwi_map.png", rasters_cfg.get("ndwi")),
        ("change", "Vegetation Change (dNDVI)", "change_map.png", rasters_cfg.get("ndvi_change")),
    ]
    for key, title, filename, rel_path in raster_map_specs:
        if rel_path:
            raster_path = resolve_project_path(rel_path, root)
            if raster_path.is_file():
                exported[key] = export_raster_thematic_map(
                    raster_path=raster_path,
                    output_png=maps_dir / filename,
                    layer_key=key,
                    title=title,
                    watershed_geojson=watershed,
                    drainage_geojson=drainage,
                    records=records,
                    is_dummy=is_dummy,
                )

    if watershed is not None or drainage is not None:
        exported["drainage"] = export_vector_thematic_map(
            output_png=maps_dir / "drainage_map.png",
            mode="drainage",
            title="Watershed & Drainage Network",
            watershed_geojson=watershed,
            drainage_geojson=drainage,
            is_dummy=is_dummy,
        )

    if records:
        exported["interventions"] = export_vector_thematic_map(
            output_png=maps_dir / "interventions_map.png",
            mode="interventions",
            title="Watershed Interventions by Structure Type",
            watershed_geojson=watershed,
            drainage_geojson=drainage,
            records=records,
            is_dummy=is_dummy,
        )
        exported["top10_overview"] = export_vector_thematic_map(
            output_png=maps_dir / "top10_overview_map.png",
            mode="top10",
            title="Top 10 Priority Sites to Inspect First",
            watershed_geojson=watershed,
            drainage_geojson=drainage,
            records=records,
            is_dummy=is_dummy,
        )

    return exported
