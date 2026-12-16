"""Deterministic generator for synthetic dummy fixtures inside tests/dummy/."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from rasterio.transform import from_bounds

STRUCTURE_COLORS = {
    "check_dam": (60, 120, 210),
    "farm_pond": (30, 170, 200),
    "trench": (150, 110, 60),
    "drainage_line": (70, 160, 80),
    "other": (160, 160, 160),
}

CONDITION_ACCENTS = {
    "intact": (40, 200, 90),
    "damaged": (220, 60, 60),
    "silted": (190, 160, 70),
    "": (120, 120, 120),
}

DUMMY_RECORDS = [
    ("dummy_001", "site_01", "2026-01-10", 12.904, 77.504, "check_dam", "intact"),
    ("dummy_002", "site_01", "2026-01-10", 12.905, 77.505, "farm_pond", "intact"),
    ("dummy_003", "site_01", "2026-01-10", 12.906, 77.506, "trench", "damaged"),
    ("dummy_004", "site_01", "2026-01-10", 12.907, 77.507, "other", "silted"),
    ("dummy_005", "site_02", "2026-01-12", 12.908, 77.508, "check_dam", "damaged"),
    ("dummy_006", "site_02", "2026-01-12", 12.909, 77.509, "farm_pond", "silted"),
    ("dummy_007", "site_02", "2026-01-12", 12.910, 77.510, "drainage_line", "intact"),
    ("dummy_008", "site_02", "2026-01-12", 12.911, 77.511, "other", ""),
    ("dummy_009", "site_03", "2026-01-15", 12.912, 77.504, "check_dam", "silted"),
    ("dummy_010", "site_03", "2026-01-15", 12.913, 77.505, "trench", "intact"),
    ("dummy_011", "site_03", "2026-01-15", 12.914, 77.506, "drainage_line", "damaged"),
    ("dummy_012", "site_03", "2026-01-15", 12.915, 77.507, "other", "intact"),
    ("dummy_013", "site_04", "2026-01-18", 12.904, 77.512, "check_dam", "intact"),
    ("dummy_014", "site_04", "2026-01-18", 12.905, 77.513, "farm_pond", "damaged"),
    ("dummy_015", "site_04", "2026-01-18", 12.906, 77.514, "trench", "silted"),
    ("dummy_016", "site_04", "2026-01-18", 12.907, 77.515, "drainage_line", ""),
    ("dummy_017", "site_05", "2026-01-20", 12.912, 77.512, "check_dam", "damaged"),
    ("dummy_018", "site_05", "2026-01-20", 12.913, 77.513, "farm_pond", "intact"),
    ("dummy_019", "site_05", "2026-01-20", 12.914, 77.514, "trench", "intact"),
    ("dummy_020", "site_05", "2026-01-20", 12.915, 77.515, "drainage_line", "silted"),
    ("dummy_021", "site_06", "2026-01-22", 12.916, 77.516, "farm_pond", "silted"),
    ("dummy_022", "site_06", "2026-01-22", 12.917, 77.517, "trench", "damaged"),
    ("dummy_023", "site_06", "2026-01-22", 12.918, 77.518, "drainage_line", "intact"),
    ("dummy_024", "site_06", "2026-01-22", 12.919, 77.519, "other", ""),
]


def create_dummy_photo(
    output_path: Path,
    structure: str,
    condition: str,
    seed: int,
    size: tuple[int, int] = (96, 96),
) -> Path:
    """Create a small synthetic JPEG image with distinct color cues per label."""
    rng = np.random.default_rng(seed)
    base_rgb = np.array(STRUCTURE_COLORS.get(structure, (128, 128, 128)), dtype=np.int16)
    accent_rgb = np.array(CONDITION_ACCENTS.get(condition, (120, 120, 120)), dtype=np.int16)

    arr = np.zeros((size[1], size[0], 3), dtype=np.int16)
    arr[:, :] = base_rgb
    h_mid = size[1] // 2
    w_mid = size[0] // 2
    arr[h_mid - 14 : h_mid + 14, w_mid - 14 : w_mid + 14] = accent_rgb
    noise = rng.integers(-12, 13, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(output_path, format="JPEG", quality=85)
    return output_path


def create_dummy_photos_geojson(dummy_dir: Path) -> Path:
    """Generate synthetic dummy photos and write tests/dummy/photos.geojson."""
    photos_dir = dummy_dir / "photos"
    features = []
    for idx, (photo_id, site_id, date, lat, lon, structure, condition) in enumerate(DUMMY_RECORDS):
        filename = f"{photo_id}.jpg"
        create_dummy_photo(photos_dir / filename, structure, condition, seed=100 + idx)
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "photo_id": photo_id,
                    "site_id": site_id,
                    "date": date,
                    "lat": lat,
                    "lon": lon,
                    "file": filename,
                    "structure": structure,
                    "condition": condition,
                },
            }
        )

    geojson = {
        "type": "FeatureCollection",
        "name": "dummy_photos",
        "features": features,
    }
    out_path = dummy_dir / "photos.geojson"
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(geojson, handle, indent=2)
    return out_path


def create_dummy_samples_csv(dummy_dir: Path) -> Path:
    """Create dummy samples.csv containing both consistent and disagreeing satellite rows."""
    rows = []
    for idx, (photo_id, _site, date, _lat, _lon, structure, condition) in enumerate(DUMMY_RECORDS):
        if structure in ("check_dam", "farm_pond"):
            ndwi, mndwi, ndvi, landuse = 0.22, 0.25, 0.18, "water"
        elif structure in ("trench", "drainage_line"):
            ndwi, mndwi, ndvi, landuse = -0.10, -0.08, 0.45, "vegetation"
        else:
            ndwi, mndwi, ndvi, landuse = -0.15, -0.18, 0.15, "crop_or_open"

        ndvi_change = -0.08 if condition in ("damaged", "silted") else 0.02
        ndwi_change = -0.09 if condition in ("damaged", "silted") else 0.01

        # Deliberate disagreements for flagging tests
        if photo_id == "dummy_006":  # farm_pond with low NDWI & MNDWI + silted with ~0 change
            ndwi, mndwi, ndvi_change, ndwi_change = -0.15, -0.12, 0.01, -0.01
        elif photo_id == "dummy_010":  # trench (vegetation) with very low NDVI
            ndvi = 0.05
        elif photo_id == "dummy_012":  # intact photo but large negative satellite change
            ndvi_change, ndwi_change = -0.28, -0.22
        elif photo_id == "dummy_015":  # silted trench with near-zero change
            ndvi_change, ndwi_change = 0.01, 0.00

        rows.append(
            {
                "photo_id": photo_id,
                "date": date,
                "ndvi": round(ndvi + (idx % 3) * 0.01, 4),
                "ndwi": round(ndwi, 4),
                "mndwi": round(mndwi, 4),
                "landuse": landuse,
                "ndvi_change": round(ndvi_change, 4),
                "ndwi_change": round(ndwi_change, 4),
            }
        )

    out_path = dummy_dir / "samples.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def create_dummy_gis_vectors(dummy_dir: Path) -> tuple[Path, Path]:
    """Write tiny dummy watershed boundary and drainage GeoJSON files in EPSG:4326."""
    watershed = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Dummy Watershed"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [77.500, 12.900],
                            [77.522, 12.900],
                            [77.522, 12.922],
                            [77.500, 12.922],
                            [77.500, 12.900],
                        ]
                    ],
                },
            }
        ],
    }
    drainage = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"stream_order": 1},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[77.502, 12.918], [77.510, 12.910], [77.519, 12.902]],
                },
            },
            {
                "type": "Feature",
                "properties": {"stream_order": 2},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[77.518, 12.919], [77.510, 12.910]],
                },
            },
        ],
    }

    watershed_path = dummy_dir / "watershed.geojson"
    drainage_path = dummy_dir / "drainage.geojson"
    watershed_path.write_text(json.dumps(watershed, indent=2), encoding="utf-8")
    drainage_path.write_text(json.dumps(drainage, indent=2), encoding="utf-8")
    return watershed_path, drainage_path


def create_dummy_rasters(dummy_dir: Path) -> list[Path]:
    """Create small synthetic EPSG:4326 GeoTIFF rasters for dashboard and enhancement tests."""
    raster_dir = dummy_dir / "rasters"
    raster_dir.mkdir(parents=True, exist_ok=True)
    transform = from_bounds(77.500, 12.900, 77.522, 12.922, 20, 20)

    y_grid, x_grid = np.meshgrid(np.linspace(-0.2, 0.7, 20), np.linspace(-0.3, 0.5, 20), indexing="ij")
    single_band_specs = {
        "ndvi.tif": np.clip(y_grid, -0.5, 0.9).astype(np.float32),
        "ndwi.tif": np.clip(0.3 - y_grid * 0.6, -0.6, 0.7).astype(np.float32),
        "mndwi.tif": np.clip(0.35 - y_grid * 0.5, -0.6, 0.7).astype(np.float32),
        "landuse.tif": np.tile(np.array([1, 2, 3, 4, 5], dtype=np.float32), (20, 4)),
        "ndvi_change.tif": np.clip(x_grid * 0.4, -0.4, 0.4).astype(np.float32),
        "ndwi_change.tif": np.clip(-x_grid * 0.3, -0.4, 0.4).astype(np.float32),
    }

    written: list[Path] = []
    for filename, array in single_band_specs.items():
        path = raster_dir / filename
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=20,
            width=20,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            dst.write(array, 1)
        written.append(path)

    # 4-band RGB+NIR synthetic Sentinel-2 scene (32x32)
    rng = np.random.default_rng(42)
    scene_transform = from_bounds(77.500, 12.900, 77.522, 12.922, 32, 32)
    rgbnir = rng.integers(500, 3500, size=(4, 32, 32), dtype=np.uint16)
    scene_path = raster_dir / "s2_rgbnir.tif"
    with rasterio.open(
        scene_path,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=4,
        dtype="uint16",
        crs="EPSG:4326",
        transform=scene_transform,
    ) as dst:
        dst.write(rgbnir)
    written.append(scene_path)
    return written


def build_all_dummy_fixtures(dummy_dir: str | Path = "tests/dummy") -> dict[str, object]:
    """Generate the complete set of synthetic dummy fixtures inside tests/dummy/."""
    target_dir = Path(dummy_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    photos_geojson = create_dummy_photos_geojson(target_dir)
    samples_csv = create_dummy_samples_csv(target_dir)
    watershed_geojson, drainage_geojson = create_dummy_gis_vectors(target_dir)
    rasters = create_dummy_rasters(target_dir)
    return {
        "photos_geojson": photos_geojson,
        "samples_csv": samples_csv,
        "watershed_geojson": watershed_geojson,
        "drainage_geojson": drainage_geojson,
        "rasters": rasters,
    }


if __name__ == "__main__":
    build_all_dummy_fixtures()
