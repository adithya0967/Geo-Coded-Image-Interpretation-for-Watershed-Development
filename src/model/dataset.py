"""Dataset loading, validation, site-grouped splitting, and tf.data pipeline helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import warnings

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold
import tensorflow as tf

from src.config_utils import resolve_project_path, validate_photos_geojson

SUPPORTED_LABEL_COLUMNS = ("structure", "condition")


def resolve_photo_path(file_value: str | Path, photos_dir: str | Path) -> Path:
    """Resolve an image path from photos.geojson against photos_dir and verify it exists."""
    raw = str(file_value).strip()
    if not raw:
        raise FileNotFoundError("Photo record has an empty 'file' field")

    base_dir = Path(photos_dir)
    candidates = [
        Path(raw),
        base_dir / raw,
        base_dir / Path(raw).name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Image file '{raw}' was not found directly or inside '{base_dir}'."
    )


def load_and_validate_photo_table(
    config: dict[str, Any],
    label_column: str,
    project_root: str | Path | None = None,
) -> pd.DataFrame:
    """Validate photos.geojson and referenced image files, returning a labelled table."""
    if label_column not in SUPPORTED_LABEL_COLUMNS:
        raise ValueError(
            f"Unsupported label_column '{label_column}'. Must be one of {SUPPORTED_LABEL_COLUMNS}."
        )

    paths_cfg = config["paths"]
    geojson_path = resolve_project_path(paths_cfg["photos_geojson"], project_root)
    photos_dir = resolve_project_path(paths_cfg["photos_dir"], project_root)

    df = validate_photos_geojson(geojson_path)
    df["image_path"] = [
        str(resolve_photo_path(file_val, photos_dir)) for file_val in df["file"]
    ]

    df[label_column] = df[label_column].fillna("").astype(str).str.strip()
    if label_column == "condition":
        df = df[df["condition"] != ""].copy()
    elif (df[label_column] == "").any():
        missing_ids = df.loc[df[label_column] == "", "photo_id"].tolist()
        raise ValueError(f"Blank '{label_column}' labels found for photo_ids: {missing_ids}")

    if df.empty:
        raise ValueError(f"No labelled photos remain for column '{label_column}' in {geojson_path}")

    allowed_labels = list(config["labels"][label_column])
    unknown = sorted(set(df[label_column]) - set(allowed_labels))
    if unknown:
        raise ValueError(
            f"Unexpected '{label_column}' labels {unknown}; expected subset of {allowed_labels}."
        )

    label_to_idx = {name: idx for idx, name in enumerate(allowed_labels)}
    df["label_idx"] = df[label_column].map(label_to_idx).astype(int)
    return df.reset_index(drop=True)


def check_class_counts(
    df: pd.DataFrame,
    label_column: str,
    expected_labels: Sequence[str],
    min_samples: int = 30,
) -> dict[str, int]:
    """Print class counts and warn when any expected class has fewer than min_samples photos."""
    series_counts = df[label_column].value_counts().to_dict()
    counts = {label: int(series_counts.get(label, 0)) for label in expected_labels}

    print(f"Class counts for '{label_column}' (total={len(df)}):")
    for label, count in counts.items():
        print(f"  - {label}: {count}")
        if count < min_samples:
            warnings.warn(
                f"Class '{label}' in '{label_column}' has only {count} photos "
                f"(fewer than {min_samples}). Collect more photos before trusting metrics.",
                UserWarning,
                stacklevel=2,
            )
    return counts


def split_by_site(
    df: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split photos into train and test DataFrames strictly by site_id using GroupShuffleSplit."""
    unique_sites = df["site_id"].nunique()
    if unique_sites < 2:
        raise ValueError(
            f"At least 2 distinct site_id groups are required to split by site, got {unique_sites}."
        )

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df["site_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    overlap = set(train_df["site_id"]) & set(test_df["site_id"])
    assert not overlap, f"Site leakage detected between train and test splits: {overlap}"
    return train_df, test_df


def iter_grouped_folds(
    df: pd.DataFrame,
    label_column: str,
    n_splits: int = 3,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Create site-grouped cross-validation folds ensuring zero site_id overlap per fold."""
    unique_sites = int(df["site_id"].nunique())
    if unique_sites < 2:
        raise ValueError(
            f"At least 2 distinct site_id groups are required for grouped CV, got {unique_sites}."
        )

    effective_splits = min(n_splits, unique_sites)
    groups = df["site_id"]
    y = df[label_column]

    try:
        splitter = StratifiedGroupKFold(n_splits=effective_splits)
        raw_splits = list(splitter.split(df, y, groups=groups))
    except ValueError:
        splitter = GroupKFold(n_splits=effective_splits)
        raw_splits = list(splitter.split(df, y, groups=groups))

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for train_idx, val_idx in raw_splits:
        train_fold = df.iloc[train_idx].reset_index(drop=True)
        val_fold = df.iloc[val_idx].reset_index(drop=True)
        overlap = set(train_fold["site_id"]) & set(val_fold["site_id"])
        assert not overlap, f"Site leakage detected in CV fold: {overlap}"
        folds.append((train_fold, val_fold))
    return folds


def build_tf_dataset(
    image_paths: Sequence[str | Path],
    labels: Sequence[int] | None,
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 16,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build a batched and prefetched tf.data.Dataset from image file paths."""
    str_paths = [str(p) for p in image_paths]
    if not str_paths:
        raise ValueError("image_paths must not be empty")

    target_h, target_w = int(image_size[0]), int(image_size[1])

    def _load_image(path_tensor: tf.Tensor) -> tf.Tensor:
        raw = tf.io.read_file(path_tensor)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, [target_h, target_w])
        return tf.cast(img, tf.float32)

    if labels is not None:
        if len(labels) != len(str_paths):
            raise ValueError("labels length must match image_paths length")
        ds = tf.data.Dataset.from_tensor_slices((str_paths, list(labels)))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(str_paths), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(
            lambda p, y: (_load_image(p), tf.cast(y, tf.int32)),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = tf.data.Dataset.from_tensor_slices(str_paths)
        ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
