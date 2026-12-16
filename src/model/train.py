"""End-to-end Phase 4 training and grouped cross-validation prediction pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config_utils import (
    DEFAULT_PROJECT_ROOT,
    load_config,
    resolve_project_path,
    validate_photos_geojson,
    validate_predictions_csv,
)
from src.model.classifier import (
    build_mobilenetv2_model,
    evaluate_predictions,
    fit_two_stage,
    predict_with_confidence,
    save_evaluation_artifacts,
)
from src.model.dataset import (
    build_tf_dataset,
    check_class_counts,
    iter_grouped_folds,
    load_and_validate_photo_table,
    resolve_photo_path,
    split_by_site,
)


def train(
    label_column: str,
    config_path: str | Path = "config.yaml",
    weights: str | None = "imagenet",
    is_dummy: bool = False,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Train and evaluate a MobileNetV2 classifier on unseen site_id groups."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    config = load_config(resolve_project_path(config_path, root))
    effective_dummy = bool(is_dummy or ("dummy" in str(config_path).lower()))

    model_cfg = config["model"]
    class_names = list(config["labels"][label_column])
    image_size = (int(model_cfg["image_size"][0]), int(model_cfg["image_size"][1]))
    batch_size = int(model_cfg.get("batch_size", 16))
    random_state = int(model_cfg.get("random_state", 42))

    df = load_and_validate_photo_table(config, label_column, project_root=root)
    class_counts = check_class_counts(
        df,
        label_column=label_column,
        expected_labels=class_names,
        min_samples=int(model_cfg.get("min_samples_per_class", 30)),
    )

    train_df, test_df = split_by_site(
        df,
        test_size=float(model_cfg.get("test_size", 0.3)),
        random_state=random_state,
    )

    train_ds = build_tf_dataset(
        train_df["image_path"].tolist(),
        train_df["label_idx"].tolist(),
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        seed=random_state,
    )
    test_ds = build_tf_dataset(
        test_df["image_path"].tolist(),
        test_df["label_idx"].tolist(),
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    model, base_model = build_mobilenetv2_model(
        num_classes=len(class_names),
        image_size=image_size,
        weights=weights,
    )
    history = fit_two_stage(model, base_model, train_ds, test_ds, model_cfg)

    pred_df = predict_with_confidence(
        model,
        test_df["image_path"].tolist(),
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
    )
    eval_result = evaluate_predictions(test_df, pred_df, label_column, class_names)

    model_key = "structure_model" if label_column == "structure" else "condition_model"
    model_path = resolve_project_path(config["paths"][model_key], root)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    reports_dir = resolve_project_path(config["paths"]["reports_dir"], root)
    artifacts = save_evaluation_artifacts(
        eval_result=eval_result,
        label_column=label_column,
        class_names=class_names,
        reports_dir=reports_dir,
        class_counts=class_counts,
        is_dummy=effective_dummy,
    )

    return {
        "label_column": label_column,
        "is_dummy": effective_dummy,
        "model_path": model_path,
        "accuracy": eval_result["accuracy"],
        "n_train": len(train_df),
        "n_test": len(test_df),
        "train_sites": sorted(train_df["site_id"].unique().tolist()),
        "test_sites": eval_result["test_sites"],
        "class_counts": class_counts,
        "history": history,
        "artifacts": artifacts,
        "misclassified_count": len(eval_result["misclassified"]),
    }


def predict_label_out_of_fold(
    df: pd.DataFrame,
    label_column: str,
    class_names: Sequence[str],
    model_cfg: dict[str, Any],
    weights: str | None = "imagenet",
    fallback_model: tf.keras.Model | None = None,
    all_photos_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Predict labels and confidences via site-grouped CV so no photo is scored by a model trained on its site."""
    image_size = (int(model_cfg["image_size"][0]), int(model_cfg["image_size"][1]))
    batch_size = int(model_cfg.get("batch_size", 16))
    random_state = int(model_cfg.get("random_state", 42))
    n_splits = int(model_cfg.get("n_cv_splits", 3))

    conf_col = "confidence" if label_column == "structure" else "condition_confidence"
    rows: list[pd.DataFrame] = []

    if not df.empty and df["site_id"].nunique() >= 2:
        folds = iter_grouped_folds(df, label_column=label_column, n_splits=n_splits)
        for train_fold, val_fold in folds:
            train_ds = build_tf_dataset(
                train_fold["image_path"].tolist(),
                train_fold["label_idx"].tolist(),
                image_size=image_size,
                batch_size=batch_size,
                shuffle=True,
                seed=random_state,
            )
            model, base_model = build_mobilenetv2_model(
                num_classes=len(class_names),
                image_size=image_size,
                weights=weights,
            )
            fit_two_stage(model, base_model, train_ds, None, model_cfg)
            preds = predict_with_confidence(
                model,
                val_fold["image_path"].tolist(),
                class_names=class_names,
                image_size=image_size,
                batch_size=batch_size,
            )
            rows.append(
                pd.DataFrame(
                    {
                        "photo_id": val_fold["photo_id"].values,
                        label_column: preds["predicted_label"].values,
                        conf_col: preds["confidence"].values,
                    }
                )
            )
            tf.keras.backend.clear_session()

    covered_ids = set(pd.concat(rows, ignore_index=True)["photo_id"]) if rows else set()
    if all_photos_df is not None:
        unlabelled = all_photos_df[~all_photos_df["photo_id"].isin(covered_ids)].copy()
        if not unlabelled.empty:
            if fallback_model is not None:
                preds = predict_with_confidence(
                    fallback_model,
                    unlabelled["image_path"].tolist(),
                    class_names=class_names,
                    image_size=image_size,
                    batch_size=batch_size,
                )
                rows.append(
                    pd.DataFrame(
                        {
                            "photo_id": unlabelled["photo_id"].values,
                            label_column: preds["predicted_label"].values,
                            conf_col: preds["confidence"].values,
                        }
                    )
                )
            else:
                rows.append(
                    pd.DataFrame(
                        {
                            "photo_id": unlabelled["photo_id"].values,
                            label_column: [""] * len(unlabelled),
                            conf_col: [np.nan] * len(unlabelled),
                        }
                    )
                )

    if not rows:
        return pd.DataFrame(columns=["photo_id", label_column, conf_col])
    return pd.concat(rows, ignore_index=True).drop_duplicates(subset=["photo_id"])


def generate_grouped_predictions(
    config_path: str | Path = "config.yaml",
    condition_model_path: str | Path | None = None,
    weights: str | None = "imagenet",
    project_root: str | Path | None = None,
) -> Path:
    """Generate predictions.csv using site-grouped CV models and validate the output format."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    config = load_config(resolve_project_path(config_path, root))

    paths_cfg = config["paths"]
    model_cfg = config["model"]
    geojson_path = resolve_project_path(paths_cfg["photos_geojson"], root)
    photos_dir = resolve_project_path(paths_cfg["photos_dir"], root)

    all_photos = validate_photos_geojson(geojson_path)
    all_photos["image_path"] = [
        str(resolve_photo_path(file_val, photos_dir)) for file_val in all_photos["file"]
    ]

    struct_df = load_and_validate_photo_table(config, "structure", project_root=root)
    struct_preds = predict_label_out_of_fold(
        df=struct_df,
        label_column="structure",
        class_names=list(config["labels"]["structure"]),
        model_cfg=model_cfg,
        weights=weights,
        all_photos_df=all_photos,
    )

    cond_df = load_and_validate_photo_table(config, "condition", project_root=root)
    cond_path = (
        resolve_project_path(condition_model_path, root)
        if condition_model_path is not None
        else resolve_project_path(paths_cfg["condition_model"], root)
    )
    fallback_cond_model = (
        tf.keras.models.load_model(cond_path) if cond_path.is_file() else None
    )
    cond_preds = predict_label_out_of_fold(
        df=cond_df,
        label_column="condition",
        class_names=list(config["labels"]["condition"]),
        model_cfg=model_cfg,
        weights=weights,
        fallback_model=fallback_cond_model,
        all_photos_df=all_photos,
    )

    merged = (
        all_photos[["photo_id"]]
        .merge(struct_preds, on="photo_id", how="left")
        .merge(cond_preds, on="photo_id", how="left")
    )
    merged = merged[["photo_id", "structure", "confidence", "condition", "condition_confidence"]]

    out_path = resolve_project_path(paths_cfg["predictions_csv"], root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    validate_predictions_csv(out_path)
    return out_path


def run_phase4(
    config_path: str | Path = "config.yaml",
    weights: str | None = "imagenet",
    is_dummy: bool = False,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run structure training, condition training, and grouped-CV predictions generation."""
    struct_res = train(
        label_column="structure",
        config_path=config_path,
        weights=weights,
        is_dummy=is_dummy,
        project_root=project_root,
    )
    cond_res = train(
        label_column="condition",
        config_path=config_path,
        weights=weights,
        is_dummy=is_dummy,
        project_root=project_root,
    )
    preds_path = generate_grouped_predictions(
        config_path=config_path,
        condition_model_path=cond_res["model_path"],
        weights=weights,
        project_root=project_root,
    )
    return {
        "structure": struct_res,
        "condition": cond_res,
        "predictions_csv": preds_path,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running Phase 4 classifier training and prediction generation."""
    parser = argparse.ArgumentParser(
        description="Train watershed structure & condition classifiers (Phase 4)."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration (default: config.yaml).",
    )
    parser.add_argument(
        "--label",
        choices=["both", "structure", "condition"],
        default="both",
        help="Which classifier to run (default: both + predictions.csv).",
    )
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help="Skip grouped cross-validation predictions.csv generation.",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Mark run explicitly as a dummy test run.",
    )
    args = parser.parse_args(argv)

    try:
        if args.label == "both" and not args.skip_cv:
            run_phase4(config_path=args.config, is_dummy=args.dummy)
        elif args.label == "both":
            train("structure", config_path=args.config, is_dummy=args.dummy)
            train("condition", config_path=args.config, is_dummy=args.dummy)
        else:
            train(args.label, config_path=args.config, is_dummy=args.dummy)
            if not args.skip_cv:
                generate_grouped_predictions(config_path=args.config)
    except FileNotFoundError as exc:
        print(f"[INFO] Missing required input file: {exc}")
        print("[INFO] Wait for Member 1's photos.geojson/photos or pass --config tests/dummy/config_dummy.yaml for a dummy test run.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
