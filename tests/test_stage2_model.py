"""Stage 2 unit and dummy-pipeline tests for src/model/ (Phase 4)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
import yaml

from src.config_utils import load_config, validate_predictions_csv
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
from src.model.train import (
    generate_grouped_predictions,
    main,
    predict_label_out_of_fold,
    run_phase4,
    train,
)


def _make_tmp_dummy_config(tmp_path: Path) -> Path:
    """Create a temporary dummy config that writes all outputs inside tmp_path."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    repo_root = Path.cwd().resolve()
    cfg["paths"]["photos_geojson"] = str((repo_root / cfg["paths"]["photos_geojson"]).resolve())
    cfg["paths"]["photos_dir"] = str((repo_root / cfg["paths"]["photos_dir"]).resolve())
    cfg["paths"]["samples_csv"] = str((repo_root / cfg["paths"]["samples_csv"]).resolve())
    cfg["paths"]["predictions_csv"] = str((tmp_path / "predictions.csv").resolve())
    cfg["paths"]["models_dir"] = str((tmp_path / "models").resolve())
    cfg["paths"]["structure_model"] = str((tmp_path / "models" / "structure_mobilenetv2.keras").resolve())
    cfg["paths"]["condition_model"] = str((tmp_path / "models" / "condition_mobilenetv2.keras").resolve())
    cfg["paths"]["reports_dir"] = str((tmp_path / "reports").resolve())

    out_cfg = tmp_path / "dummy_run_config.yaml"
    out_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return out_cfg


def test_resolve_photo_path(tmp_path: Path) -> None:
    """Verify resolve_photo_path finds files inside photos_dir and raises on missing files."""
    resolved = resolve_photo_path("dummy_001.jpg", "tests/dummy/photos")
    assert resolved.is_file()
    assert resolved.name == "dummy_001.jpg"

    with pytest.raises(FileNotFoundError):
        resolve_photo_path("does_not_exist.jpg", tmp_path)


def test_load_and_validate_photo_table() -> None:
    """Verify load_and_validate_photo_table skips blank conditions and keeps valid labels."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    struct_df = load_and_validate_photo_table(cfg, "structure")
    cond_df = load_and_validate_photo_table(cfg, "condition")

    assert len(struct_df) == 24
    assert len(cond_df) == 21
    assert "" not in set(cond_df["condition"])
    assert "image_path" in struct_df.columns
    assert "label_idx" in cond_df.columns

    with pytest.raises(ValueError, match="Unsupported label_column"):
        load_and_validate_photo_table(cfg, "landuse")


def test_check_class_counts() -> None:
    """Verify check_class_counts prints counts and warns when any class has < 30 photos."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    struct_df = load_and_validate_photo_table(cfg, "structure")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        counts = check_class_counts(
            struct_df,
            label_column="structure",
            expected_labels=cfg["labels"]["structure"],
            min_samples=30,
        )

    assert sum(counts.values()) == 24
    assert len(caught) == len(cfg["labels"]["structure"])
    assert all("fewer than 30" in str(w.message) for w in caught)


def test_split_by_site() -> None:
    """Verify split_by_site uses GroupShuffleSplit with zero site_id overlap."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    struct_df = load_and_validate_photo_table(cfg, "structure")
    train_df, test_df = split_by_site(struct_df, test_size=0.3, random_state=42)

    assert not train_df.empty and not test_df.empty
    assert set(train_df["site_id"]).isdisjoint(set(test_df["site_id"]))
    assert len(train_df) + len(test_df) == len(struct_df)


def test_iter_grouped_folds() -> None:
    """Verify iter_grouped_folds keeps every site_id strictly out-of-fold."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    struct_df = load_and_validate_photo_table(cfg, "structure")
    folds = iter_grouped_folds(struct_df, label_column="structure", n_splits=3)

    assert len(folds) == 3
    seen_val_photos: list[str] = []
    for train_fold, val_fold in folds:
        assert set(train_fold["site_id"]).isdisjoint(set(val_fold["site_id"]))
        seen_val_photos.extend(val_fold["photo_id"].tolist())
    assert sorted(seen_val_photos) == sorted(struct_df["photo_id"].tolist())


def test_build_tf_dataset() -> None:
    """Verify build_tf_dataset produces properly shaped and batched RGB image tensors."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    struct_df = load_and_validate_photo_table(cfg, "structure").head(6)
    ds = build_tf_dataset(
        image_paths=struct_df["image_path"].tolist(),
        labels=struct_df["label_idx"].tolist(),
        image_size=(96, 96),
        batch_size=4,
        shuffle=False,
    )
    images, labels = next(iter(ds))
    assert images.shape == (4, 96, 96, 3)
    assert images.dtype == tf.float32
    assert labels.shape == (4,)


def test_build_mobilenetv2_model(tmp_path: Path) -> None:
    """Verify MobileNetV2 Sequential model builds, freezes base, saves, and reloads."""
    model, base_model = build_mobilenetv2_model(
        num_classes=5,
        image_size=(96, 96),
        weights="imagenet",
    )
    assert base_model.trainable is False
    out = model(tf.zeros((2, 96, 96, 3), dtype=tf.float32), training=False)
    assert out.shape == (2, 5)
    assert np.allclose(np.sum(out.numpy(), axis=1), 1.0, atol=1e-5)

    save_path = tmp_path / "test_model.keras"
    model.save(save_path)
    reloaded = tf.keras.models.load_model(save_path)
    out2 = reloaded(tf.zeros((1, 96, 96, 3), dtype=tf.float32), training=False)
    assert out2.shape == (1, 5)


def test_fit_two_stage() -> None:
    """Verify fit_two_stage trains frozen head first and then fine-tunes upper layers."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    struct_df = load_and_validate_photo_table(cfg, "structure").head(8)
    ds = build_tf_dataset(
        struct_df["image_path"].tolist(),
        struct_df["label_idx"].tolist(),
        image_size=(96, 96),
        batch_size=4,
    )
    model, base_model = build_mobilenetv2_model(num_classes=5, image_size=(96, 96), weights=None)
    history = fit_two_stage(model, base_model, ds, ds, cfg["model"])

    assert len(history["loss"]) == 2
    assert base_model.trainable is True
    assert base_model.layers[0].trainable is False


def test_predict_with_confidence() -> None:
    """Verify predict_with_confidence returns valid class names and [0, 1] probabilities."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    struct_df = load_and_validate_photo_table(cfg, "structure").head(5)
    class_names = cfg["labels"]["structure"]
    model, _ = build_mobilenetv2_model(num_classes=len(class_names), image_size=(96, 96), weights=None)

    preds = predict_with_confidence(
        model,
        struct_df["image_path"].tolist(),
        class_names=class_names,
        image_size=(96, 96),
        batch_size=4,
    )
    assert len(preds) == 5
    assert set(preds["predicted_label"]).issubset(set(class_names))
    assert ((preds["confidence"] >= 0.0) & (preds["confidence"] <= 1.0)).all()


def test_evaluate_predictions() -> None:
    """Verify evaluate_predictions computes accuracy, confusion matrix, and wrong rows."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    struct_df = load_and_validate_photo_table(cfg, "structure").head(4).reset_index(drop=True)
    class_names = cfg["labels"]["structure"]

    pred_indices = struct_df["label_idx"].tolist()
    pred_indices[0] = (pred_indices[0] + 1) % len(class_names)
    pred_df = pd.DataFrame(
        {
            "predicted_idx": pred_indices,
            "predicted_label": [class_names[i] for i in pred_indices],
            "confidence": [0.8, 0.9, 0.85, 0.75],
        }
    )

    res = evaluate_predictions(struct_df, pred_df, "structure", class_names)
    assert res["accuracy"] == pytest.approx(0.75)
    assert res["confusion_matrix"].shape == (len(class_names), len(class_names))
    assert len(res["misclassified"]) == 1
    assert res["misclassified"].loc[0, "photo_id"] == struct_df.loc[0, "photo_id"]


def test_save_evaluation_artifacts(tmp_path: Path) -> None:
    """Verify save_evaluation_artifacts writes confusion matrix, JSON/TXT reports, and wrong examples."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    struct_df = load_and_validate_photo_table(cfg, "structure").head(4).reset_index(drop=True)
    class_names = cfg["labels"]["structure"]

    pred_indices = struct_df["label_idx"].tolist()
    pred_indices[0] = (pred_indices[0] + 1) % len(class_names)
    pred_df = pd.DataFrame(
        {
            "predicted_idx": pred_indices,
            "predicted_label": [class_names[i] for i in pred_indices],
            "confidence": [0.65, 0.91, 0.88, 0.77],
        }
    )
    eval_res = evaluate_predictions(struct_df, pred_df, "structure", class_names)
    saved = save_evaluation_artifacts(
        eval_result=eval_res,
        label_column="structure",
        class_names=class_names,
        reports_dir=tmp_path / "reports",
        class_counts={name: 1 for name in class_names},
        is_dummy=True,
    )

    for key in (
        "confusion_matrix_png",
        "accuracy_report_json",
        "accuracy_report_txt",
        "misclassified_csv",
        "misclassified_png",
    ):
        assert saved[key].is_file()
    report_json = json.loads(saved["accuracy_report_json"].read_text(encoding="utf-8"))
    assert report_json["is_dummy"] is True
    assert "DUMMY TEST OUTPUT" in saved["accuracy_report_txt"].read_text(encoding="utf-8")


def test_train(tmp_path: Path) -> None:
    """Verify train() runs end-to-end on dummy data, splits by site, and saves model + reports."""
    cfg_path = _make_tmp_dummy_config(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = train("condition", config_path=cfg_path, weights=None, is_dummy=True)

    assert res["model_path"].is_file()
    assert res["n_train"] + res["n_test"] == 21
    assert set(res["train_sites"]).isdisjoint(set(res["test_sites"]))
    assert res["artifacts"]["confusion_matrix_png"].is_file()
    assert res["artifacts"]["accuracy_report_json"].is_file()


def test_predict_label_out_of_fold() -> None:
    """Verify predict_label_out_of_fold covers all rows including blank-condition fallback rows."""
    cfg = load_config("tests/dummy/config_dummy.yaml")
    all_struct = load_and_validate_photo_table(cfg, "structure")
    cond_labelled = load_and_validate_photo_table(cfg, "condition")
    class_names = cfg["labels"]["condition"]
    fallback_model, _ = build_mobilenetv2_model(
        num_classes=len(class_names),
        image_size=tuple(cfg["model"]["image_size"]),
        weights=None,
    )

    preds = predict_label_out_of_fold(
        df=cond_labelled,
        label_column="condition",
        class_names=class_names,
        model_cfg=cfg["model"],
        weights=None,
        fallback_model=fallback_model,
        all_photos_df=all_struct,
    )
    assert len(preds) == len(all_struct)
    assert set(preds["photo_id"]) == set(all_struct["photo_id"])
    assert set(preds["condition"]).issubset(set(class_names))


def test_generate_grouped_predictions(tmp_path: Path) -> None:
    """Verify generate_grouped_predictions produces valid predictions.csv matching agreed schema."""
    cfg_path = _make_tmp_dummy_config(tmp_path)
    preds_path = generate_grouped_predictions(config_path=cfg_path, weights=None)
    assert preds_path.is_file()
    df = validate_predictions_csv(preds_path)
    assert len(df) == 24
    assert list(df.columns) == [
        "photo_id",
        "structure",
        "confidence",
        "condition",
        "condition_confidence",
    ]


def test_run_phase4(tmp_path: Path) -> None:
    """Verify complete Phase 4 pipeline on dummy data using pretrained MobileNetV2."""
    cfg_path = _make_tmp_dummy_config(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = run_phase4(config_path=cfg_path, weights="imagenet", is_dummy=True)

    assert result["structure"]["model_path"].is_file()
    assert result["condition"]["model_path"].is_file()
    assert result["predictions_csv"].is_file()

    preds_df = validate_predictions_csv(result["predictions_csv"])
    assert len(preds_df) == 24
    assert not preds_df["structure"].isna().any()
    assert not preds_df["condition"].isna().any()


def test_main_missing_real_data_returns_nonzero(tmp_path: Path) -> None:
    """Verify CLI main exits gracefully when Member 1 photos.geojson is missing."""
    missing_cfg = load_config("config.yaml")
    missing_cfg["paths"]["photos_geojson"] = str(tmp_path / "missing_photos.geojson")
    cfg_path = tmp_path / "missing_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(missing_cfg), encoding="utf-8")

    exit_code = main(["--config", str(cfg_path)])
    assert exit_code == 1
