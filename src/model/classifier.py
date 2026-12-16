"""MobileNetV2 classifier construction, two-stage fine-tuning, evaluation, and reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf

from src.model.dataset import build_tf_dataset


def build_mobilenetv2_model(
    num_classes: int,
    image_size: tuple[int, int] = (224, 224),
    weights: str | None = "imagenet",
    dropout_rate: float = 0.3,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a MobileNetV2-based Sequential image classifier and return (model, base_model)."""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    height, width = int(image_size[0]), int(image_size[1])
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(height, width, 3),
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(height, width, 3)),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0),
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    return model, base_model


def fit_two_stage(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset | None,
    model_cfg: dict[str, Any],
) -> dict[str, list[float]]:
    """Train the classification head first, then unfreeze top MobileNetV2 layers at low LR."""
    epochs_frozen = int(model_cfg.get("epochs_frozen", 5))
    epochs_finetune = int(model_cfg.get("epochs_finetune", 5))
    fine_tune_at = int(model_cfg.get("fine_tune_at", 100))
    lr_frozen = float(model_cfg.get("learning_rate_frozen", 1e-3))
    lr_finetune = float(model_cfg.get("learning_rate_finetune", 1e-5))

    history_merged: dict[str, list[float]] = {}
    fit_kwargs: dict[str, Any] = {"verbose": 0}
    if val_ds is not None:
        fit_kwargs["validation_data"] = val_ds

    if epochs_frozen > 0:
        base_model.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr_frozen),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        hist1 = model.fit(train_ds, epochs=epochs_frozen, **fit_kwargs)
        for key, vals in hist1.history.items():
            history_merged.setdefault(key, []).extend(float(v) for v in vals)

    if epochs_finetune > 0:
        base_model.trainable = True
        for idx, layer in enumerate(base_model.layers):
            if idx < fine_tune_at or isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr_finetune),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        hist2 = model.fit(train_ds, epochs=epochs_finetune, **fit_kwargs)
        for key, vals in hist2.history.items():
            history_merged.setdefault(key, []).extend(float(v) for v in vals)

    return history_merged


def predict_with_confidence(
    model: tf.keras.Model,
    image_paths: Sequence[str | Path],
    class_names: Sequence[str],
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 16,
) -> pd.DataFrame:
    """Predict class labels and max-probability confidences for a list of image paths."""
    ds = build_tf_dataset(
        image_paths=image_paths,
        labels=None,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )
    probs = model.predict(ds, verbose=0)
    pred_indices = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1)

    return pd.DataFrame(
        {
            "predicted_idx": pred_indices.astype(int),
            "predicted_label": [class_names[int(i)] for i in pred_indices],
            "confidence": [round(float(c), 4) for c in confidences],
        }
    )


def evaluate_predictions(
    test_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    label_column: str,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute unseen-site accuracy, confusion matrix, classification report, and wrong examples."""
    if len(test_df) != len(pred_df):
        raise ValueError("test_df and pred_df must have the same number of rows")

    y_true = test_df["label_idx"].to_numpy(dtype=int)
    y_pred = pred_df["predicted_idx"].to_numpy(dtype=int)
    label_indices = list(range(len(class_names)))

    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=list(class_names),
        output_dict=False,
        zero_division=0,
    )

    combined = test_df[["photo_id", "site_id", "image_path", label_column]].copy().reset_index(drop=True)
    combined = combined.rename(columns={label_column: "true_label"})
    combined["predicted_label"] = pred_df["predicted_label"].values
    combined["confidence"] = pred_df["confidence"].values
    misclassified = combined[combined["true_label"] != combined["predicted_label"]].reset_index(drop=True)

    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "misclassified": misclassified,
        "n_test": int(len(test_df)),
        "test_sites": sorted(test_df["site_id"].unique().tolist()),
    }


def save_evaluation_artifacts(
    eval_result: dict[str, Any],
    label_column: str,
    class_names: Sequence[str],
    reports_dir: str | Path,
    class_counts: dict[str, int] | None = None,
    is_dummy: bool = False,
) -> dict[str, Path]:
    """Save confusion matrix image, accuracy report files, and misclassified examples."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    cm: np.ndarray = eval_result["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    title_suffix = " (DUMMY TEST RUN - NOT REAL ACCURACY)" if is_dummy else " (Unseen Sites)"
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        ylabel="True label",
        xlabel="Predicted label",
        title=f"{label_column.title()} Confusion Matrix{title_suffix}",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col,
                row,
                str(int(cm[row, col])),
                ha="center",
                va="center",
                color="white" if cm[row, col] > thresh else "black",
            )
    fig.tight_layout()
    cm_path = out_dir / f"{label_column}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    saved["confusion_matrix_png"] = cm_path

    json_payload = {
        "label_column": label_column,
        "is_dummy": bool(is_dummy),
        "accuracy": float(eval_result["accuracy"]),
        "n_test": int(eval_result["n_test"]),
        "test_sites": eval_result["test_sites"],
        "class_counts": class_counts or {},
        "classification_report": eval_result["classification_report"],
    }
    json_path = out_dir / f"{label_column}_accuracy_report.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    saved["accuracy_report_json"] = json_path

    banner = (
        "*** DUMMY TEST OUTPUT ONLY - DO NOT REPORT AS REAL PROJECT ACCURACY ***\n\n"
        if is_dummy
        else ""
    )
    txt_lines = [
        banner + f"Classifier: {label_column}",
        f"Test sites (held out): {', '.join(eval_result['test_sites'])}",
        f"Test photo count: {eval_result['n_test']}",
        f"Unseen-site accuracy: {eval_result['accuracy']:.4f}",
        "",
        "Class counts (all labelled photos):",
    ]
    for cls_name, count in (class_counts or {}).items():
        txt_lines.append(f"  - {cls_name}: {count}")
    txt_lines.extend(["", "Classification report:", eval_result["classification_report_text"]])
    txt_path = out_dir / f"{label_column}_accuracy_report.txt"
    txt_path.write_text("\n".join(txt_lines), encoding="utf-8")
    saved["accuracy_report_txt"] = txt_path

    misclassified: pd.DataFrame = eval_result["misclassified"]
    mis_csv_path = out_dir / f"{label_column}_misclassified.csv"
    misclassified.to_csv(mis_csv_path, index=False)
    saved["misclassified_csv"] = mis_csv_path

    if not misclassified.empty:
        sample = misclassified.head(6)
        cols = min(3, len(sample))
        rows = int(np.ceil(len(sample) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax in axes_arr:
            ax.axis("off")
        for idx, (_, row_data) in enumerate(sample.iterrows()):
            with Image.open(row_data["image_path"]) as img:
                axes_arr[idx].imshow(img.convert("RGB"))
            axes_arr[idx].set_title(
                f"{row_data['photo_id']} ({row_data['site_id']})\n"
                f"True: {row_data['true_label']}\n"
                f"Pred: {row_data['predicted_label']} ({row_data['confidence']:.2f})",
                fontsize=9,
            )
        fig.suptitle(f"{label_column.title()} Misclassified Examples{title_suffix}", fontsize=11)
        fig.tight_layout()
        mis_png_path = out_dir / f"{label_column}_misclassified.png"
        fig.savefig(mis_png_path, dpi=150)
        plt.close(fig)
        saved["misclassified_png"] = mis_png_path

    return saved
