"""Evaluate trained PhytoScan ResNet50 model on held-out test split.

Outputs accuracy, top-3 accuracy, macro/weighted precision, recall, F1-score,
confusion matrix, per-class classification report, and raw + calibrated ECE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)

from train_resnet50 import make_dataset
from verify_weights import load_catalog_class_ids

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT_DIR / "models" / "dataset_split_manifest.json"
DEFAULT_KERAS = ROOT_DIR / "models" / "resnet50_plant_disease.keras"
DEFAULT_CALIBRATION = ROOT_DIR / "models" / "calibration.json"
DEFAULT_OUT_METRICS = ROOT_DIR / "models" / "evaluation_metrics.json"


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(
                float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask]))
            )
    return float(ece)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PhytoScan held-out test split.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model", type=Path, default=DEFAULT_KERAS)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_METRICS)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    test_pairs = manifest["test"]
    test_paths = [p for p, _ in test_pairs]
    test_labels = np.array([int(y) for _, y in test_pairs], dtype=np.int64)
    class_ids = manifest.get("class_ids") or load_catalog_class_ids()

    temperature = 1.0
    if args.calibration.exists():
        temperature = float(
            json.loads(args.calibration.read_text(encoding="utf-8")).get("temperature", 1.0)
        )

    model = tf.keras.models.load_model(args.model)
    test_ds = make_dataset(
        test_paths, test_labels.tolist(), args.batch_size, augment=False, shuffle=False
    )

    logits = model.predict(test_ds)
    probs_raw = tf.nn.softmax(logits, axis=1).numpy()
    probs_cal = tf.nn.softmax(logits / temperature, axis=1).numpy()
    preds = np.argmax(probs_cal, axis=1)

    acc = float(accuracy_score(test_labels, preds))
    top3_acc = float(
        top_k_accuracy_score(
            test_labels, probs_cal, k=min(3, len(class_ids)), labels=list(range(len(class_ids)))
        )
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        test_labels, preds, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        test_labels, preds, average="weighted", zero_division=0
    )
    ece_raw = compute_ece(probs_raw, test_labels)
    ece_cal = compute_ece(probs_cal, test_labels)
    cm = confusion_matrix(
        test_labels, preds, labels=list(range(len(class_ids)))
    ).tolist()
    report = classification_report(
        test_labels,
        preds,
        labels=list(range(len(class_ids))),
        target_names=class_ids,
        output_dict=True,
        zero_division=0,
    )

    metrics_payload = {
        "test_samples": int(len(test_labels)),
        "num_classes": len(class_ids),
        "calibration_temperature": temperature,
        "accuracy": acc,
        "top3_accuracy": top3_acc,
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(p_weighted),
        "weighted_recall": float(r_weighted),
        "weighted_f1": float(f1_weighted),
        "raw_expected_calibration_error": ece_raw,
        "calibrated_expected_calibration_error": ece_cal,
        "confusion_matrix": cm,
        "per_class": report,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(
        f"Accuracy: {acc:.4f} | Top-3: {top3_acc:.4f} | Macro F1: {f1_macro:.4f} | ECE (raw->cal): {ece_raw:.4f}->{ece_cal:.4f}"
    )
    print(f"Saved evaluation report to {args.out}")


if __name__ == "__main__":
    main()
