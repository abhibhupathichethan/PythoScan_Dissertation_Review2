"""Train/fine-tune ResNet50 plant disease classifier (38 or 47 classes),
fit validation temperature scaling, and export BOTH:
  - models/resnet_weights_finetuned.npz (full 322-array ResNet50 backbone + head)
  - models/resnet_head_finetuned.bin (dense classifier head binary)
  - models/calibration.json (validation temperature scaling)

Expected dataset directory layout (supports one or more dataset roots, e.g. PlantVillage + PlantDoc):
  dataset_root/
    Apple___Apple_scab/
      img1.jpg
      ...
    Tomato___Septoria_leaf_spot/
      ...

Split strategy (matching Dissertation Review I PPT):
  70% Training | 15% Validation | 15% Testing (stratified)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.optimize import minimize_scalar
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from verify_weights import load_catalog_class_ids

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_HEAD = ROOT_DIR / "models" / "resnet_head_finetuned.bin"
DEFAULT_OUT_NPZ = ROOT_DIR / "models" / "resnet_weights_finetuned.npz"
DEFAULT_SPLIT_MANIFEST = ROOT_DIR / "models" / "dataset_split_manifest.json"
DEFAULT_CALIBRATION = ROOT_DIR / "models" / "calibration.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_samples(
    dataset_dirs: list[Path], class_ids: list[str]
) -> tuple[list[str], list[int], list[str]]:
    class_to_idx = {cid: i for i, cid in enumerate(class_ids)}
    paths: list[str] = []
    labels: list[int] = []
    present_set: set[str] = set()

    for dataset_dir in dataset_dirs:
        if not dataset_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
        for cid in class_ids:
            cdir = dataset_dir / cid
            if not cdir.is_dir():
                continue
            files = sorted(
                str(p)
                for p in cdir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if files:
                present_set.add(cid)
                idx = class_to_idx[cid]
                paths.extend(files)
                labels.extend([idx] * len(files))

    if not paths:
        raise ValueError(
            "No class subdirectories matching shared/plantVillage.ts found in provided dataset paths."
        )
    present_classes = [cid for cid in class_ids if cid in present_set]
    return paths, labels, present_classes


def make_dataset(
    paths: list[str],
    labels: list[int],
    batch_size: int,
    augment: bool,
    shuffle: bool,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=42, reshuffle_each_iteration=True)

    def _load(path_tensor: tf.Tensor, label: tf.Tensor):
        raw = tf.io.read_file(path_tensor)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [256, 256])
        if augment:
            img = tf.image.random_crop(img, size=[224, 224, 3])
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.random_brightness(img, max_delta=0.14)
            img = tf.image.random_contrast(img, lower=0.88, upper=1.12)
            img = tf.image.random_saturation(img, lower=0.88, upper=1.12)
        else:
            img = tf.image.resize_with_crop_or_pad(img, 224, 224)
        img = tf.keras.applications.resnet50.preprocess_input(tf.cast(img, tf.float32))
        return img, label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_resnet50_model(
    num_classes: int, npz_path: Path | None = None
) -> tuple[tf.keras.Model, tf.keras.Model]:
    use_npz = npz_path is not None and npz_path.exists()
    backbone = tf.keras.applications.ResNet50(
        include_top=False,
        weights=None if use_npz else "imagenet",
        input_shape=(224, 224, 3),
        pooling="avg",
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = backbone(inputs, training=False)
    x = tf.keras.layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="head_dense",
    )(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation=None,
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="pred_logits",
    )(x)
    model = tf.keras.Model(inputs, outputs)

    if use_npz and npz_path is not None:
        npz = np.load(npz_path)
        backbone_weights = [npz[f"arr_{i}"] for i in range(318)]
        backbone.set_weights(backbone_weights)

        hd_w, hd_b = npz["arr_318"], npz["arr_319"]
        pr_w, pr_b = npz["arr_320"], npz["arr_321"]
        model.get_layer("head_dense").set_weights([hd_w, hd_b])
        if pr_w.shape[1] == num_classes:
            model.get_layer("pred_logits").set_weights([pr_w, pr_b])
        else:
            w_init, b_init = model.get_layer("pred_logits").get_weights()
            copy_c = min(pr_w.shape[1], num_classes)
            w_init[:, :copy_c] = pr_w[:, :copy_c]
            b_init[:copy_c] = pr_b[:copy_c]
            model.get_layer("pred_logits").set_weights([w_init, b_init])
        print(f"Warm-started all 318 backbone arrays + head from {npz_path}")

    return model, backbone


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    def _nll(temp: float) -> float:
        scaled = val_logits / temp
        scaled -= np.max(scaled, axis=1, keepdims=True)
        log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(len(val_labels)), val_labels]))

    res = minimize_scalar(_nll, bounds=(0.3, 4.0), method="bounded")
    return float(res.x)


def export_model_artifacts(
    model: tf.keras.Model,
    backbone: tf.keras.Model,
    out_head_path: Path,
    out_npz_path: Path,
) -> None:
    head_dense = model.get_layer("head_dense")
    pred_layer = model.get_layer("pred_logits")
    hd_w, hd_b = head_dense.get_weights()
    pr_w, pr_b = pred_layer.get_weights()

    packed = np.concatenate(
        [
            hd_w.astype("<f4").ravel(),
            hd_b.astype("<f4").ravel(),
            pr_w.astype("<f4").ravel(),
            pr_b.astype("<f4").ravel(),
        ]
    )
    out_head_path.parent.mkdir(parents=True, exist_ok=True)
    out_head_path.write_bytes(packed.tobytes())
    print(f"Exported classifier head binary: {out_head_path} ({out_head_path.stat().st_size} bytes)")

    all_arrays = [w.astype(np.float32) for w in backbone.get_weights()] + [
        hd_w.astype(np.float32),
        hd_b.astype(np.float32),
        pr_w.astype(np.float32),
        pr_b.astype(np.float32),
    ]
    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz_path, *all_arrays)
    print(f"Exported full fine-tuned backbone+head NPZ ({len(all_arrays)} arrays): {out_npz_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PhytoScan ResNet50 classifier.")
    parser.add_argument(
        "--dataset",
        type=Path,
        nargs="+",
        required=True,
        help="One or more root folders with class subfolders (e.g. PlantVillage PlantDoc).",
    )
    parser.add_argument("--classes", type=int, choices=[38, 47], default=47)
    parser.add_argument("--epochs-head", type=int, default=10)
    parser.add_argument("--epochs-finetune", type=int, default=12)
    parser.add_argument("--finetune-layers", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--init-npz", type=Path, default=ROOT_DIR / "models" / "resnet_weights.npz")
    parser.add_argument("--out-head", type=Path, default=DEFAULT_OUT_HEAD)
    parser.add_argument("--out-npz", type=Path, default=DEFAULT_OUT_NPZ)
    parser.add_argument("--out-keras", type=Path, default=ROOT_DIR / "models" / "resnet50_plant_disease.keras")
    parser.add_argument("--out-calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    args = parser.parse_args()

    all_ids = load_catalog_class_ids()[: args.classes]
    paths, labels, present = collect_samples(args.dataset, all_ids)
    print(f"Found {len(paths)} images across {len(present)}/{len(all_ids)} classes.")

    x_train, x_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=42
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    unique_train = np.unique(y_train)
    weights_arr = compute_class_weight(
        class_weight="balanced", classes=unique_train, y=np.array(y_train)
    )
    class_weight = {int(c): float(w) for c, w in zip(unique_train, weights_arr)}

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(
            {
                "num_classes": len(all_ids),
                "class_ids": all_ids,
                "train": list(zip(x_train, y_train)),
                "val": list(zip(x_val, y_val)),
                "test": list(zip(x_test, y_test)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    train_ds = make_dataset(x_train, y_train, args.batch_size, augment=True, shuffle=True)
    val_ds = make_dataset(x_val, y_val, args.batch_size, augment=False, shuffle=False)

    model, backbone = build_resnet50_model(len(all_ids), args.init_npz)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]

    # Stage 1: Frozen backbone head adaptation (lr=1e-4)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    # Stage 2: Fine-tune top residual layers (keep BatchNorm frozen for stability)
    backbone.trainable = True
    for layer in backbone.layers[: -args.finetune_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_finetune,
        class_weight=class_weight,
        callbacks=callbacks,
    )

    # Stage 3: Fit post-hoc temperature scaling on validation logits
    val_logits = model.predict(val_ds)
    temperature = fit_temperature(val_logits, np.array(y_val, dtype=np.int64))
    args.out_calibration.parent.mkdir(parents=True, exist_ok=True)
    args.out_calibration.write_text(
        json.dumps({"temperature": round(temperature, 4)}, indent=2),
        encoding="utf-8",
    )
    print(f"Fitted validation calibration temperature T={temperature:.4f}")

    args.out_keras.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out_keras)
    export_model_artifacts(model, backbone, args.out_head, args.out_npz)


if __name__ == "__main__":
    main()
