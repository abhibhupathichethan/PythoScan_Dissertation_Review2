"""Verify PhytoScan ResNet50 weights and binary classifier head integrity."""

from __future__ import annotations

import argparse
import os
import re
import struct
import zipfile
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT_DIR / "shared" / "plantVillage.ts"
DEFAULT_HEAD_PATH = ROOT_DIR / "models" / "resnet_head_finetuned.bin"
DEFAULT_NPZ_PATH = ROOT_DIR / "models" / "resnet_weights.npz"


def load_catalog_class_ids(catalog_path: Path = CATALOG_PATH) -> list[str]:
    text = catalog_path.read_text(encoding="utf-8")
    array_section = text.split("export const MODEL_BENCHMARKS", 1)[0]
    return re.findall(r"id:\s*'([^']+)'", array_section)


def inspect_head_binary(head_path: Path, catalog_count: int) -> dict:
    if not head_path.exists():
        raise FileNotFoundError(f"Classifier head not found: {head_path}")

    size_bytes = head_path.stat().st_size
    expected_38 = (2048 * 256 + 256 + 256 * 38 + 38) * 4
    expected_catalog = (2048 * 256 + 256 + 256 * catalog_count + catalog_count) * 4

    if size_bytes == expected_catalog:
        layout = f"{catalog_count}-class"
        num_classes = catalog_count
    elif size_bytes == expected_38:
        layout = "38-class (legacy)"
        num_classes = 38
    else:
        raise ValueError(
            f"Unexpected binary size {size_bytes} bytes; expected {expected_38} (38-class) or {expected_catalog} ({catalog_count}-class)."
        )

    raw = head_path.read_bytes()
    arr = np.frombuffer(raw, dtype="<f4")
    finite_count = int(np.isfinite(arr).sum())
    nonzero_count = int(np.count_nonzero(arr))

    off = 2048 * 256 + 256
    pred_w = arr[off : off + 256 * num_classes].reshape(256, num_classes)
    pred_b = arr[off + 256 * num_classes :]

    return {
        "path": str(head_path),
        "size_bytes": size_bytes,
        "layout": layout,
        "num_classes": num_classes,
        "total_floats": int(arr.size),
        "finite_floats": finite_count,
        "nonzero_floats": nonzero_count,
        "pred_w_shape": list(pred_w.shape),
        "pred_b_shape": list(pred_b.shape),
        "pred_b_min": float(pred_b.min()),
        "pred_b_max": float(pred_b.max()),
    }


def compare_head_with_npz(head_path: Path, npz_path: Path) -> dict | None:
    if not npz_path.exists():
        return None

    with zipfile.ZipFile(npz_path, "r") as zf:
        names = zf.namelist()
        if len(names) < 322:
            raise ValueError(f"Expected 322 arrays in {npz_path}, found {len(names)}")
        npz_data = np.load(npz_path)
        hd_w = npz_data["arr_318"]
        hd_b = npz_data["arr_319"]
        pred_w = npz_data["arr_320"]
        pred_b = npz_data["arr_321"]

    raw = np.frombuffer(head_path.read_bytes(), dtype="<f4")
    off_hd_w = 2048 * 256
    head_hd_w = raw[:off_hd_w].reshape(2048, 256)
    head_hd_b = raw[off_hd_w : off_hd_w + 256]

    return {
        "npz_arrays": len(names),
        "head_dense_max_abs_diff": float(np.max(np.abs(head_hd_w - hd_w))),
        "head_bias_max_abs_diff": float(np.max(np.abs(head_hd_b - hd_b))),
        "npz_pred_shape": list(pred_w.shape),
        "npz_pred_bias_shape": list(pred_b.shape),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PhytoScan weights and binary head.")
    parser.add_argument("--head", type=Path, default=DEFAULT_HEAD_PATH)
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ_PATH)
    args = parser.parse_args()

    class_ids = load_catalog_class_ids()
    print(f"Catalog classes in shared/plantVillage.ts: {len(class_ids)}")
    head_info = inspect_head_binary(args.head, len(class_ids))
    for k, v in head_info.items():
        print(f"  {k}: {v}")

    cmp_info = compare_head_with_npz(args.head, args.npz)
    if cmp_info is None:
        print(f"NPZ backbone not found at {args.npz} (skipping provenance diff).")
    else:
        print("NPZ provenance comparison:")
        for k, v in cmp_info.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
