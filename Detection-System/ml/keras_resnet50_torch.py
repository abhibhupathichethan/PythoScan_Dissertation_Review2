"""PyTorch implementation of Keras ResNet50 matching backend/resnet50.ts bit-for-bit,
supporting CUDA GPU fine-tuning and exact export back to:
  - models/resnet_weights_finetuned.npz (322 arrays)
  - models/resnet_head_finetuned.bin
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BN_EPS = 1.001e-5


def _conv_from_keras(k: np.ndarray, b: np.ndarray, stride: int = 1, padding: int = 0) -> nn.Conv2d:
    kh, kw, in_c, out_c = k.shape
    conv = nn.Conv2d(in_c, out_c, kernel_size=(kh, kw), stride=stride, padding=padding, bias=True)
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(np.transpose(k, (3, 2, 0, 1)).copy()))
        conv.bias.copy_(torch.from_numpy(b.copy()))
    return conv


def _conv_to_keras(conv: nn.Conv2d) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().cpu().numpy()
    b = conv.bias.detach().cpu().numpy()
    return (
        np.ascontiguousarray(np.transpose(w, (2, 3, 1, 0)), dtype=np.float32),
        np.ascontiguousarray(b, dtype=np.float32),
    )


def _bn_from_keras(gamma: np.ndarray, beta: np.ndarray, mean: np.ndarray, var: np.ndarray) -> nn.BatchNorm2d:
    num_features = gamma.shape[0]
    bn = nn.BatchNorm2d(num_features, eps=BN_EPS, momentum=0.01)
    with torch.no_grad():
        bn.weight.copy_(torch.from_numpy(gamma.copy()))
        bn.bias.copy_(torch.from_numpy(beta.copy()))
        bn.running_mean.copy_(torch.from_numpy(mean.copy()))
        bn.running_var.copy_(torch.from_numpy(var.copy()))
    return bn


def _bn_to_keras(bn: nn.BatchNorm2d) -> list[np.ndarray]:
    return [
        bn.weight.detach().cpu().numpy().astype(np.float32),
        bn.bias.detach().cpu().numpy().astype(np.float32),
        bn.running_mean.detach().cpu().numpy().astype(np.float32),
        bn.running_var.detach().cpu().numpy().astype(np.float32),
    ]


class KerasBottleneck(nn.Module):
    def __init__(self, arrays: list[np.ndarray], idx: int, stride1: int, has_shortcut: bool) -> None:
        super().__init__()
        self.has_shortcut = has_shortcut

        self.conv1 = _conv_from_keras(arrays[idx], arrays[idx + 1], stride=stride1, padding=0)
        idx += 2
        self.bn1 = _bn_from_keras(arrays[idx], arrays[idx + 1], arrays[idx + 2], arrays[idx + 3])
        idx += 4

        self.conv2 = _conv_from_keras(arrays[idx], arrays[idx + 1], stride=1, padding=1)
        idx += 2
        self.bn2 = _bn_from_keras(arrays[idx], arrays[idx + 1], arrays[idx + 2], arrays[idx + 3])
        idx += 4

        if has_shortcut:
            self.conv0 = _conv_from_keras(arrays[idx], arrays[idx + 1], stride=stride1, padding=0)
            idx += 2
        else:
            self.conv0 = None

        self.conv3 = _conv_from_keras(arrays[idx], arrays[idx + 1], stride=1, padding=0)
        idx += 2

        if has_shortcut:
            self.bn0 = _bn_from_keras(arrays[idx], arrays[idx + 1], arrays[idx + 2], arrays[idx + 3])
            idx += 4
        else:
            self.bn0 = None

        self.bn3 = _bn_from_keras(arrays[idx], arrays[idx + 1], arrays[idx + 2], arrays[idx + 3])
        idx += 4
        self.next_idx = idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        shortcut = self.bn0(self.conv0(x)) if self.has_shortcut else x
        return F.relu(shortcut + out)

    def export_arrays(self) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        out.extend(_conv_to_keras(self.conv1))
        out.extend(_bn_to_keras(self.bn1))
        out.extend(_conv_to_keras(self.conv2))
        out.extend(_bn_to_keras(self.bn2))
        if self.has_shortcut:
            assert self.conv0 is not None and self.bn0 is not None
            out.extend(_conv_to_keras(self.conv0))
        out.extend(_conv_to_keras(self.conv3))
        if self.has_shortcut:
            assert self.bn0 is not None
            out.extend(_bn_to_keras(self.bn0))
        out.extend(_bn_to_keras(self.bn3))
        return out


class KerasResNet50Torch(nn.Module):
    def __init__(self, npz_path: Path, head_bin_path: Path | None = None, num_classes: int = 38) -> None:
        super().__init__()
        npz = np.load(npz_path)
        arrays = [npz[f"arr_{i}"] for i in range(322)]
        self.num_classes = num_classes

        idx = 0
        self.stem_conv = _conv_from_keras(arrays[idx], arrays[idx + 1], stride=2, padding=0)
        idx += 2
        self.stem_bn = _bn_from_keras(arrays[idx], arrays[idx + 1], arrays[idx + 2], arrays[idx + 3])
        idx += 4

        stage_counts = [3, 4, 6, 3]
        stage_strides = [1, 2, 2, 2]
        self.stages = nn.ModuleList()
        for s_idx, count in enumerate(stage_counts):
            blocks = nn.ModuleList()
            for b in range(count):
                blk = KerasBottleneck(arrays, idx, stride1=stage_strides[s_idx] if b == 0 else 1, has_shortcut=(b == 0))
                idx = blk.next_idx
                blocks.append(blk)
            self.stages.append(blocks)

        hd_w, hd_b = arrays[idx], arrays[idx + 1]
        pr_w, pr_b = arrays[idx + 2], arrays[idx + 3]

        if head_bin_path is not None and head_bin_path.exists():
            raw = np.frombuffer(head_bin_path.read_bytes(), dtype="<f4")
            expected_38 = 2048 * 256 + 256 + 256 * 38 + 38
            expected_n = 2048 * 256 + 256 + 256 * num_classes + num_classes
            if raw.size == expected_n:
                off = 2048 * 256
                hd_w = raw[:off].reshape(2048, 256)
                hd_b = raw[off : off + 256]
                off += 256
                pr_w = raw[off : off + 256 * num_classes].reshape(256, num_classes)
                pr_b = raw[off + 256 * num_classes :]
            elif raw.size == expected_38:
                off = 2048 * 256
                hd_w = raw[:off].reshape(2048, 256)
                hd_b = raw[off : off + 256]
                off += 256
                pr_w_38 = raw[off : off + 256 * 38].reshape(256, 38)
                pr_b_38 = raw[off + 256 * 38 :]
                if num_classes == 38:
                    pr_w, pr_b = pr_w_38, pr_b_38
                else:
                    pr_w = np.zeros((256, num_classes), dtype=np.float32)
                    pr_b = np.zeros((num_classes,), dtype=np.float32)
                    pr_w[:, :38] = pr_w_38
                    pr_b[:38] = pr_b_38

        self.head_dense = nn.Linear(2048, 256)
        self.dropout = nn.Dropout(0.3)
        self.pred_logits = nn.Linear(256, num_classes)
        with torch.no_grad():
            self.head_dense.weight.copy_(torch.from_numpy(hd_w.T.copy()))
            self.head_dense.bias.copy_(torch.from_numpy(hd_b.copy()))
            if pr_w.shape[1] == num_classes:
                self.pred_logits.weight.copy_(torch.from_numpy(pr_w.T.copy()))
                self.pred_logits.bias.copy_(torch.from_numpy(pr_b.copy()))
            else:
                nn.init.normal_(self.pred_logits.weight, mean=0.0, std=0.02)
                self.pred_logits.bias.zero_()
                c_copy = min(pr_w.shape[1], num_classes)
                self.pred_logits.weight[:c_copy].copy_(torch.from_numpy(pr_w[:, :c_copy].T.copy()))
                self.pred_logits.bias[:c_copy].copy_(torch.from_numpy(pr_b[:c_copy].copy()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (3, 3, 3, 3))
        x = F.relu(self.stem_bn(self.stem_conv(x)))
        x = F.pad(x, (1, 1, 1, 1))
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=0)
        for stage in self.stages:
            for block in stage:
                x = block(x)
        gap = x.mean(dim=(2, 3))
        h = F.relu(self.head_dense(gap))
        h = self.dropout(h)
        return self.pred_logits(h)

    def export_artifacts(self, out_head_path: Path, out_npz_path: Path) -> None:
        hd_w = np.ascontiguousarray(self.head_dense.weight.detach().cpu().numpy().T, dtype=np.float32)
        hd_b = np.ascontiguousarray(self.head_dense.bias.detach().cpu().numpy(), dtype=np.float32)
        pr_w = np.ascontiguousarray(self.pred_logits.weight.detach().cpu().numpy().T, dtype=np.float32)
        pr_b = np.ascontiguousarray(self.pred_logits.bias.detach().cpu().numpy(), dtype=np.float32)

        packed = np.concatenate(
            [
                hd_w.astype("<f4").ravel(order="C"),
                hd_b.astype("<f4").ravel(order="C"),
                pr_w.astype("<f4").ravel(order="C"),
                pr_b.astype("<f4").ravel(order="C"),
            ]
        )
        out_head_path.parent.mkdir(parents=True, exist_ok=True)
        out_head_path.write_bytes(packed.tobytes())

        all_arrays: list[np.ndarray] = []
        all_arrays.extend(_conv_to_keras(self.stem_conv))
        all_arrays.extend(_bn_to_keras(self.stem_bn))
        for stage in self.stages:
            for block in stage:
                all_arrays.extend(block.export_arrays())
        all_arrays.extend([hd_w, hd_b, pr_w, pr_b])
        all_arrays = [np.ascontiguousarray(a, dtype="<f4") for a in all_arrays]
        out_npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_npz_path, *all_arrays)
