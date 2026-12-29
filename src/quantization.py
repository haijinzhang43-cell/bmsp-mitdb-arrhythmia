"""定点化敏感度分析：面向资源受限嵌入式/ASIC 部署的特征字长评估。

模拟标准化特征向量在特征提取前端与分类器之间以有符号定点数传输时的量化误差：
    z_q = round(clip(z / S, -1, 1) * (2^(B-1) - 1)) / (2^(B-1) - 1) * S
其中 B 为小数位宽，S 为训练集 99.9% 分幅值确定的定标因子（含饱和保护）。
"""

from __future__ import annotations

import numpy as np


def fit_scale(Z_train: np.ndarray) -> float:
    """从训练集标准化特征确定定标因子 S。"""
    return float(max(1.0, np.percentile(np.abs(Z_train), 99.9)))


def quantize_standardized(Z: np.ndarray, bits: int, scale: float) -> np.ndarray:
    """将标准化特征量化为有符号定点表示（含饱和）。"""
    qmax = float((1 << (bits - 1)) - 1)
    q = np.clip(np.round(np.clip(Z / scale, -1.0, 1.0) * qmax), -qmax, qmax)
    return (q / qmax) * scale


def fixed_point_sweep(
    pipe,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    bits_list=(8, 10, 12, 14, 16),
    metric_fn=None,
) -> list[dict]:
    """扫描不同定点位宽下的分类性能，返回对比表。"""
    imp = pipe.named_steps["impute"]
    scaler = pipe.named_steps["scale"]
    clf = pipe.named_steps["clf"]

    Z_train = scaler.transform(imp.transform(X_train))
    Z_test = scaler.transform(imp.transform(X_test))
    scale = fit_scale(Z_train)

    rows = []
    for bits in bits_list:
        Zq = quantize_standardized(Z_test, bits, scale)
        pred = clf.predict(Zq)
        m = metric_fn(y_test, pred) if metric_fn else None
        row = {
            "bits": int(bits),
            "qmax": int((1 << (bits - 1)) - 1),
            "scale": round(scale, 4),
            "macro_f1": m["macro_f1"] if m else None,
            "accuracy": m["accuracy"] if m else None,
            "balanced_accuracy": m["balanced_accuracy"] if m else None,
        }
        rows.append(row)
    return rows
