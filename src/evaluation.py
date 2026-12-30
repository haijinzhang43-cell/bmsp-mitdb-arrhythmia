"""Result visualization and report table figures (English labels for submission)."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline_signals(rec, filtered, det, out_path, window_s: float = 6.0):
    """Plot Pan-Tompkins intermediate signals and detection/annotation agreement."""
    fs = rec.fs
    # Prefer a segment containing a ventricular beat to show morphology differences
    v_idx = np.flatnonzero(rec.ann_symbols == "V")
    center = int(rec.ann_samples[v_idx[len(v_idx) // 2]]) if v_idx.size else int(rec.sig_len // 2)
    lo = max(0, center - int(2.0 * fs))
    hi = min(rec.sig_len, lo + int(window_s * fs))
    t = np.arange(lo, hi) / fs

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(t, rec.signal[lo:hi], color="#9aa5b1", lw=0.9, label="Raw ECG")
    axes[0].plot(t, filtered[lo:hi], color="#1f77b4", lw=1.1, label="0.5–40 Hz Bandpass")
    axes[0].set_ylabel("Amplitude (mV)")
    axes[0].set_title(f"Record {rec.record_id} (Lead {rec.lead_name}) — Pan-Tompkins Pipeline Stages")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t, det.derivative[lo:hi], color="#2ca02c", lw=0.9)
    axes[1].set_ylabel("5-Point Derivative")
    axes[2].plot(t, det.squared[lo:hi], color="#ff7f0e", lw=0.9)
    axes[2].set_ylabel("Squared Derivative")

    axes[3].plot(t, det.mwi[lo:hi], color="#9467bd", lw=1.0, label="150 ms Moving-Window Integration")
    cand = getattr(det, "candidate_peaks", None)
    if cand is not None and np.isfinite(det.thresholds).any():
        valid = (cand >= lo) & (cand < hi) & np.isfinite(det.thresholds)
        if valid.any():
            axes[3].plot(
                cand[valid] / fs, det.thresholds[valid], "r.", ms=2.5,
                label="Adaptive High Threshold TH_I",
            )
    det_win = det.r_peaks[(det.r_peaks >= lo) & (det.r_peaks < hi)]
    ref_win = rec.ann_samples[(rec.ann_samples >= lo) & (rec.ann_samples < hi)]
    axes[3].plot(det_win / fs, det.mwi[det_win], "rv", ms=7, label="Detected R-Peaks")
    axes[3].plot(ref_win / fs, np.full(ref_win.size, det.mwi[lo:hi].max() * 0.92),
                 "k|", ms=12, mew=1.5, label="Expert Annotations")
    axes[3].set_ylabel("Integrated Energy")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.5)
    _save(fig, out_path)


def plot_class_distribution(split_counts: dict, out_path):
    """Plot AAMI five-class distribution across train/validation/test splits."""
    labels = config.CLASS_LABELS
    splits = list(split_counts.keys())
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, sp in enumerate(splits):
        vals = [split_counts[sp].get(c, 0) for c in labels]
        ax.bar(x + (i - 1) * w, vals, w, label=sp)
        for j, v in enumerate(vals):
            ax.text(x[j] + (i - 1) * w, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Beat Count")
    ax.set_title("AAMI EC57 Five-Class Beat Distribution (Record-Level Split)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_yscale("log")
    _save(fig, out_path)


def plot_confusion_matrix(cm, out_path, title="Test-Set Confusion Matrix (Row-Normalized)"):
    cm = np.asarray(cm, dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    pct = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(config.CLASS_LABELS)))
    ax.set_yticks(range(len(config.CLASS_LABELS)))
    ax.set_xticklabels(config.CLASS_LABELS)
    ax.set_yticklabels(config.CLASS_LABELS)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            ax.text(j, i, f"{pct[i, j]:.3f}\n({int(cm[i, j])})",
                    ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, out_path)


def plot_model_comparison(rows: list[dict], out_path):
    """Compare macro-F1 / weighted-F1 / accuracy across models."""
    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (key, label) in enumerate([
        ("macro_f1", "Macro-F1"),
        ("weighted_f1", "Weighted-F1"),
        ("accuracy", "Accuracy"),
    ]):
        vals = [r[key] for r in rows]
        ax.bar(x + (i - 1) * w, vals, w, label=label)
        for j, v in enumerate(vals):
            ax.text(x[j] + (i - 1) * w, v + 0.005, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Model and Ablation Comparison (Test Set)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, out_path)


def plot_feature_importance(names, importances, out_path, top_k: int = 20):
    order = np.argsort(importances)[::-1][:top_k]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(range(top_k), importances[order][::-1], color="#1f77b4")
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([names[i] for i in order[::-1]], fontsize=9)
    ax.set_xlabel("Normalized Feature Importance (Random Forest)")
    ax.set_title(f"Top-{top_k} Key Features")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, out_path)


def plot_quantization(rows: list[dict], baseline_f1: float, out_path):
    bits = [r["bits"] for r in rows]
    f1 = [r["macro_f1"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axhline(baseline_f1, color="gray", ls="--", lw=1.2,
               label=f"Floating-Point Baseline Macro-F1={baseline_f1:.4f}")
    ax.plot(bits, f1, "o-", color="#d62728", lw=1.8, label="Fixed-Point Feature Macro-F1")
    for b, v in zip(bits, f1):
        ax.annotate(f"{v:.4f}", (b, v), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(bits)
    ax.set_xlabel("Fixed-Point Fractional Bit Width (signed)")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(min(min(f1), baseline_f1) - 0.02, 1.02)
    ax.set_title("Fixed-Point Feature Sensitivity Analysis (Embedded / ASIC Deployment)")
    ax.legend()
    ax.grid(alpha=0.25)
    _save(fig, out_path)
