#!/usr/bin/env python3
"""Regenerate all 6 result figures with English-only labels from saved metrics."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("D:/workout/2026-12-29-11-07-46")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / ".pydeps"))

from src import data_io, evaluation, pan_tompkins, preprocessing

RES = ROOT / "results"
metrics = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))

# fig01: Pan-Tompkins pipeline signals (record 208)
rec = data_io.load_record(208)
filtered = preprocessing.bandpass_filter(rec.signal, fs=rec.fs)
det = pan_tompkins.pan_tompkins(filtered, fs=rec.fs)
evaluation.plot_pipeline_signals(rec, filtered, det, RES / "fig01_pan_tompkins_pipeline.png")

# fig02: class distribution
evaluation.plot_class_distribution(metrics["split_counts"], RES / "fig02_class_distribution.png")

# fig03: model comparison
with (RES / "model_comparison.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = [{k: (float(v) if k not in ("model",) and v else (None if not v else v))
             for k, v in r.items()} for r in csv.DictReader(f)]
evaluation.plot_model_comparison(rows, RES / "fig03_model_comparison.png")

# fig04: confusion matrix
evaluation.plot_confusion_matrix(
    metrics["best_model_test"]["confusion_matrix"],
    RES / "fig04_confusion_matrix.png",
    title="Test-Set Confusion Matrix — hgb (Row-Normalized)",
)

# fig05: feature importance
with (RES / "feature_importance.csv").open(encoding="utf-8-sig", newline="") as f:
    fi = list(csv.DictReader(f))
evaluation.plot_feature_importance(
    [r["feature"] for r in fi],
    np.asarray([float(r["importance"]) for r in fi], dtype=float),
    RES / "fig05_feature_importance.png",
)

# fig06: fixed-point sensitivity
evaluation.plot_quantization(
    metrics["fixed_point_sweep"],
    metrics["best_model_test"]["macro_f1"],
    RES / "fig06_fixed_point_sweep.png",
)

print("Regenerated 6 English-only figures in results/")
