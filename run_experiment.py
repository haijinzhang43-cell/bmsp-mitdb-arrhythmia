"""MIT-BIH 心律失常心搏分类完整实验入口。

用法：
    python download_data.py
    python run_experiment.py [--data-dir data/mitdb] [--results-dir results] [--seed 42]

流水线：
    采集理解 → 0.5–40 Hz 零相位带通 → Pan-Tompkins R 峰检测 → 心搏切分
    → 形态学/RR-HRV/频域/Haar 特征 → 类别不平衡建模 → 记录级验证与测试
    → 5 折记录级交叉验证 → 定点化敏感度分析 → 图表与指标输出
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src import config, data_io, evaluation, features, models, pan_tompkins, preprocessing, quantization, segmentation


def record_level_split(
    record_ids: np.ndarray,
    y: np.ndarray,
    seed: int = config.SEED,
    n_splits: int = 7,
):
    """分层记录级划分：记录不跨集，且各折的 AAMI 五类比例尽量一致。

    采用 StratifiedGroupKFold 将 44 条记录分为 7 组：
    第 1 组作测试（约 14% 记录），第 2 组作验证（约 14%），其余 5 组作训练（约 72%）。
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy = np.zeros(record_ids.size)
    rec_to_fold: dict[int, int] = {}
    for fold, (_, te_idx) in enumerate(sgkf.split(dummy, y, groups=record_ids)):
        for r in np.unique(record_ids[te_idx]):
            rec_to_fold[int(r)] = fold
    splits = {
        "test": {r for r, f in rec_to_fold.items() if f == 0},
        "val": {r for r, f in rec_to_fold.items() if f == 1},
        "train": {r for r, f in rec_to_fold.items() if f >= 2},
    }
    return splits, {k: sorted(v) for k, v in splits.items()}


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    if not rows:
        return
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser(description="MIT-BIH 心律失常心搏分类实验")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    data_dir, out_dir = args.data_dir, args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed

    if len(data_io.list_records(data_dir)) < 48:
        print("[1/7] 下载 MIT-BIH 数据库...")
        data_io.download_mitdb(data_dir)

    print("[1/7] 读取记录与专家标注...", flush=True)
    records = data_io.load_all_records(data_dir)
    print(f"  有效记录 {len(records)} 条（已剔除起搏记录 {sorted(config.EXCLUDED_RECORDS)}）")

    print("[2/7] 带通滤波 + Pan-Tompkins 检测 + 心搏切分 + 特征提取...", flush=True)
    sos = preprocessing.design_bandpass()
    X_parts, y_parts, rid_parts = [], [], []
    det_rows = []
    det_tp = det_fp = det_fn = det_ref = det_est = 0
    feature_names = None
    plot_payload = None

    for k, rec in enumerate(records, 1):
        filtered = preprocessing.bandpass_filter(rec.signal, sos=sos)
        det = pan_tompkins.pan_tompkins(filtered, fs=rec.fs)
        dm = pan_tompkins.evaluate_detection(det.r_peaks, rec.ann_samples, fs=rec.fs)
        det_tp += dm["TP"]
        det_fp += dm["FP"]
        det_fn += dm["FN"]
        det_ref += dm["reference_beats"]
        det_est += dm["detected_beats"]
        det_rows.append({
            "record_id": rec.record_id,
            "lead": rec.lead_name,
            "reference_beats": dm["reference_beats"],
            "detected_beats": dm["detected_beats"],
            "TP": dm["TP"], "FP": dm["FP"], "FN": dm["FN"],
            "sensitivity": round(dm["sensitivity"], 5),
            "positive_predictivity": round(dm["positive_predictivity"], 5),
            "f1": round(dm["f1"], 5),
        })
        seg = segmentation.segment_record(rec, filtered, det.r_peaks, fs=rec.fs)
        X, names = features.extract_features(seg, fs=rec.fs)
        feature_names = names
        X_parts.append(X)
        y_parts.append(seg.labels)
        rid_parts.append(seg.record_ids)
        if rec.record_id == 208:
            plot_payload = (rec, filtered, det)
        if k % 10 == 0 or k == len(records):
            print(f"  已处理 {k}/{len(records)} 条记录，累计心搏 {sum(x.shape[0] for x in X_parts):,}", flush=True)

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    rid = np.concatenate(rid_parts)
    se = det_tp / (det_tp + det_fn) if (det_tp + det_fn) else 0.0
    pp = det_tp / (det_tp + det_fp) if (det_tp + det_fp) else 0.0
    det_summary = {
        "reference_beats": int(det_ref),
        "detected_beats": int(det_est),
        "TP": int(det_tp), "FP": int(det_fp), "FN": int(det_fn),
        "sensitivity": se, "positive_predictivity": pp,
        "f1": 2 * se * pp / (se + pp) if (se + pp) else 0.0,
        "tolerance_s": config.DETECTION_TOLERANCE_S,
        "per_record": det_rows,
    }
    print(f"  R 峰检测：SE={se:.4f}, PP={pp:.4f}, F1={det_summary['f1']:.4f}")
    print(f"  特征矩阵：{X.shape}，AAMI 分布：{dict(Counter(y.tolist()))}")

    # ---- 图表 1：流水线中间信号 ----
    if plot_payload:
        evaluation.plot_pipeline_signals(*plot_payload, out_dir / "fig01_pan_tompkins_pipeline.png")

    print("[3/7] 记录级划分训练/验证/测试集...", flush=True)
    splits, split_records = record_level_split(rid, y, seed)
    masks = {
        "train": np.isin(rid, list(splits["train"])),
        "val": np.isin(rid, list(splits["val"])),
        "test": np.isin(rid, list(splits["test"])),
    }
    split_counts = {
        sp: {c: int(np.sum(y[masks[sp]] == c)) for c in config.CLASS_LABELS}
        for sp in masks
    }
    evaluation.plot_class_distribution(split_counts, out_dir / "fig02_class_distribution.png")

    print("[4/7] 训练四类分类器并在验证集选择最优模型...", flush=True)
    X_tr, y_tr = X[masks["train"]], y[masks["train"]]
    X_va, y_va = X[masks["val"]], y[masks["val"]]
    X_te, y_te = X[masks["test"]], y[masks["test"]]

    fitted, val_results, test_results = {}, {}, {}
    for name in config.ESTIMATORS:
        ts = time.time()
        pipe = models.fit_model(name, X_tr, y_tr, seed)
        fitted[name] = pipe
        val_results[name] = models.evaluate_predictions(y_va, pipe.predict(X_va))
        test_results[name] = models.evaluate_predictions(y_te, pipe.predict(X_te))
        print(f"  {name:6s} val macro-F1={val_results[name]['macro_f1']:.4f} "
              f"| test macro-F1={test_results[name]['macro_f1']:.4f} "
              f"({time.time()-ts:.1f}s)", flush=True)

    best_name = max(val_results, key=lambda k: val_results[k]["macro_f1"])
    best_pipe = fitted[best_name]
    best_test = test_results[best_name]
    print(f"  → 验证集最优模型：{best_name}（val macro-F1={val_results[best_name]['macro_f1']:.4f}）")

    ablation = models.ablation_unweighted_rf(X_tr, y_tr, X_te, y_te, seed)
    comparison_rows = []
    for name in config.ESTIMATORS:
        m = test_results[name]
        comparison_rows.append({
            "model": name,
            "val_macro_f1": round(val_results[name]["macro_f1"], 5),
            **{k: round(m[k], 5) for k in ("accuracy", "balanced_accuracy", "macro_f1", "core4_macro_f1", "core3_macro_f1", "weighted_f1")},
        })
    comparison_rows.append({
        "model": "rf_unweighted(ablation)",
        "val_macro_f1": None,
        **{k: round(ablation[k], 5) for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")},
    })
    write_csv(out_dir / "model_comparison.csv", comparison_rows)
    evaluation.plot_model_comparison(comparison_rows, out_dir / "fig03_model_comparison.png")
    evaluation.plot_confusion_matrix(
        best_test["confusion_matrix"], out_dir / "fig04_confusion_matrix.png",
        title=f"Test-Set Confusion Matrix — {best_name} (Row-Normalized)",
    )

    # RF 特征重要性（用于解释模型的生理合理性）
    rf_pipe = fitted["rf"]
    importances = rf_pipe.named_steps["clf"].feature_importances_
    evaluation.plot_feature_importance(
        feature_names, importances, out_dir / "fig05_feature_importance.png"
    )
    imp_rows = sorted(
        [{"feature": n, "importance": float(v)} for n, v in zip(feature_names, importances)],
        key=lambda r: r["importance"], reverse=True,
    )
    write_csv(out_dir / "feature_importance.csv", imp_rows)

    print("[5/7] 5 折记录级分层交叉验证...", flush=True)
    sgkf = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)
    cv_rows = []
    for fold, (tr_i, te_i) in enumerate(sgkf.split(X, y, groups=rid), 1):
        pipe = models.fit_model(best_name, X[tr_i], y[tr_i], seed)
        m = models.evaluate_predictions(y[te_i], pipe.predict(X[te_i]))
        cv_rows.append({"fold": fold, "n_train": int(tr_i.size), "n_test": int(te_i.size),
                        "macro_f1": round(m["macro_f1"], 5), "accuracy": round(m["accuracy"], 5),
                        "weighted_f1": round(m["weighted_f1"], 5)})
        print(f"  fold {fold}: macro-F1={m['macro_f1']:.4f}", flush=True)
    cv_f1 = [r["macro_f1"] for r in cv_rows]
    cv_summary = {
        "model": best_name,
        "folds": cv_rows,
        "macro_f1_mean": float(np.mean(cv_f1)),
        "macro_f1_std": float(np.std(cv_f1)),
    }
    write_csv(out_dir / "cv_results.csv", cv_rows)

    print("[6/7] 定点化敏感度分析（嵌入式/ASIC 视角）...", flush=True)
    q_rows = quantization.fixed_point_sweep(
        best_pipe, X_tr, X_te, y_te,
        bits_list=config.FIXED_POINT_BITS,
        metric_fn=lambda yt, yp: models.evaluate_predictions(yt, yp),
    )
    write_csv(out_dir / "quantization.csv", q_rows)
    evaluation.plot_quantization(q_rows, best_test["macro_f1"], out_dir / "fig06_fixed_point_sweep.png")

    print("[7/7] 汇总持久化结果...", flush=True)
    summary = {
        "seed": seed,
        "dataset": "MIT-BIH Arrhythmia Database 1.0.0 (PhysioNet)",
        "fs_hz": config.FS,
        "bandpass_hz": [config.BAND_LOW, config.BAND_HIGH],
        "records_used": len(records),
        "records_excluded": sorted(config.EXCLUDED_RECORDS),
        "split_records": split_records,
        "n_beats": int(y.size),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "class_distribution": dict(Counter(y.tolist())),
        "split_counts": split_counts,
        "detection": det_summary,
        "best_model_by_val_macro_f1": best_name,
        "best_model_test": best_test,
        "val_results": val_results,
        "test_results": test_results,
        "ablation_unweighted_rf": ablation,
        "cv": cv_summary,
        "fixed_point_sweep": q_rows,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    per_class_rows = [
        {"class": c, "name": config.CLASS_NAMES[c], **best_test["per_class"][c]}
        for c in config.CLASS_LABELS
    ]
    write_csv(out_dir / "per_class_report.csv", per_class_rows)
    write_csv(out_dir / "detection_per_record.csv", det_rows)
    (out_dir / "best_model_report.txt").write_text(
        best_test["classification_report"], encoding="utf-8"
    )

    print("\n" + "=" * 64)
    print(f"最优模型：{best_name} | 测试集 Macro-F1={best_test['macro_f1']:.4f} "
          f"| 核心四类 Macro-F1={best_test['core4_macro_f1']:.4f} "
          f"| 核心三类 Macro-F1={best_test['core3_macro_f1']:.4f} "
          f"| Accuracy={best_test['accuracy']:.4f}")
    print(best_test["classification_report"])
    print(f"5 折记录级 CV Macro-F1 = {cv_summary['macro_f1_mean']:.4f} ± {cv_summary['macro_f1_std']:.4f}")
    print(f"总耗时 {summary['elapsed_seconds']}s；结果目录：{out_dir}")
    print("=" * 64)


if __name__ == "__main__":
    main()
