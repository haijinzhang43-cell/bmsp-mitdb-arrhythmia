"""以检测到的 R 峰为中心切分心搏，并按 AAMI 标准赋予类别标签。"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import config
from .data_io import ECGRecord, to_aami


@dataclass
class BeatSegment:
    beats: np.ndarray            # (n_beats, BEAT_LEN)，单位 mV
    labels: np.ndarray           # (n_beats,)，AAMI 五类
    raw_symbols: np.ndarray      # 对应的 MIT-BIH 原始符号
    r_peaks: np.ndarray          # 检测到的 R 峰位置（样本点）
    record_ids: np.ndarray       # 来源记录编号
    rr_pre: np.ndarray           # 前一 RR 间期（样本点）
    rr_post: np.ndarray          # 后一 RR 间期（样本点）


def match_detected_to_reference(
    detected: np.ndarray,
    ref_samples: np.ndarray,
    ref_symbols: np.ndarray,
    fs: int = config.FS,
    tolerance_s: float = config.DETECTION_TOLERANCE_S,
):
    """一对一最近邻匹配检测峰与专家标注，返回 (det_idx, ref_idx, symbols)。"""
    det = np.asarray(detected, dtype=np.int64)
    ref = np.asarray(ref_samples, dtype=np.int64)
    sym = np.asarray(ref_symbols)
    tol = int(round(tolerance_s * fs))

    used = np.zeros(ref.size, dtype=bool)
    d_idx, r_idx, matched_sym = [], [], []
    j = 0
    for i, d in enumerate(det):
        while j < ref.size and ref[j] < d - tol:
            j += 1
        k = j
        best_dist = tol + 1
        best_ref = -1
        while k < ref.size and ref[k] <= d + tol:
            if not used[k] and abs(int(ref[k]) - int(d)) < best_dist:
                best_dist = abs(int(ref[k]) - int(d))
                best_ref = k
            k += 1
        if best_ref >= 0:
            used[best_ref] = True
            d_idx.append(i)
            r_idx.append(best_ref)
            matched_sym.append(sym[best_ref])
    return (
        np.asarray(d_idx, dtype=np.int64),
        np.asarray(r_idx, dtype=np.int64),
        np.asarray(matched_sym),
    )


def segment_record(
    rec: ECGRecord,
    filtered: np.ndarray,
    detected_r: np.ndarray,
    pre: int = config.BEAT_PRE,
    post: int = config.BEAT_POST,
    fs: int = config.FS,
) -> BeatSegment:
    """切分单条记录的心搏窗口，并关联专家标注。"""
    d_idx, _, raw_sym = match_detected_to_reference(
        detected_r, rec.ann_samples, rec.ann_symbols, fs=fs
    )
    r_peaks = detected_r[d_idx]
    n = filtered.size
    valid = (r_peaks >= pre + 1) & (r_peaks + post < n - 1)
    r_peaks = r_peaks[valid]
    raw_sym = raw_sym[valid]

    beats = np.stack(
        [filtered[r - pre : r + post] for r in r_peaks], axis=0
    )
    labels = np.array([to_aami(str(s)) for s in raw_sym])
    rr_pre = np.concatenate(([np.nan], np.diff(r_peaks)))
    rr_post = np.concatenate((np.diff(r_peaks), [np.nan]))
    return BeatSegment(
        beats=beats,
        labels=labels,
        raw_symbols=raw_sym,
        r_peaks=r_peaks,
        record_ids=np.full(r_peaks.size, rec.record_id, dtype=np.int64),
        rr_pre=rr_pre,
        rr_post=rr_post,
    )


def concat_segments(segments: list[BeatSegment]) -> BeatSegment:
    """合并多条记录的心搏片段（RR 前后间期在记录边界处置 NaN）。"""
    if not segments:
        raise ValueError("无可用心搏片段")
    return BeatSegment(
        beats=np.concatenate([s.beats for s in segments], axis=0),
        labels=np.concatenate([s.labels for s in segments], axis=0),
        raw_symbols=np.concatenate([s.raw_symbols for s in segments], axis=0),
        r_peaks=np.concatenate([s.r_peaks for s in segments], axis=0),
        record_ids=np.concatenate([s.record_ids for s in segments], axis=0),
        rr_pre=np.concatenate([s.rr_pre for s in segments], axis=0),
        rr_post=np.concatenate([s.rr_post for s in segments], axis=0),
    )
