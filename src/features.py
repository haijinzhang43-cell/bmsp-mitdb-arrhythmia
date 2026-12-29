"""心搏特征提取：形态学 + RR/HRV + 频域功率谱 + Haar 小波能量。

所有特征均可在嵌入式/硬件前端以低复杂度实现（乘加、加减、FFT/Haar 滤波组）。
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

from . import config
from .segmentation import BeatSegment

EPS = 1e-12


def _rr_context(
    r_peaks: np.ndarray,
    record_ids: np.ndarray,
    fs: int = config.FS,
) -> dict[str, np.ndarray]:
    """计算 RR 间期与局部 HRV 上下文（严格不跨记录边界）。"""
    n = r_peaks.size
    rr_pre = np.full(n, np.nan)
    rr_post = np.full(n, np.nan)
    rr_mean = np.full(n, np.nan)
    rr_std = np.full(n, np.nan)
    rr_ratio_pre = np.full(n, np.nan)
    rr_ratio_post = np.full(n, np.nan)
    rr_abs_diff = np.full(n, np.nan)
    rr_pre_to_prev = np.full(n, np.nan)
    rr_post_to_pre = np.full(n, np.nan)
    rr_prev_change = np.full(n, np.nan)
    hr_inst = np.full(n, np.nan)
    rmssd5 = np.full(n, np.nan)

    boundaries = [0] + list(np.flatnonzero(np.diff(record_ids) != 0) + 1) + [n]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        rr = np.diff(r_peaks[start:end]) * 1000.0 / fs  # ms
        if rr.size == 0:
            continue
        # 每个心搏对应的前/后 RR（心搏 i 与 i+1 之间为 rr[i]）
        pre = np.concatenate(([np.nan], rr))
        post = np.concatenate((rr, [np.nan]))
        prev = np.concatenate(([np.nan], pre[:-1]))
        rr_pre[start:end] = pre
        rr_post[start:end] = post
        rr_pre_to_prev[start:end] = pre / (prev + EPS)
        rr_post_to_pre[start:end] = post / (pre + EPS)
        rr_prev_change[start:end] = np.abs(pre - prev) / (prev + EPS)
        hr_inst[start:end] = 60000.0 / np.where(pre > 0, pre, np.nan)

        for k in range(end - start):
            g = start + k
            lo = max(0, k - 5)
            hi = min(rr.size, k + 6)
            window = rr[lo:hi]
            if window.size == 0:
                continue
            mu = float(np.mean(window))
            sd = float(np.std(window))
            rr_mean[g] = mu
            rr_std[g] = sd
            if np.isfinite(pre[k]):
                rr_ratio_pre[g] = pre[k] / (mu + EPS)
            if np.isfinite(post[k]):
                rr_ratio_post[g] = post[k] / (mu + EPS)
            if np.isfinite(pre[k]) and np.isfinite(post[k]):
                rr_abs_diff[g] = abs(post[k] - pre[k])
            prev5 = rr[max(0, k - 5) : k]
            if prev5.size >= 2:
                rmssd5[g] = float(np.sqrt(np.mean(np.diff(prev5) ** 2)))

    return {
        "rr_pre_ms": rr_pre,
        "rr_post_ms": rr_post,
        "rr_local_mean_ms": rr_mean,
        "rr_local_std_ms": rr_std,
        "rr_ratio_pre": rr_ratio_pre,
        "rr_ratio_post": rr_ratio_post,
        "rr_abs_diff_ms": rr_abs_diff,
        "rr_pre_to_prev": rr_pre_to_prev,
        "rr_post_to_pre": rr_post_to_pre,
        "rr_prev_change": rr_prev_change,
        "hr_bpm": hr_inst,
        "rmssd5_ms": rmssd5,
    }


def _haar_energy(beats: np.ndarray, levels: int = config.HAAR_LEVELS):
    """正交 Haar 小波多尺度能量占比（仅需加减与 1/sqrt(2) 缩放）。"""
    n = beats.shape[1]
    size = 1 << (n - 1).bit_length()
    if size > n:
        pad = np.zeros((beats.shape[0], size - n), dtype=np.float64)
        x = np.concatenate([beats, pad], axis=1)
    else:
        x = beats.copy()
    inv = 1.0 / np.sqrt(2.0)
    details = []
    for _ in range(levels):
        even = x[:, 0::2]
        odd = x[:, 1::2]
        x = (even + odd) * inv
        details.append((even - odd) * inv)
    approx = x
    feats = {}
    for i, d in enumerate(details, 1):
        feats[f"haar_d{i}_energy_ratio"] = np.sum(d ** 2, axis=1) / (
            np.sum(beats ** 2, axis=1) + EPS
        )
    feats["haar_a3_energy_ratio"] = np.sum(approx ** 2, axis=1) / (
        np.sum(beats ** 2, axis=1) + EPS
    )
    return feats


def extract_features(
    segment: BeatSegment,
    fs: int = config.FS,
) -> tuple[np.ndarray, list[str]]:
    """从心搏片段矩阵提取特征矩阵 X (n_beats, n_features) 与特征名。"""
    b = np.asarray(segment.beats, dtype=np.float64)
    n, length = b.shape
    pre = config.BEAT_PRE
    if pre < 40 or length != config.BEAT_LEN:
        raise ValueError(f"心搏窗口尺寸异常：{b.shape}")

    feats: dict[str, np.ndarray] = {}
    r_amp = b[:, pre]
    max_amp = b.max(axis=1)
    min_amp = b.min(axis=1)
    p2p = max_amp - min_amp
    total_energy = np.sum(b ** 2, axis=1) + EPS
    qrs = b[:, pre - 18 : pre + 19]
    qrs_energy = np.sum(qrs ** 2, axis=1)

    # ---- 形态学特征 ----
    feats["r_amplitude"] = r_amp
    feats["max_amplitude"] = max_amp
    feats["min_amplitude"] = min_amp
    feats["peak_to_peak"] = p2p
    feats["mean_amplitude"] = b.mean(axis=1)
    feats["std_amplitude"] = b.std(axis=1)
    feats["qrs_energy"] = qrs_energy
    feats["qrs_energy_ratio"] = qrs_energy / total_energy
    feats["total_energy"] = total_energy
    feats["abs_area"] = np.abs(b).sum(axis=1)
    pre_area = np.abs(b[:, :pre]).sum(axis=1)
    post_area = np.abs(b[:, pre:]).sum(axis=1)
    feats["pre_r_area"] = pre_area
    feats["post_r_area"] = post_area
    feats["area_ratio"] = pre_area / (post_area + EPS)
    d1 = np.diff(b, axis=1)
    feats["max_slope"] = np.abs(d1).max(axis=1)
    feats["cum_abs_slope"] = np.abs(d1).sum(axis=1)
    feats["zero_crossings"] = ((b[:, :-1] * b[:, 1:]) < 0).sum(axis=1)

    centered = b - feats["mean_amplitude"][:, None]
    m2 = np.mean(centered ** 2, axis=1) + EPS
    m3 = np.mean(centered ** 3, axis=1)
    m4 = np.mean(centered ** 4, axis=1)
    feats["skewness"] = m3 / (m2 ** 1.5)
    feats["kurtosis"] = m4 / (m2 ** 2) - 3.0

    feats["q_amplitude"] = b[:, pre - 36 : pre].min(axis=1)
    feats["s_amplitude"] = b[:, pre : pre + 36].min(axis=1)
    feats["t_amplitude"] = b[:, pre + 36 : pre + 126].max(axis=1)
    feats["p_amplitude"] = b[:, : pre - 36].max(axis=1)
    feats["r_to_p2p_ratio"] = r_amp / (p2p + EPS)
    feats["r_to_t_ratio"] = r_amp / (feats["t_amplitude"] + EPS)
    feats["asymmetry"] = b[:, :pre].mean(axis=1) - b[:, pre:].mean(axis=1)
    qrs_win = b[:, pre - 45 : pre + 45]
    thresh = 0.25 * p2p[:, None]
    feats["qrs_width_ms"] = (np.abs(qrs_win) > thresh).sum(axis=1) * 1000.0 / fs

    # ---- RR / HRV 特征 ----
    feats.update(_rr_context(segment.r_peaks, segment.record_ids, fs))

    # ---- 频域特征（Welch PSD）----
    f, psd = welch(b, fs=fs, window="hann", nperseg=config.WELCH_NPERSEG,
                   axis=1, detrend="constant")
    band_vlf = (f >= 0.5) & (f < 5.0)
    band_lf = (f >= 5.0) & (f < 15.0)
    band_hf = (f >= 15.0) & (f <= 40.0)
    valid = f >= 0.5
    p_vlf = psd[:, band_vlf].sum(axis=1)
    p_lf = psd[:, band_lf].sum(axis=1)
    p_hf = psd[:, band_hf].sum(axis=1)
    p_all = psd[:, valid].sum(axis=1) + EPS
    feats["psd_vlf_power"] = p_vlf
    feats["psd_lf_power"] = p_lf
    feats["psd_hf_power"] = p_hf
    feats["psd_total_power"] = p_all
    feats["psd_lf_ratio"] = p_lf / p_all
    feats["psd_hf_ratio"] = p_hf / p_all
    feats["psd_hf_lf_ratio"] = p_hf / (p_lf + EPS)
    f_valid = f[valid]
    psd_valid = psd[:, valid]
    feats["psd_centroid_hz"] = (psd_valid * f_valid).sum(axis=1) / p_all
    pk = np.argmax(psd_valid, axis=1)
    feats["psd_dominant_hz"] = f_valid[pk]
    prob = psd_valid / p_all[:, None]
    feats["psd_entropy"] = -(prob * np.log(prob + EPS)).sum(axis=1) / np.log(prob.shape[1])

    # ---- Haar 小波能量特征（硬件友好）----
    feats.update(_haar_energy(b))

    names = list(feats.keys())
    X = np.column_stack([feats[k] for k in names])
    X[~np.isfinite(X)] = np.nan  # 交由 SimpleImputer 用训练集统计量填补
    return X, names
