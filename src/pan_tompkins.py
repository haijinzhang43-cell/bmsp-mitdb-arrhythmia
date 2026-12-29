"""从零实现的 Pan-Tompkins QRS / R 峰检测算法。

流程：带通滤波 → 5 点微分 → 平方 → 150 ms 移动积分 → 自适应双阈值 + 不应期 + 回溯搜峰。
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import find_peaks

from . import config


@dataclass
class DetectionResult:
    r_peaks: np.ndarray          # 检测到的 R 峰样本位置（已对齐到 filtered 信号极大值）
    derivative: np.ndarray       # 5 点微分
    squared: np.ndarray          # 微分平方
    mwi: np.ndarray              # 移动窗积分
    candidate_peaks: np.ndarray  # 候选峰位置（与 thresholds 一一对应）
    thresholds: np.ndarray       # 每个候选峰处的自适应高阈值（用于绘图分析）


def five_point_derivative(x: np.ndarray) -> np.ndarray:
    """5 点最小二乘微分器：y[n] = (2x[n]+x[n-1]-x[n-3]-2x[n-4])/8。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(x)
    if x.size >= 5:
        y[4:] = (2 * x[4:] + x[3:-1] - x[1:-3] - 2 * x[:-4]) / 8.0
    return y


def moving_window_integrate(x: np.ndarray, win: int) -> np.ndarray:
    """移动窗积分（矩形窗均值），win 必须为奇数或任意正整数。"""
    win = max(1, int(win))
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(x, kernel, mode="same")


def pan_tompkins(
    filtered: np.ndarray,
    fs: int = config.FS,
    mwi_window_s: float = config.MWI_WINDOW_S,
    refractory_s: float = config.REFRACTORY_S,
    search_back_s: float = config.SEARCH_BACK_S,
) -> DetectionResult:
    """在已带通滤波的心电上执行 Pan-Tompkins 检测。

    Parameters
    ----------
    filtered : 0.5–40 Hz 带通滤波后的单导联心电（mV）
    fs : 采样率（Hz）
    """
    x = np.asarray(filtered, dtype=np.float64)
    n = x.size
    if n < fs:
        raise ValueError("信号长度不足 1 秒")

    deriv = five_point_derivative(x)
    squared = deriv ** 2
    win = max(3, int(round(mwi_window_s * fs)))
    mwi = moving_window_integrate(squared, win)
    refractory = int(round(refractory_s * fs))
    t_window = int(round(search_back_s * fs))

    # 用前 2 秒初始化信号/噪声峰值估计
    init = mwi[: min(2 * fs, n)]
    init = init[init > 0]
    if init.size < 10:
        return DetectionResult(np.array([], dtype=np.int64), deriv, squared, mwi,
                               np.array([], dtype=np.int64), np.zeros(1))
    spki = float(np.percentile(init, 98))
    npki = float(np.percentile(init, 60))
    if spki <= 1e-12:
        return DetectionResult(np.array([], dtype=np.int64), deriv, squared, mwi,
                               np.array([], dtype=np.int64), np.zeros(1))
    npki = min(npki, 0.4 * spki)
    th1 = npki + 0.25 * (spki - npki)
    th2 = 0.5 * th1

    cand, _ = find_peaks(mwi, distance=max(1, int(round(0.10 * fs))))
    accepted: list[int] = []
    th_trace = np.full(cand.size, np.nan)
    rr_hist: list[int] = []
    last_qrs = -10 ** 9
    prev_was_qrs = False

    def expected_rr() -> float | None:
        """近期 RR 中位数；用于识别漏检导致的心搏间期异常延长。"""
        return float(np.median(rr_hist[-4:])) if rr_hist else None

    def align_r(p: int) -> int:
        """在积分峰附近回到滤波波形，定位 R 峰极大值。"""
        lo = max(0, p - int(round(0.10 * fs)))
        hi = min(n, p + int(round(0.06 * fs)) + 1)
        return lo + int(np.argmax(np.abs(x[lo:hi])))

    for idx, p in enumerate(cand):
        h = float(mwi[p])
        th_trace[idx] = th1

        # 不应期内不检测，但可用于噪声水平估计
        if p - last_qrs < refractory:
            prev_was_qrs = False
            continue

        # 回溯搜峰：距上一心搏明显超过近期 RR 时，回查低幅漏检 QRS
        rr_exp = expected_rr()
        if rr_exp and (p - last_qrs) > 1.45 * rr_exp:
            sb_lo = max(last_qrs + refractory, p - t_window)
            sb_cand = cand[(cand >= sb_lo) & (cand < p)]
            if sb_cand.size:
                best = int(sb_cand[np.argmax(mwi[sb_cand])])
                if float(mwi[best]) > th2:
                    r_best = align_r(best)
                    if not accepted or r_best - accepted[-1] >= refractory:
                        accepted.append(r_best)
                        if len(accepted) > 1:
                            rr_hist.append(accepted[-1] - accepted[-2])
                            if len(rr_hist) > 8:
                                rr_hist.pop(0)
                        spki = 0.125 * float(mwi[best]) + 0.875 * spki
                        last_qrs = best
                        prev_was_qrs = True
                        continue

        if h >= th1:
            r = align_r(int(p))
            accepted.append(r)
            if len(accepted) > 1:
                rr_hist.append(accepted[-1] - accepted[-2])
                if len(rr_hist) > 8:
                    rr_hist.pop(0)
            spki = 0.125 * h + 0.875 * spki
            last_qrs = int(p)
            prev_was_qrs = True
        else:
            # T 波判别：QRS 后 280 ms 内、介于高低阈值之间的峰视为 T 波
            if prev_was_qrs and (p - last_qrs) < int(round(0.28 * fs)) and h >= th2:
                npki = 0.125 * h + 0.875 * npki
            elif (rr_exp and (p - last_qrs) > 1.25 * rr_exp and h >= th2):
                # 低幅异位心搏（如低电压室性早搏）：高于低阈值且 RR 明显偏长
                r = align_r(int(p))
                accepted.append(r)
                rr_hist.append(r - accepted[-2] if len(accepted) > 1 else int(rr_exp))
                if len(rr_hist) > 8:
                    rr_hist.pop(0)
                spki = 0.125 * h + 0.875 * spki
                last_qrs = int(p)
                prev_was_qrs = True
            elif h > 0.02 * spki:
                npki = 0.125 * h + 0.875 * npki
                prev_was_qrs = False
            else:
                prev_was_qrs = False

        th1 = npki + 0.25 * (spki - npki)
        th1 = float(np.clip(th1, 0.06 * spki, 0.85 * spki))
        th2 = 0.45 * th1

    return DetectionResult(
        r_peaks=np.asarray(accepted, dtype=np.int64),
        derivative=deriv,
        squared=squared,
        mwi=mwi,
        candidate_peaks=cand,
        thresholds=th_trace,
    )


def evaluate_detection(
    detected: np.ndarray,
    reference: np.ndarray,
    fs: int = config.FS,
    tolerance_s: float = config.DETECTION_TOLERANCE_S,
) -> dict:
    """按 AAMI ±150 ms 容差进行一对一匹配，计算 SE / PP / F1。"""
    det = np.sort(np.asarray(detected, dtype=np.int64))
    ref = np.sort(np.asarray(reference, dtype=np.int64))
    tol = int(round(tolerance_s * fs))

    used = np.zeros(det.size, dtype=bool)
    matched_ref = 0
    j = 0
    for r in ref:
        while j < det.size and det[j] < r - tol:
            j += 1
        k = j
        best_dist = tol + 1
        best_idx = -1
        while k < det.size and det[k] <= r + tol:
            if not used[k] and abs(int(det[k]) - int(r)) < best_dist:
                best_dist = abs(int(det[k]) - int(r))
                best_idx = k
            k += 1
        if best_idx >= 0:
            used[best_idx] = True
            matched_ref += 1

    tp = matched_ref
    fn = ref.size - tp
    fp = det.size - tp
    se = tp / (tp + fn) if (tp + fn) else 0.0
    pp = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * se * pp / (se + pp) if (se + pp) else 0.0
    return {
        "reference_beats": int(ref.size),
        "detected_beats": int(det.size),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "sensitivity": se,
        "positive_predictivity": pp,
        "f1": f1,
    }
