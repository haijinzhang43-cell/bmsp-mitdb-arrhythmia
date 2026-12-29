"""预处理：去基线漂移与肌电噪声的 0.5–40 Hz 零相位带通滤波。"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import config


def design_bandpass(
    fs: int = config.FS,
    low: float = config.BAND_LOW,
    high: float = config.BAND_HIGH,
    order: int = config.FILTER_ORDER,
) -> np.ndarray:
    """设计 Butterworth 带通滤波器（二阶节形式，数值稳定）。"""
    nyq = 0.5 * fs
    if not (0 < low < high < nyq):
        raise ValueError(f"非法截止频率：low={low}, high={high}, fs={fs}")
    return butter(order, [low, high], btype="bandpass", fs=fs, output="sos")


def bandpass_filter(
    sig: np.ndarray,
    fs: int = config.FS,
    low: float = config.BAND_LOW,
    high: float = config.BAND_HIGH,
    order: int = config.FILTER_ORDER,
    sos: np.ndarray | None = None,
) -> np.ndarray:
    """零相位带通滤波（sosfiltfilt），不引入 QRS 形态时序偏移。"""
    x = np.asarray(sig, dtype=np.float64)
    if x.ndim != 1 or x.size < 32:
        raise ValueError("输入信号需为长度 >= 32 的一维数组")
    sos = design_bandpass(fs, low, high, order) if sos is None else sos
    return sosfiltfilt(sos, x)


def filter_all(records, fs: int = config.FS):
    """批量滤波，复用同一组滤波器系数。"""
    sos = design_bandpass(fs)
    return [(rec, bandpass_filter(rec.signal, fs=fs, sos=sos)) for rec, _ in records]


def estimate_noise_level(sig: np.ndarray, fs: int = config.FS) -> float:
    """用中位绝对偏差估计信号噪声幅值（mV），用于质量描述。"""
    return float(1.4826 * np.median(np.abs(sig - np.median(sig))))
