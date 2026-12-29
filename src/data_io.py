"""MIT-BIH 数据读取、导联选择与 AAMI 标注映射。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from . import config

try:
    import wfdb
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "缺少 wfdb，请执行 pip install -r requirements.txt"
    ) from exc

# 优先选择主节律导联（MLII 为大多数记录的主导联）
LEAD_PRIORITY = ("MLII", "V5", "V2", "V1", "I", "II")


@dataclass
class ECGRecord:
    record_id: int
    signal: np.ndarray          # 单位 mV，1D
    fs: int
    lead_name: str
    ann_samples: np.ndarray     # 专家标注 R 峰位置（样本点）
    ann_symbols: np.ndarray     # 原始标注符号
    n_sig: int
    sig_len: int
    comments: list[str]


def list_records(data_dir: Path | None = None) -> list[int]:
    """列出 data/mitdb 中可用的记录编号。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    records = sorted(
        int(p.stem)
        for p in data_dir.glob("*.dat")
        if p.stem.isdigit()
    )
    return records


def download_mitdb(data_dir: Path | None = None) -> None:
    """从 PhysioNet 下载 MIT-BIH Arrhythmia Database 1.0.0。"""
    from download_data import download_all

    download_all(Path(data_dir or config.DATA_DIR))


def select_lead(sig_names: list[str]) -> tuple[int, str]:
    """按优先级选择主节律导联，返回 (通道索引, 导联名)。"""
    upper = [s.upper() for s in sig_names]
    for preferred in LEAD_PRIORITY:
        if preferred in upper:
            return upper.index(preferred), sig_names[upper.index(preferred)]
    return 0, sig_names[0]


def load_record(record_id: int, data_dir: Path | None = None) -> ECGRecord:
    """读取单条记录的指定导联与心搏标注。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    base = str(data_dir / str(record_id))
    rec = wfdb.rdrecord(base, physical=True)
    ch, lead = select_lead(list(rec.sig_name))
    sig = np.asarray(rec.p_signal[:, ch], dtype=np.float64)

    ann = wfdb.rdann(base, "atr")
    symbols = np.asarray(ann.symbol)
    samples = np.asarray(ann.sample, dtype=np.int64)

    # 仅保留心搏标注（剔除节律与信号质量标记）
    beat_mask = np.array(
        [s in config.AAMI_MAP for s in symbols], dtype=bool
    )
    return ECGRecord(
        record_id=record_id,
        signal=sig,
        fs=int(rec.fs),
        lead_name=lead,
        ann_samples=samples[beat_mask],
        ann_symbols=symbols[beat_mask],
        n_sig=int(rec.n_sig),
        sig_len=int(rec.sig_len),
        comments=list(rec.comments or []),
    )


def to_aami(symbol: str) -> str:
    """将 MIT-BIH 原始心搏符号映射为 AAMI EC57 五类之一。"""
    return config.AAMI_MAP.get(symbol, "Q")


def load_all_records(
    data_dir: Path | None = None,
    exclude_paced: bool = True,
) -> list[ECGRecord]:
    """加载全部可用记录（默认剔除 AAMI 建议排除的起搏记录）。"""
    records = []
    for rid in list_records(data_dir):
        if exclude_paced and rid in config.EXCLUDED_RECORDS:
            continue
        try:
            records.append(load_record(rid, data_dir))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 读取记录 {rid} 失败：{exc}")
    if not records:
        raise RuntimeError(f"未在 {data_dir} 找到 MIT-BIH 记录，请先运行 download_data.py")
    return records
