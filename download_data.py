"""从 PhysioNet 下载 MIT-BIH Arrhythmia Database 1.0.0（48 条记录）。

用法：python download_data.py [--data-dir data/mitdb]
仅下载缺失文件，支持断点续跑；不依赖 wfdb 的 cloud 可选组件。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import urllib.request
from pathlib import Path

from src import config

BASE_URL = "https://physionet.org/files/mitdb/1.0.0/"


def fetch_bytes(url: str, retries: int = 3) -> bytes:
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MITBIH-ECG-Lab/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"下载失败 {url}: {last}")


def download_record(record_id: int, data_dir: Path) -> tuple[int, int]:
    downloaded = 0
    for ext in (".hea", ".dat", ".atr"):
        name = f"{record_id}{ext}"
        dst = data_dir / name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        data = fetch_bytes(BASE_URL + name)
        dst.write_bytes(data)
        downloaded += 1
    return record_id, downloaded


def download_all(data_dir: Path | None = None, workers: int = 8) -> list[int]:
    data_dir = Path(data_dir or config.DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    records_txt = fetch_bytes(BASE_URL + "RECORDS").decode("ascii")
    records = [int(x) for x in records_txt.split() if x.strip().isdigit()]
    print(f"PhysioNet 记录清单：{len(records)} 条")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download_record, rid, data_dir) for rid in records]
        done = 0
        total_files = 0
        for f in concurrent.futures.as_completed(futures):
            _, n = f.result()
            done += 1
            total_files += n
            if done % 10 == 0 or done == len(records):
                print(f"  进度 {done}/{len(records)}（新增 {total_files} 个文件）", flush=True)
    print(f"下载完成：{data_dir}")
    return records


def main():
    parser = argparse.ArgumentParser(description="下载 MIT-BIH 数据库")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    download_all(args.data_dir, args.workers)


if __name__ == "__main__":
    main()
