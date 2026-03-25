#!/usr/bin/env python3
"""
汇总 CCR、SPI、LAT 等字段，生成论文用最终表 data/processed/final_dataset.csv。
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)

FINAL_FIELDS = [
    "id",
    "domain",
    "subdomain",
    "concept_id",
    "en_label",
    "zh_label",
    "en_desc",
    "zh_desc",
    "en_tokens",
    "zh_tokens",
    "ccr",
    "spi_en",
    "spi_zh",
    "lat_en",
    "lat_zh",
    "qc_flag",
    "notes",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_final(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FINAL_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {k: str(r.get(k, "") or "").strip() for k in FINAL_FIELDS}
            if not out.get("notes"):
                out["notes"] = ""
            w.writerow(out)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成最终分析表 final_dataset.csv")
    p.add_argument("--input", type=Path, default=None, help="默认 data/interim/master_with_lat.csv")
    p.add_argument("--output", type=Path, default=None, help="默认 data/processed/final_dataset.csv")
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    layout = DataLayout()
    layout.ensure_dirs()

    in_path = args.input or (layout.data_interim / "master_with_lat.csv")
    out_path = args.output or (layout.data_processed / "final_dataset.csv")

    if not in_path.is_file():
        log.error("输入不存在: %s", in_path)
        return

    try:
        rows = read_rows(in_path)
    except OSError as e:
        log.error("读取失败: %s", e)
        return

    def _nn(key: str) -> int:
        return sum(1 for r in rows if (str(r.get(key) or "").strip() != ""))

    log.info(
        "[final_table] 输入 %s 行 | 非空 spi_en=%s | 非空 spi_zh=%s | 非空 lat_en=%s | 非空 lat_zh=%s",
        len(rows),
        _nn("spi_en"),
        _nn("spi_zh"),
        _nn("lat_en"),
        _nn("lat_zh"),
    )

    # 补齐可能缺失列（例如跳过 06 时尚无 spi_*）
    for r in rows:
        for k in FINAL_FIELDS:
            if k not in r:
                r[k] = ""
        if not (r.get("notes") or "").strip():
            r["notes"] = ""

    try:
        write_final(out_path, rows)
    except OSError as e:
        log.error("写入失败: %s", e)
        raise

    log.info("写入 %s 行 -> %s", len(rows), out_path)


if __name__ == "__main__":
    main()
