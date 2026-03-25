#!/usr/bin/env python3
"""
将 master_with_ccr.csv 切分为每批 50 条的 JSONL（及同名 CSV），分别供 EN / ZH 的 SPI 标注调用。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)

BATCH_SIZE = 50


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def chunk_list(items: list[dict[str, str]], size: int) -> list[list[dict[str, str]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def row_to_spi_record(
    r: dict[str, str],
    language: str,
    label_key: str,
    desc_key: str,
) -> dict[str, str]:
    return {
        "concept_id": (r.get("concept_id") or "").strip(),
        "language": language,
        "label": (r.get(label_key) or "").strip(),
        "desc": (r.get(desc_key) or "").strip(),
        "domain": (r.get("domain") or "").strip(),
        "subdomain": (r.get("subdomain") or "").strip(),
    }


def write_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_batch_csv(path: Path, records: list[dict[str, str]]) -> None:
    fieldnames = ["concept_id", "language", "label", "desc", "domain", "subdomain"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in records:
            w.writerow({k: rec.get(k, "") for k in fieldnames})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成 SPI 标注 batch 文件")
    p.add_argument("--input", type=Path, default=None, help="默认 data/interim/master_with_ccr.csv")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="默认 data/annotations/spi_batches",
    )
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="每批条数")
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="若目标 batch 文件已存在则跳过写入（便于断点续跑）",
    )
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    layout = DataLayout()
    layout.ensure_dirs()

    in_path = args.input or (layout.data_interim / "master_with_ccr.csv")
    out_dir = args.out_dir or layout.spi_batches

    if not in_path.is_file():
        log.error("输入不存在: %s", in_path)
        return

    rows = read_rows(in_path)
    batches = chunk_list(rows, max(1, args.batch_size))
    n_batches = len(batches)
    log.info("总记录 %s，batch_size=%s -> %s 批", len(rows), args.batch_size, n_batches)

    for idx, batch in enumerate(batches, start=1):
        stem = f"spi_batch_{idx:03d}"
        en_jsonl = out_dir / f"{stem}_en.jsonl"
        zh_jsonl = out_dir / f"{stem}_zh.jsonl"
        en_csv = out_dir / f"{stem}_en.csv"
        zh_csv = out_dir / f"{stem}_zh.csv"

        en_recs = [row_to_spi_record(r, "en", "en_label", "en_desc") for r in batch]
        zh_recs = [row_to_spi_record(r, "zh", "zh_label", "zh_desc") for r in batch]

        try:
            if not (args.skip_existing and en_jsonl.exists()):
                write_jsonl(en_jsonl, en_recs)
                write_batch_csv(en_csv, en_recs)
            else:
                log.info("跳过已存在: %s", en_jsonl.name)

            if not (args.skip_existing and zh_jsonl.exists()):
                write_jsonl(zh_jsonl, zh_recs)
                write_batch_csv(zh_csv, zh_recs)
            else:
                log.info("跳过已存在: %s", zh_jsonl.name)
        except OSError as e:
            log.error("写入 batch %s 失败: %s", idx, e)
            raise

    log.info("完成，输出目录: %s", out_dir)


if __name__ == "__main__":
    main()
