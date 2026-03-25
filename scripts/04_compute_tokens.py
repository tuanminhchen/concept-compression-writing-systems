#!/usr/bin/env python3
"""
使用 tiktoken (cl100k_base) 统计英/中文标签 token 数，计算 CCR = en_tokens / zh_tokens。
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

import tiktoken

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)

ENCODING_NAME = "cl100k_base"


def get_encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def token_count(text: str | None, enc: tiktoken.Encoding) -> int:
    """对空值与异常文本返回 0，避免中断管线。"""
    if text is None:
        return 0
    s = str(text).strip()
    if not s:
        return 0
    try:
        return len(enc.encode(s))
    except Exception as e:
        log.warning("token 编码失败，按 0 计: %s | err=%s", s[:80], e)
        return 0


def compute_ccr(en_tokens: int, zh_tokens: int) -> tuple[float | None, bool]:
    """
    返回 (ccr 或 None, 是否需复核 zh_tokens==0)。
    """
    if zh_tokens == 0:
        return None, True
    return en_tokens / zh_tokens, False


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="计算 token 与 CCR")
    p.add_argument("--input", type=Path, default=None, help="默认 data/interim/master_sample.csv")
    p.add_argument("--output", type=Path, default=None, help="默认 data/interim/master_with_ccr.csv")
    p.add_argument(
        "--encoding",
        type=str,
        default=ENCODING_NAME,
        help="tiktoken 编码名（默认 cl100k_base）",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="若输出存在，跳过已计算行（concept_id 相同且 en_tokens 非空）",
    )
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    layout = DataLayout()
    layout.ensure_dirs()

    in_path = args.input or (layout.data_interim / "master_sample.csv")
    out_path = args.output or (layout.data_interim / "master_with_ccr.csv")

    if not in_path.is_file():
        log.error("输入不存在: %s", in_path)
        return

    try:
        enc = tiktoken.get_encoding(args.encoding)
    except Exception as e:
        log.error("无法加载编码 %s: %s", args.encoding, e)
        return

    rows = read_rows(in_path)
    done: dict[str, dict[str, str]] = {}
    if args.resume and out_path.is_file() and out_path.stat().st_size > 0:
        try:
            for r in read_rows(out_path):
                cid = (r.get("concept_id") or "").strip()
                if cid and (r.get("en_tokens") or "").strip():
                    done[cid] = r
            log.info("resume: 已缓存 %s 条已计算记录", len(done))
        except OSError as e:
            log.warning("无法读取已有输出，忽略 resume: %s", e)

    out_rows: list[dict[str, str]] = []
    for r in rows:
        cid = (r.get("concept_id") or "").strip()
        if cid and cid in done:
            out_rows.append(done[cid])
            continue

        en_t = token_count(r.get("en_label"), enc)
        zh_t = token_count(r.get("zh_label"), enc)
        ccr_val, bad_zh = compute_ccr(en_t, zh_t)

        qc = (r.get("qc_flag") or "ok").strip() or "ok"
        if bad_zh:
            qc = "needs_review"

        new_r = {
            **r,
            "en_tokens": str(en_t),
            "zh_tokens": str(zh_t),
            "ccr": "" if ccr_val is None else f"{ccr_val:.6f}",
            "qc_flag": qc,
        }
        out_rows.append(new_r)

    fieldnames = [
        "id",
        "concept_id",
        "domain",
        "subdomain",
        "en_label",
        "zh_label",
        "en_desc",
        "zh_desc",
        "qc_flag",
        "en_tokens",
        "zh_tokens",
        "ccr",
    ]

    try:
        write_rows(out_path, out_rows, fieldnames)
    except OSError as e:
        log.error("写入失败: %s", e)
        raise

    log.info("写入 %s 行 -> %s", len(out_rows), out_path)


if __name__ == "__main__":
    main()
