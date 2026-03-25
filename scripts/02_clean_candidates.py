#!/usr/bin/env python3
"""
合并 data/raw 下 Wikidata 原始 CSV，去重并应用清洗规则，输出 data/interim/candidates_clean.csv。
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import unicodedata
from pathlib import Path
from typing import Callable

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)

RAW_GLOB = "wikidata_*.csv"

# 可扩展：明显非「概念词」的英文片段（机构/商业/头衔）
EN_BLACKLIST_SUBSTRINGS = (
    " Inc.",
    " Inc",
    " LLC",
    " Ltd",
    " Limited",
    " Corp.",
    " Corp",
    " Co.,",
    " Co.",
    " PLC",
    "®",
    "™",
)

# 常见纯缩写（可继续扩充）
ACRONYM_RE = re.compile(r"^[A-Z]{2,6}$")

# 疑似西方人名「名 姓」或「姓, 名」
PERSON_NAME_RE = re.compile(
    r"^[A-Z][a-z]+ [A-Z][a-z]+$|^[A-Z][a-z]+, [A-Z][a-z]+$",
)

# 中文地名常见后缀（启发式，可误杀，标记 needs_review 而非一律删除）
ZH_PLACE_SUFFIXES = (
    "省",
    "市",
    "县",
    "区",
    "镇",
    "乡",
    "村",
    "自治区",
    "特别行政区",
    "路",
    "街",
    "大道",
)


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    return s.strip()


def row_missing_labels(row: dict[str, str]) -> bool:
    en = normalize_text(row.get("en_label", ""))
    zh = normalize_text(row.get("zh_label", ""))
    return not en or not zh


def row_blacklist_org_brand(row: dict[str, str]) -> bool:
    en = normalize_text(row.get("en_label", ""))
    return any(x in en for x in EN_BLACKLIST_SUBSTRINGS)


def row_pure_acronym(row: dict[str, str]) -> bool:
    en = normalize_text(row.get("en_label", ""))
    zh = normalize_text(row.get("zh_label", ""))
    if ACRONYM_RE.match(en) and len(zh) <= 4:
        return True
    if ACRONYM_RE.match(en) and ACRONYM_RE.match(zh.replace(" ", "")):
        return True
    return False


def row_suspected_person_name(row: dict[str, str]) -> bool:
    en = normalize_text(row.get("en_label", ""))
    return bool(PERSON_NAME_RE.match(en))


def row_suspected_place(row: dict[str, str]) -> bool:
    zh = normalize_text(row.get("zh_label", ""))
    return any(zh.endswith(suf) for suf in ZH_PLACE_SUFFIXES)


def labels_trivial_mismatch(row: dict[str, str]) -> bool:
    """
    中英完全无关的强启发式：一方极短且另一方很长，或一方仅为数字/符号。
    保守策略：仅标记 needs_review，不直接删除（可在后续人工规则加强）。
    """
    en = normalize_text(row.get("en_label", ""))
    zh = normalize_text(row.get("zh_label", ""))
    if re.fullmatch(r"[\d\W_]+", en) or re.fullmatch(r"[\d\W_]+", zh):
        return True
    if len(en) <= 2 and len(zh) >= 8:
        return True
    if len(zh) <= 1 and len(en) >= 10:
        return True
    return False


def labels_identical_cross_script(row: dict[str, str]) -> bool:
    """中英标签完全相同（常为未翻译或错误对齐）。"""
    en = normalize_text(row.get("en_label", ""))
    zh = normalize_text(row.get("zh_label", ""))
    if not en or not zh:
        return False
    return en.casefold() == zh.casefold()


Rule = tuple[str, Callable[[dict[str, str]], bool]]


def apply_cleaning_pipeline(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, int]]:
    """
    返回 (清洗后行, 统计)。
    硬删除规则与软标记规则分开计数。
    """
    stats: dict[str, int] = {
        "input": len(rows),
        "drop_missing_labels": 0,
        "drop_blacklist_org_brand": 0,
        "drop_pure_acronym": 0,
        "drop_person_heuristic": 0,
        "drop_place_heuristic": 0,
        "drop_identical_labels": 0,
        "flag_trivial_mismatch": 0,
        "output": 0,
    }

    hard_rules: list[tuple[str, Callable[[dict[str, str]], bool], str]] = [
        ("drop_missing_labels", row_missing_labels, "needs_review"),
        ("drop_blacklist_org_brand", row_blacklist_org_brand, "needs_review"),
        ("drop_pure_acronym", row_pure_acronym, "needs_review"),
        ("drop_person_heuristic", row_suspected_person_name, "needs_review"),
        ("drop_place_heuristic", row_suspected_place, "needs_review"),
        ("drop_identical_labels", labels_identical_cross_script, "needs_review"),
    ]

    out: list[dict[str, str]] = []
    for row in rows:
        qc = "ok"
        drop = False
        for stat_key, pred, _ in hard_rules:
            if pred(row):
                stats[stat_key] += 1
                drop = True
                break
        if drop:
            continue

        if labels_trivial_mismatch(row):
            stats["flag_trivial_mismatch"] += 1
            qc = "needs_review"

        r = {**row, "qc_flag": qc}
        out.append(r)

    stats["output"] = len(out)
    return out, stats


def dedupe_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    """按 concept_id 去重，保留信息更完整的一条。"""
    best: dict[str, dict[str, str]] = {}

    def score(r: dict[str, str]) -> tuple[int, int]:
        dlen = len((r.get("en_desc") or "") + (r.get("zh_desc") or ""))
        llen = len((r.get("en_label") or "") + (r.get("zh_label") or ""))
        return (dlen, llen)

    for r in rows:
        cid = normalize_text(r.get("concept_id", ""))
        if not cid:
            continue
        if cid not in best or score(r) > score(best[cid]):
            best[cid] = r
    merged = list(best.values())
    removed = len(rows) - len(merged)
    return merged, removed


def read_all_raw(raw_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    paths = sorted(raw_dir.glob(RAW_GLOB))
    if not paths:
        log.warning("未找到原始文件: %s / %s", raw_dir, RAW_GLOB)
    for p in paths:
        try:
            with p.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                batch = [dict(row) for row in reader]
            rows.extend(batch)
            log.info("读取 %s 行 <- %s", len(batch), p.name)
        except OSError as e:
            log.error("无法读取 %s: %s", p, e)
    return rows


def write_candidates(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "concept_id",
        "domain",
        "subdomain",
        "en_label",
        "zh_label",
        "en_desc",
        "zh_desc",
        "qc_flag",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="合并并清洗 Wikidata 候选")
    p.add_argument("--raw-dir", type=Path, default=None, help="原始 CSV 目录（默认 data/raw）")
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出路径（默认 data/interim/candidates_clean.csv）",
    )
    p.add_argument("--force", action="store_true", help="覆盖已存在输出")
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    layout = DataLayout()
    layout.ensure_dirs()
    raw_dir = args.raw_dir or layout.data_raw
    out_path = args.output or (layout.data_interim / "candidates_clean.csv")

    if out_path.exists() and out_path.stat().st_size > 0 and not args.force:
        log.info("输出已存在，跳过: %s（使用 --force 覆盖）", out_path)
        return

    rows = read_all_raw(raw_dir)
    merged, n_dup = dedupe_rows(rows)
    log.info("去重: 删除近似 %s 条重复（按 concept_id）", n_dup)

    cleaned, stats = apply_cleaning_pipeline(merged)
    for k, v in stats.items():
        log.info("统计 %s = %s", k, v)

    try:
        write_candidates(out_path, cleaned)
    except OSError as e:
        log.error("写入失败 %s: %s", out_path, e)
        raise

    log.info("已写入 %s", out_path)


if __name__ == "__main__":
    main()
