#!/usr/bin/env python3
"""
读取大模型返回的 SPI 标注（JSONL / CSV），合并入主表，生成 master_with_spi.csv。
若 confidence < 0.8，将 qc_flag 置为 needs_review（不覆盖已有 drop）。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)

CONFIDENCE_THRESHOLD = 0.8

# Wikidata 实体 id：与 01_query_wikidata bindings_to_rows 对齐，避免 URL/空白导致 merge 失败
_QID_RE = re.compile(r"(Q\d+)", re.IGNORECASE)


def normalize_concept_id(raw: str | None) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    m = _QID_RE.search(s)
    if m:
        return m.group(1).upper()
    return s


def read_master(path: Path) -> list[dict[str, str]]:
    # utf-8-sig：兼容 Excel 另存为带 BOM 的 CSV
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def infer_lang_from_path(path: Path) -> str | None:
    """当结果 JSON 未含 language 时，从文件名推断 en/zh（如 *batch_001_en*.jsonl）。"""
    name = path.stem.lower()
    if name.endswith("_en") or "_en_" in name or name.endswith("en_results"):
        return "en"
    if name.endswith("_zh") or "_zh_" in name or name.endswith("zh_results"):
        return "zh"
    return None


def parse_spi_line_obj(
    obj: dict[str, Any],
    default_lang: str | None = None,
) -> tuple[str, str, str, float | None]:
    """
    返回 (concept_id, language, spi_str, confidence)。
    """
    cid = normalize_concept_id(str(obj.get("concept_id", "")))
    lang = str(obj.get("language", "")).strip().lower()
    if lang not in ("en", "zh") and default_lang in ("en", "zh"):
        lang = default_lang
    spi = obj.get("spi")
    # 注意：spi 可能为整数 0，不能用 `or ""` 误伤
    spi_str = "" if spi is None else str(spi).strip()
    conf_raw = obj.get("confidence", None)
    conf: float | None
    try:
        conf = float(conf_raw) if conf_raw is not None and str(conf_raw).strip() != "" else None
    except (TypeError, ValueError):
        conf = None
    return cid, lang, spi_str, conf


def load_spi_from_jsonl(
    path: Path,
    default_lang: str | None = None,
) -> list[tuple[str, str, str, float | None]]:
    rows: list[tuple[str, str, str, float | None]] = []
    file_lang = default_lang or infer_lang_from_path(path)
    try:
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    log.warning("%s:%s JSON 解析失败: %s", path.name, line_no, e)
                    continue
                if not isinstance(obj, dict):
                    continue
                rows.append(parse_spi_line_obj(obj, default_lang=file_lang))
    except OSError as e:
        log.error("无法读取 %s: %s", path, e)
    return rows


def load_spi_from_csv(path: Path) -> list[tuple[str, str, str, float | None]]:
    rows: list[tuple[str, str, str, float | None]] = []
    file_lang = infer_lang_from_path(path)
    try:
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for obj in reader:
                rows.append(parse_spi_line_obj(dict(obj), default_lang=file_lang))
    except OSError as e:
        log.error("无法读取 %s: %s", path, e)
    return rows


def aggregate_spi(
    result_files: list[Path],
) -> tuple[dict[str, dict[str, tuple[str, float | None]]], int, int, int]:
    """
    返回 (agg, 解析条数, 因 language 丢弃条数, 因空 concept_id 丢弃条数)
    """
    agg: dict[str, dict[str, tuple[str, float | None]]] = {}
    n = 0
    dropped_lang = 0
    dropped_cid = 0
    for p in result_files:
        if p.suffix.lower() == ".jsonl":
            items = load_spi_from_jsonl(p)
        elif p.suffix.lower() == ".csv":
            items = load_spi_from_csv(p)
        else:
            continue
        for cid, lang, spi, conf in items:
            n += 1
            if not cid:
                dropped_cid += 1
                continue
            if lang not in ("en", "zh"):
                dropped_lang += 1
                continue
            bucket = agg.setdefault(cid, {})
            prev = bucket.get(lang)
            if prev is None:
                bucket[lang] = (spi, conf)
            else:
                _, prev_conf = prev
                if conf is not None and (prev_conf is None or conf > prev_conf):
                    bucket[lang] = (spi, conf)
    return agg, n, dropped_lang, dropped_cid


def merge_qc(current: str, low_conf: bool) -> str:
    cur = (current or "ok").strip() or "ok"
    if cur == "drop":
        return "drop"
    if low_conf:
        return "needs_review"
    return cur


def write_output(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
        "spi_en",
        "spi_zh",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="合并 SPI 标注结果")
    p.add_argument("--input", type=Path, default=None, help="默认 data/interim/master_with_ccr.csv")
    p.add_argument("--output", type=Path, default=None, help="默认 data/interim/master_with_spi.csv")
    p.add_argument(
        "--results",
        type=Path,
        nargs="*",
        default=None,
        help="SPI 结果文件（JSONL/CSV）；可多个。若不指定则尝试读取 --results-dir",
    )
    p.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="目录下递归收集 *.jsonl 与 *.csv（默认 data/annotations/spi_results）",
    )
    p.add_argument(
        "--confidence-threshold",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help="低于该置信度则 qc_flag=needs_review",
    )
    p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="输出 DEBUG（逐文件路径等）",
    )
    return p.parse_args()


def collect_result_files(
    explicit: list[Path] | None,
    results_dir: Path | None,
) -> list[Path]:
    files: list[Path] = []
    if explicit:
        for p in explicit:
            if p.is_file():
                files.append(p)
            else:
                log.warning("结果文件不存在: %s", p)
    if results_dir and results_dir.is_dir():
        for pat in ("**/*.jsonl", "**/*.csv"):
            for p in sorted(results_dir.glob(pat)):
                if p.is_file():
                    files.append(p)
    # 去重
    uniq = sorted({f.resolve() for f in files})
    return uniq


def main() -> None:
    args = parse_args()
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    layout = DataLayout()
    layout.ensure_dirs()

    in_path = args.input or (layout.data_interim / "master_with_ccr.csv")
    out_path = args.output or (layout.data_interim / "master_with_spi.csv")
    results_dir = args.results_dir or (layout.data_annotations / "spi_results")

    if not in_path.is_file():
        log.error("输入不存在: %s", in_path)
        return

    master = read_master(in_path)
    result_files = collect_result_files(args.results, results_dir)
    log.info(
        "[spi_merge] 主表: %s 行 | 结果目录: %s | 收集到结果文件: %s 个",
        len(master),
        results_dir,
        len(result_files),
    )
    for i, fp in enumerate(result_files[:12]):
        log.debug("[spi_merge] 结果文件[%s]: %s", i + 1, fp.name)
    if len(result_files) > 12:
        log.debug("[spi_merge] ... 另有 %s 个文件未逐条列出", len(result_files) - 12)

    agg, n_lines, dropped_lang, dropped_cid = aggregate_spi(result_files)
    log.info(
        "[spi_merge] 解析 JSON/CSV 记录: %s 条 | 丢弃(无 concept_id): %s | 丢弃(language 非 en/zh): %s",
        n_lines,
        dropped_cid,
        dropped_lang,
    )
    log.info("[spi_merge] 聚合后唯一 concept_id: %s 个", len(agg))

    # 主表 concept_id 规范化后与 agg 对齐
    master_ids = {normalize_concept_id(r.get("concept_id")) for r in master}
    master_ids.discard("")
    agg_keys = set(agg.keys())
    in_master_not_in_agg = len(master_ids - agg_keys)
    in_agg_not_in_master = len(agg_keys - master_ids)
    log.info(
        "[spi_merge] 主表唯一 Q-id: %s | agg 中有而主表无: %s | 主表有而 agg 无: %s（若为 0 则 key 对齐）",
        len(master_ids),
        in_agg_not_in_master,
        in_master_not_in_agg,
    )
    if in_master_not_in_agg and result_files:
        sample = sorted(master_ids - agg_keys)[:8]
        log.warning("[spi_merge] 主表缺少 SPI 的 concept_id 样例（前 8 个）: %s", sample)

    out_rows: list[dict[str, str]] = []
    hit_en = hit_zh = 0
    nonempty_en = nonempty_zh = 0
    for r in master:
        cid = normalize_concept_id(r.get("concept_id"))
        spi_en, conf_en = "", None
        spi_zh, conf_zh = "", None
        if cid and cid in agg:
            if "en" in agg[cid]:
                spi_en, conf_en = agg[cid]["en"]
                hit_en += 1
            if "zh" in agg[cid]:
                spi_zh, conf_zh = agg[cid]["zh"]
                hit_zh += 1
        if (spi_en or "").strip() != "":
            nonempty_en += 1
        if (spi_zh or "").strip() != "":
            nonempty_zh += 1

        low_conf = False
        if conf_en is not None and conf_en < args.confidence_threshold:
            low_conf = True
        if conf_zh is not None and conf_zh < args.confidence_threshold:
            low_conf = True

        # 缺失标注：spi 为空字符串时视为缺失；spi 为 "0" 视为已标注
        missing_spi = (spi_en == "" or spi_en is None) or (spi_zh == "" or spi_zh is None)
        qc = merge_qc(r.get("qc_flag", "ok"), low_conf)
        if missing_spi and not result_files:
            qc = r.get("qc_flag", "ok")
        elif missing_spi and result_files:
            qc = merge_qc(qc, True)

        out_rows.append(
            {
                **r,
                "concept_id": cid or (r.get("concept_id") or ""),
                "spi_en": spi_en if spi_en is not None else "",
                "spi_zh": spi_zh if spi_zh is not None else "",
                "qc_flag": qc,
            }
        )

    log.info(
        "[spi_merge] 行级命中: en=%s zh=%s | 非空 spi_en=%s spi_zh=%s",
        hit_en,
        hit_zh,
        nonempty_en,
        nonempty_zh,
    )

    try:
        write_output(out_path, out_rows)
    except OSError as e:
        log.error("写入失败: %s", e)
        raise

    log.info("[spi_merge] 写入 %s 行 -> %s", len(out_rows), out_path)


if __name__ == "__main__":
    main()
