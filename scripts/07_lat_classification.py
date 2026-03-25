#!/usr/bin/env python3
"""
LAT（Lexical Absorption Type）规则基线分类 + AI 批量分类占位接口。

S = semantic recombination（语义重组/意译）
B = borrowing / transliteration（音译或外来书写形式）
H = hybrid（形义混合：汉字语义成分 + 外来字母/借形等）

说明：自动规则无法覆盖所有语言学事实，结果应视为 baseline；后续可接入 AIClassifier。
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from abc import ABC, abstractmethod
from pathlib import Path
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)

LAT_LABELS = frozenset({"S", "B", "H"})


class LatClassifier(ABC):
    """可插拔分类器接口。实现 predict_lat_zh / predict_lat_en 或统一 predict。"""

    @abstractmethod
    def predict_lat_zh(self, row: dict[str, str]) -> str:
        raise NotImplementedError

    @abstractmethod
    def predict_lat_en(self, row: dict[str, str]) -> str:
        raise NotImplementedError


class RuleBasedLatClassifier(LatClassifier):
    """
    启发式规则（可迭代）：
    - 中文标签含显著拉丁片段且同时含 CJK：倾向 H
    - 中文标签主要为拉丁字母/单词（技术借词）：倾向 B
    - 中文标签几乎全为 CJK，英文为普通词语：倾向 S
    - 英文为短全大写缩写：倾向 B（对 lat_en）
    """

    LATIN_CHUNK = re.compile(r"[A-Za-z]{2,}")
    CJK = re.compile(r"[\u4e00-\u9fff]")
    ACRONYM_EN = re.compile(r"^[A-Z]{2,8}$")

    def predict_lat_zh(self, row: dict[str, str]) -> str:
        zh = (row.get("zh_label") or "").strip()
        en = (row.get("en_label") or "").strip()
        if not zh:
            return "S"

        latins = self.LATIN_CHUNK.findall(zh)
        cjk_n = len(self.CJK.findall(zh))
        latin_letters = sum(len(x) for x in latins)

        # 拉丁占主导（如 WiFi、GPU 直写）
        if latin_letters >= 2 and cjk_n == 0:
            return "B"
        # CJK + 拉丁混用
        if latin_letters >= 2 and cjk_n >= 1:
            return "H"
        # 少量拉丁后缀/单位（如 「X射线」中的 X）
        if latin_letters >= 1 and cjk_n >= 1:
            return "H"

        # 音译常见：中文较长且英文为单词，粗略用字符比（极易误判，TODO: 词典/音译表）
        if cjk_n >= 2 and en and len(zh) <= len(en) + 2 and self.CJK.search(zh):
            return "S"

        return "S"

    def predict_lat_en(self, row: dict[str, str]) -> str:
        en = (row.get("en_label") or "").strip()
        if not en:
            return "S"
        if self.ACRONYM_EN.match(en):
            return "B"
        # TODO: 检测英语中的明显外来语词缀/拼写（拉丁/希腊词根）以细化 S vs B
        return "S"


class AIPlaceholderClassifier(LatClassifier):
    """
    占位：后续接入大模型批量 JSON 结果时，在此读取映射表并返回。
    TODO: 实现 load_ai_lat_map(path) 与缓存。
    """

    def __init__(self, stub_default: str = "S") -> None:
        self.stub_default = stub_default if stub_default in LAT_LABELS else "S"

    def predict_lat_zh(self, row: dict[str, str]) -> str:
        return self.stub_default

    def predict_lat_en(self, row: dict[str, str]) -> str:
        return self.stub_default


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
    p = argparse.ArgumentParser(description="LAT 规则分类（baseline）")
    p.add_argument("--input", type=Path, default=None, help="默认 data/interim/master_with_spi.csv")
    p.add_argument("--output", type=Path, default=None, help="默认 data/interim/master_with_lat.csv")
    p.add_argument(
        "--mode",
        choices=("rules", "ai_stub"),
        default="rules",
        help="rules=规则基线；ai_stub=占位（全默认 S，便于接 API）",
    )
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    layout = DataLayout()
    layout.ensure_dirs()

    in_path = args.input or (layout.data_interim / "master_with_spi.csv")
    out_path = args.output or (layout.data_interim / "master_with_lat.csv")

    if not in_path.is_file():
        log.error("输入不存在: %s（若尚未跑 06，可用 master_with_ccr.csv 并 --input）", in_path)
        return

    classifier: LatClassifier
    if args.mode == "rules":
        classifier = RuleBasedLatClassifier()
    else:
        classifier = AIPlaceholderClassifier()

    rows = read_rows(in_path)
    out: list[dict[str, str]] = []
    for r in rows:
        lat_zh = classifier.predict_lat_zh(r)
        lat_en = classifier.predict_lat_en(r)
        out.append(
            {
                **r,
                "lat_zh": lat_zh,
                "lat_en": lat_en,
            }
        )

    default_base = [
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
    base_fields = list(rows[0].keys()) if rows else default_base
    extra = ["lat_zh", "lat_en"]
    fieldnames = base_fields + [x for x in extra if x not in base_fields]

    try:
        write_rows(out_path, out, fieldnames)
    except OSError as e:
        log.error("写入失败: %s", e)
        raise

    log.info("写入 %s 行 -> %s", len(out), out_path)


if __name__ == "__main__":
    main()
