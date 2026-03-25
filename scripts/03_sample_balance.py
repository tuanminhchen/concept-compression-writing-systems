#!/usr/bin/env python3
"""
按 domain 均衡抽样生成 master_sample.csv；subdomain 不足时由同 domain 其它 subdomain 补足。
支持 --resume：若输出已存在则读取已选 id 集合并从剩余候选中继续抽满目标。
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_master_sample(path: Path, rows: list[dict[str, str]]) -> None:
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
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def assign_ids(rows: list[dict[str, str]], start: int = 1) -> None:
    for i, r in enumerate(rows, start=start):
        r["id"] = str(i)


def group_by_domain(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    g: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        d = (r.get("domain") or "").strip() or "unknown"
        g.setdefault(d, []).append(r)
    return g


def group_by_subdomain(domain_rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    g: dict[str, list[dict[str, str]]] = {}
    for r in domain_rows:
        s = (r.get("subdomain") or "").strip() or "general"
        g.setdefault(s, []).append(r)
    return g


def shuffle_deterministic(items: list[dict[str, str]], seed: int) -> None:
    rng = random.Random(seed)
    rng.shuffle(items)


def balanced_sample_domain(
    domain_rows: list[dict[str, str]],
    target_n: int,
    seed: int,
) -> list[dict[str, str]]:
    """
    先尽量按 subdomain 均分；不足则从该 domain 全局池补齐。
    """
    by_sub = group_by_subdomain(domain_rows)
    subs = sorted(by_sub.keys())
    if not subs:
        return []

    shuffle_deterministic(domain_rows, seed)

    per_sub_target = max(1, target_n // len(subs))
    chosen: list[dict[str, str]] = []
    chosen_ids: set[str] = set()

    def cid(r: dict[str, str]) -> str:
        return (r.get("concept_id") or "").strip()

    # 第一轮：每个 subdomain 尽量取 per_sub_target
    for s in subs:
        pool = [r for r in by_sub[s] if cid(r) and cid(r) not in chosen_ids]
        take = pool[:per_sub_target]
        for r in take:
            chosen.append(r)
            chosen_ids.add(cid(r))

    # 第二轮：若不足 target_n，从 domain 全局剩余池补齐
    if len(chosen) < target_n:
        remainder: list[dict[str, str]] = []
        for r in domain_rows:
            c = cid(r)
            if c and c not in chosen_ids:
                remainder.append(r)
        need = target_n - len(chosen)
        for r in remainder[:need]:
            chosen.append(r)
            chosen_ids.add(cid(r))

    # 若仍不足（候选不够），则返回已有
    if len(chosen) > target_n:
        chosen = chosen[:target_n]
    return chosen


def parse_domain_targets(spec: str) -> dict[str, int]:
    """
    格式: science_tech=300,institution_policy=300,digital_neologism=300
    """
    out: dict[str, int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"无效 domain 目标片段: {part}")
        k, v = part.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="按 domain 均衡抽样生成 master_sample.csv")
    p.add_argument(
        "--input",
        type=Path,
        default=None,
        help="候选 CSV（默认 data/interim/candidates_clean.csv）",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出路径（默认 data/interim/master_sample.csv）",
    )
    p.add_argument(
        "--domain-targets",
        type=str,
        default="science_tech=300,institution_policy=300,digital_neologism=300",
        help="各 domain 目标样本量，逗号分隔 key=value",
    )
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument(
        "--resume",
        action="store_true",
        help="若输出已存在，保留已有样本并仅补充未满的 domain",
    )
    p.add_argument("--force", action="store_true", help="覆盖输出（忽略 resume）")
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    layout = DataLayout()
    layout.ensure_dirs()

    in_path = args.input or (layout.data_interim / "candidates_clean.csv")
    out_path = args.output or (layout.data_interim / "master_sample.csv")

    if not in_path.is_file():
        log.error("输入不存在: %s", in_path)
        return

    targets = parse_domain_targets(args.domain_targets)
    rows = read_csv_rows(in_path)
    by_dom = group_by_domain(rows)

    existing: dict[str, list[dict[str, str]]] = {d: [] for d in targets}
    used_cids: set[str] = set()

    if args.resume and out_path.is_file() and out_path.stat().st_size > 0 and not args.force:
        try:
            old = read_csv_rows(out_path)
            for r in old:
                d = (r.get("domain") or "").strip()
                if d in existing:
                    existing[d].append(r)
                    c = (r.get("concept_id") or "").strip()
                    if c:
                        used_cids.add(c)
            log.info("resume: 已载入现有样本各 domain 计数 %s", {k: len(v) for k, v in existing.items()})
        except OSError as e:
            log.error("读取已有输出失败: %s", e)

    final_by_domain: dict[str, list[dict[str, str]]] = {}

    for dom, tgt in targets.items():
        pool = [r for r in by_dom.get(dom, []) if (r.get("concept_id") or "").strip() not in used_cids]
        already = existing.get(dom, [])
        need = max(0, tgt - len(already))
        log.info("domain=%s 目标=%s 已有=%s 需补=%s 可用候选=%s", dom, tgt, len(already), need, len(pool))
        extra: list[dict[str, str]] = []
        if need > 0:
            dom_seed = args.seed + sum(ord(c) for c in dom)
            extra = balanced_sample_domain(pool, need, seed=dom_seed)
            for r in extra:
                c = (r.get("concept_id") or "").strip()
                if c:
                    used_cids.add(c)
        final_by_domain[dom] = already + extra

    merged: list[dict[str, str]] = []
    for dom in targets:
        merged.extend(final_by_domain.get(dom, []))

    assign_ids(merged, start=1)

    try:
        write_master_sample(out_path, merged)
    except OSError as e:
        log.error("写入失败: %s", e)
        raise

    log.info("写入 %s 行 -> %s", len(merged), out_path)


if __name__ == "__main__":
    main()
