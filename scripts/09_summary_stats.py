#!/usr/bin/env python3
"""
基于 final_dataset.csv（或同类主表）生成描述统计表与 matplotlib 图（不使用 seaborn）。
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)

# PNG 导出分辨率（论文/印刷可用较高 DPI）
FIGURE_DPI = 780


def figure_text(s: str) -> str:
    """图中可见文字：下划线改为空格（如 en_tokens → en tokens，spi_en → spi en）。"""
    return str(s).replace("_", " ")


def configure_figure_fonts() -> None:
    """全图使用 Times New Roman；需在创建 Figure 之前调用。"""
    matplotlib.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "axes.unicode_minus": False,
        }
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def safe_float(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def write_stats_table(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="描述统计与基础图表")
    p.add_argument("--input", type=Path, default=None, help="默认 data/processed/final_dataset.csv")
    p.add_argument(
        "--tables-dir",
        type=Path,
        default=None,
        help="统计表输出目录（默认 outputs/tables）",
    )
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=None,
        help="图输出目录（默认 outputs/figures）",
    )
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    layout = DataLayout()
    layout.ensure_dirs()

    in_path = args.input or (layout.data_processed / "final_dataset.csv")
    tables_dir = args.tables_dir or layout.outputs_tables
    fig_dir = args.figures_dir or layout.outputs_figures

    if not in_path.is_file():
        log.error("输入不存在: %s", in_path)
        return

    rows = read_rows(in_path)
    log.info("载入 %s 行", len(rows))

    # 1) 每 domain 样本数
    dom_cnt = Counter((r.get("domain") or "unknown").strip() or "unknown" for r in rows)

    # 2) CCR
    ccr_vals = [v for r in rows if (v := safe_float((r.get("ccr") or "").strip())) is not None]

    ccr_mean = statistics.fmean(ccr_vals) if ccr_vals else float("nan")
    ccr_med = statistics.median(ccr_vals) if ccr_vals else float("nan")
    ccr_std = statistics.stdev(ccr_vals) if len(ccr_vals) > 1 else 0.0

    # 3) SPI 分布
    spi_en_c = Counter((r.get("spi_en") or "").strip() or "NA" for r in rows)
    spi_zh_c = Counter((r.get("spi_zh") or "").strip() or "NA" for r in rows)

    # 4) LAT
    lat_en_c = Counter((r.get("lat_en") or "").strip() or "NA" for r in rows)
    lat_zh_c = Counter((r.get("lat_zh") or "").strip() or "NA" for r in rows)

    summary_lines = [
        "# summary_stats",
        f"n_rows={len(rows)}",
        "",
        "## domain_counts",
        *[f"{k}\t{v}" for k, v in sorted(dom_cnt.items())],
        "",
        "## ccr",
        f"n_valid={len(ccr_vals)}",
        f"mean={ccr_mean}",
        f"median={ccr_med}",
        f"std={ccr_std}",
        "",
        "## spi_en_counts",
        *[f"{k}\t{v}" for k, v in sorted(spi_en_c.items())],
        "",
        "## spi_zh_counts",
        *[f"{k}\t{v}" for k, v in sorted(spi_zh_c.items())],
        "",
        "## lat_en_counts",
        *[f"{k}\t{v}" for k, v in sorted(lat_en_c.items())],
        "",
        "## lat_zh_counts",
        *[f"{k}\t{v}" for k, v in sorted(lat_zh_c.items())],
    ]

    try:
        write_stats_table(tables_dir / "summary_domain_counts.tsv", ["domain\tn"] + [f"{k}\t{v}" for k, v in sorted(dom_cnt.items())])
        write_stats_table(
            tables_dir / "summary_ccr_stats.tsv",
            ["metric\tvalue", f"n_valid\t{len(ccr_vals)}", f"mean\t{ccr_mean}", f"median\t{ccr_med}", f"std\t{ccr_std}"],
        )
        write_stats_table(tables_dir / "summary_full.txt", summary_lines)
    except OSError as e:
        log.error("写入统计表失败: %s", e)
        raise

    configure_figure_fonts()

    # 图：domain 柱状图
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = [figure_text(k) for k in sorted(dom_cnt.keys())]
        keys_sorted = list(sorted(dom_cnt.keys()))
        vals = [dom_cnt[k] for k in keys_sorted]
        ax.bar(labels, vals, color="#4C72B0")
        ax.set_title(figure_text("Sample count by domain"))
        ax.set_xlabel(figure_text("domain"))
        ax.set_ylabel(figure_text("count"))
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_domain_counts.png", dpi=FIGURE_DPI)
        plt.close(fig)
    except Exception as e:
        log.warning("绘制 domain 图失败: %s", e)

    # CCR 直方图
    if ccr_vals:
        try:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(ccr_vals, bins=min(30, max(5, int(math.sqrt(len(ccr_vals))))), color="#55A868", edgecolor="white")
            ax.set_title(figure_text("CCR distribution (en_tokens / zh_tokens)"))
            ax.set_xlabel(figure_text("CCR"))
            ax.set_ylabel(figure_text("frequency"))
            fig.tight_layout()
            fig.savefig(fig_dir / "fig_ccr_hist.png", dpi=FIGURE_DPI)
            plt.close(fig)
        except Exception as e:
            log.warning("绘制 CCR 直方图失败: %s", e)

    # SPI 分组柱状（en vs zh 在同一图，简单并列）
    try:
        keys = sorted(set(spi_en_c.keys()) | set(spi_zh_c.keys()))
        x = range(len(keys))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar([i - w / 2 for i in x], [spi_en_c.get(k, 0) for k in keys], width=w, label=figure_text("spi_en"), color="#4C72B0")
        ax.bar([i + w / 2 for i in x], [spi_zh_c.get(k, 0) for k in keys], width=w, label=figure_text("spi_zh"), color="#C44E52")
        ax.set_xticks(list(x))
        ax.set_xticklabels([figure_text(k) for k in keys], rotation=30, ha="right")
        ax.set_title(figure_text("SPI value counts (EN vs ZH)"))
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_spi_counts.png", dpi=FIGURE_DPI)
        plt.close(fig)
    except Exception as e:
        log.warning("绘制 SPI 图失败: %s", e)

    # LAT 堆叠条形图（en/zh 两张）
    for name, ctr in ("lat_en", lat_en_c), ("lat_zh", lat_zh_c):
        try:
            fig, ax = plt.subplots(figsize=(6, 4))
            labs = [figure_text(k) for k in sorted(ctr.keys())]
            keys_sorted = list(sorted(ctr.keys()))
            vals = [ctr[k] for k in keys_sorted]
            ax.barh(labs, vals, color="#8172B2")
            ax.set_title(figure_text(f"{name} distribution"))
            ax.set_xlabel(figure_text("count"))
            fig.tight_layout()
            fig.savefig(fig_dir / f"fig_{name}_counts.png", dpi=FIGURE_DPI)
            plt.close(fig)
        except Exception as e:
            log.warning("绘制 %s 图失败: %s", name, e)

    log.info("统计完成：表 -> %s ，图 -> %s", tables_dir, fig_dir)


if __name__ == "__main__":
    main()
