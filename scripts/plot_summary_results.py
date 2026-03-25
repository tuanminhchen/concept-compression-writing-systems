#!/usr/bin/env python3
"""
综合结果总图（2×2 multi-panel）：Domain balance, SPI, LAT, CCR summary。
输出 PNG + PDF 至 outputs/figures/，无 GUI（Agg 后端）。
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pipeline_common import DataLayout, get_project_root, setup_logging

# 高分辨率栅格图（PDF 为矢量，不依赖此 DPI）
FIG_DPI = 300

# ---------- 数据（与论文表格一致；若需从 CSV 重算可改为读 final_dataset.csv）----------

N_TOTAL = 900

DOMAIN_LABELS = [
    "digital neologism",
    "institution policy",
    "science tech",
]
DOMAIN_COUNTS = [300, 300, 300]

# SPI
SPI_LEVELS = [0, 1, 2]
SPI_EN = [348, 544, 8]
SPI_ZH = [617, 259, 24]

# LAT（x 轴顺序固定为 S, B, H；English 的 H=0 仍保留柱形）
LAT_LABELS = ["S", "B", "H"]
LAT_EN = [874, 26, 0]
LAT_ZH = [711, 77, 112]

# CCR
CCR_MEAN = 0.661
CCR_MEDIAN = 0.500
CCR_SD = 0.487
CCR_N = 900


def _ensure_out_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _add_bar_labels(ax, bars) -> None:
    """在每个柱顶标注数值。"""
    for b in bars:
        h = b.get_height()
        ax.annotate(
            f"{int(h)}",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def main() -> None:
    setup_logging()
    root = get_project_root()
    out_dir = root / "outputs" / "figures"
    _ensure_out_dir(out_dir)

    # 版面：适中尺寸，适合双栏论文中的单栏或全宽
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0))
    fig.suptitle(
        "Summary of CCR, SPI, and LAT Results",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # ---- (a) Domain balance ----
    ax_a = axes[0, 0]
    x_dom = np.arange(len(DOMAIN_LABELS))
    bars_a = ax_a.bar(x_dom, DOMAIN_COUNTS, color="C0", edgecolor="black", linewidth=0.5)
    ax_a.set_xticks(x_dom)
    ax_a.set_xticklabels(DOMAIN_LABELS, rotation=25, ha="right")
    ax_a.set_ylabel("count")
    ax_a.set_title("(a) Domain balance")
    ax_a.set_ylim(0, max(DOMAIN_COUNTS) * 1.15)
    _add_bar_labels(ax_a, bars_a)

    # ---- (b) SPI comparison ----
    ax_b = axes[0, 1]
    x_spi = np.arange(len(SPI_LEVELS))
    w = 0.36
    b1 = ax_b.bar(x_spi - w / 2, SPI_EN, w, label="English", color="C0", edgecolor="black", linewidth=0.5)
    b2 = ax_b.bar(x_spi + w / 2, SPI_ZH, w, label="Chinese", color="C1", edgecolor="black", linewidth=0.5)
    ax_b.set_xticks(x_spi)
    ax_b.set_xticklabels([f"SPI = {k}" for k in SPI_LEVELS])
    ax_b.set_ylabel("count")
    ax_b.set_title("(b) SPI distribution")
    ax_b.legend(frameon=True, fontsize=9)
    ymax = max(max(SPI_EN), max(SPI_ZH)) * 1.12
    ax_b.set_ylim(0, ymax)
    _add_bar_labels(ax_b, b1)
    _add_bar_labels(ax_b, b2)

    # ---- (c) LAT comparison ----
    ax_c = axes[1, 0]
    x_lat = np.arange(len(LAT_LABELS))
    c1 = ax_c.bar(x_lat - w / 2, LAT_EN, w, label="English", color="C0", edgecolor="black", linewidth=0.5)
    c2 = ax_c.bar(x_lat + w / 2, LAT_ZH, w, label="Chinese", color="C1", edgecolor="black", linewidth=0.5)
    ax_c.set_xticks(x_lat)
    ax_c.set_xticklabels(LAT_LABELS)
    ax_c.set_ylabel("count")
    ax_c.set_title("(c) LAT distribution")
    ax_c.legend(frameon=True, fontsize=9)
    ymax_c = max(max(LAT_EN), max(LAT_ZH)) * 1.12
    ax_c.set_ylim(0, ymax_c)
    _add_bar_labels(ax_c, c1)
    _add_bar_labels(ax_c, c2)

    # ---- (d) CCR summary（文本面板）----
    ax_d = axes[1, 1]
    ax_d.axis("off")
    ax_d.set_title("(d) CCR summary")
    text_block = (
        f"Mean CCR = {CCR_MEAN:.3f}\n"
        f"Median CCR = {CCR_MEDIAN:.3f}\n"
        f"SD = {CCR_SD:.3f}\n"
        f"N = {CCR_N}"
    )
    ax_d.text(
        0.5,
        0.5,
        text_block,
        transform=ax_d.transAxes,
        ha="center",
        va="center",
        fontsize=12,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor="black", linewidth=0.8),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    png_path = out_dir / "fig_summary_results.png"
    pdf_path = out_dir / "fig_summary_results.pdf"
    fig.savefig(png_path, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
