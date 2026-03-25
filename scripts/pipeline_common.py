"""
共享路径与日志工具，供各管线脚本导入使用。
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def get_project_root() -> Path:
    """返回 concept_compression_project 根目录（scripts 的父目录）。"""
    return Path(__file__).resolve().parent.parent


class DataLayout:
    """标准数据与输出目录布局。"""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or get_project_root()
        self.data_raw = self.root / "data" / "raw"
        self.data_interim = self.root / "data" / "interim"
        self.data_processed = self.root / "data" / "processed"
        self.data_annotations = self.root / "data" / "annotations"
        self.spi_batches = self.data_annotations / "spi_batches"
        self.queries_wikidata = self.root / "queries" / "wikidata"
        self.outputs_tables = self.root / "outputs" / "tables"
        self.outputs_figures = self.root / "outputs" / "figures"
        self.prompts = self.root / "prompts"

    def ensure_dirs(self) -> None:
        for p in (
            self.data_raw,
            self.data_interim,
            self.data_processed,
            self.data_annotations,
            self.spi_batches,
            self.outputs_tables,
            self.outputs_figures,
        ):
            p.mkdir(parents=True, exist_ok=True)


def setup_logging(level: int = logging.INFO) -> None:
    """配置根日志：控制台输出，带时间戳。可多次调用以调整 level（如 --verbose）。"""
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)
