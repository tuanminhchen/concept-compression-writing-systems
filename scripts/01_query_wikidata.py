#!/usr/bin/env python3
"""
从 Wikidata SPARQL 端点拉取中英概念对，按领域分别保存原始 CSV。
支持重试、限流、断点续跑（跳过已存在且非空的输出文件，可用 --force 覆盖）。
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import argparse
import csv
import json
import logging
import re
import time
import importlib.util
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

if importlib.util.find_spec("requests") is not None:
    import requests  # pyright: ignore[reportMissingModuleSource]

    HAS_REQUESTS = True
else:
    requests = None  # type: ignore[assignment, misc]
    HAS_REQUESTS = False

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)

WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
USER_AGENT = "ConceptCompressionResearch/1.0 (academic; Python)"

# 查询文件 stem -> (domain, subdomain)
QUERY_REGISTRY: dict[str, tuple[str, str]] = {
    "science_tech": ("science_tech", "general"),
    "institution_policy": ("institution_policy", "general"),
    "digital_neologism": ("digital_neologism", "general"),
}


def load_sparql(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _run_sparql_urllib(
    query: str,
    timeout: int,
    max_retries: int,
    base_sleep: float,
) -> dict[str, Any]:
    """使用标准库 urllib 执行 GET SPARQL（无第三方依赖）。"""
    qs = urllib.parse.urlencode({"query": query, "format": "json"})
    url = f"{WIKIDATA_SPARQL}?{qs}"
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/sparql-results+json",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                if status == 429:
                    wait = base_sleep * (2**attempt)
                    log.warning("HTTP 429，等待 %.1f 秒后重试 (%s/%s)", wait, attempt + 1, max_retries)
                    time.sleep(wait)
                    continue
                raw = resp.read().decode("utf-8")
            return json.loads(raw)
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 429:
                wait = base_sleep * (2**attempt)
                log.warning("HTTP 429，等待 %.1f 秒后重试 (%s/%s)", wait, attempt + 1, max_retries)
                time.sleep(wait)
                continue
            wait = base_sleep * (2**attempt)
            log.warning("HTTP 错误 %s: %s；%.1f 秒后重试", e.code, e.reason, wait)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
            last_err = e
            wait = base_sleep * (2**attempt)
            log.warning("请求失败: %s；%.1f 秒后重试 (%s/%s)", e, wait, attempt + 1, max_retries)
            time.sleep(wait)
    raise RuntimeError(f"SPARQL 在 {max_retries} 次重试后仍失败: {last_err}")


def _run_sparql_requests(
    query: str,
    session: Any,
    timeout: int,
    max_retries: int,
    base_sleep: float,
) -> dict[str, Any]:
    """使用 requests 执行 SPARQL。"""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(
                WIKIDATA_SPARQL,
                params={"query": query, "format": "json"},
                timeout=timeout,
            )
            if resp.status_code == 429:
                wait = base_sleep * (2**attempt)
                log.warning("HTTP 429，等待 %.1f 秒后重试 (%s/%s)", wait, attempt + 1, max_retries)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, json.JSONDecodeError) as e:
            last_err = e
            wait = base_sleep * (2**attempt)
            log.warning("请求失败: %s；%.1f 秒后重试 (%s/%s)", e, wait, attempt + 1, max_retries)
            time.sleep(wait)
    raise RuntimeError(f"SPARQL 在 {max_retries} 次重试后仍失败: {last_err}")


def run_sparql(
    query: str,
    session: Any | None,
    timeout: int = 120,
    max_retries: int = 5,
    base_sleep: float = 2.0,
) -> dict[str, Any]:
    """执行 SPARQL，失败时指数退避重试。已安装 requests 时优先使用，否则回退 urllib。"""
    if HAS_REQUESTS and session is not None:
        return _run_sparql_requests(query, session, timeout, max_retries, base_sleep)
    return _run_sparql_urllib(query, timeout, max_retries, base_sleep)


def bindings_to_rows(
    data: dict[str, Any],
    domain: str,
    subdomain: str,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for b in data.get("results", {}).get("bindings", []):
        row: dict[str, str] = {"domain": domain, "subdomain": subdomain}
        for _var_name, cell in b.items():
            if isinstance(cell, dict) and "value" in cell:
                row[_var_name] = cell["value"]
        cid = str(row.get("concept_id", "") or "")
        m = re.search(r"(Q\d+)", cid)
        if m:
            row["concept_id"] = m.group(1)
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "concept_id",
        "domain",
        "subdomain",
        "en_label",
        "zh_label",
        "en_desc",
        "zh_desc",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def process_one_query(
    rq_path: Path,
    out_path: Path,
    session: Any | None,
    sleep_sec: float,
    force: bool,
) -> int:
    stem = rq_path.stem
    if stem not in QUERY_REGISTRY:
        log.error("未注册的查询文件: %s（请在 QUERY_REGISTRY 中配置）", rq_path.name)
        return 0
    domain, subdomain = QUERY_REGISTRY[stem]

    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        log.info("跳过已存在文件: %s（使用 --force 可覆盖）", out_path)
        return 0

    query = load_sparql(rq_path)
    log.info("执行查询: %s -> %s", rq_path.name, out_path.name)
    data = run_sparql(query, session=session)
    rows = bindings_to_rows(data, domain=domain, subdomain=subdomain)
    write_csv(out_path, rows)
    log.info("写入 %s 行 -> %s", len(rows), out_path)
    if sleep_sec > 0:
        time.sleep(sleep_sec)
    return len(rows)


def run_all(
    layout: DataLayout,
    query_dir: Path | None,
    sleep_sec: float,
    force: bool,
    only: list[str] | None,
) -> None:
    layout.ensure_dirs()
    qdir = query_dir or layout.queries_wikidata
    if not qdir.is_dir():
        log.error("查询目录不存在: %s", qdir)
        return

    session = None
    if HAS_REQUESTS:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"})
        log.info("HTTP 客户端: requests")
    else:
        log.warning("未安装 requests，使用标准库 urllib（建议仍执行 pip install -r requirements.txt）")

    total = 0
    for rq_path in sorted(qdir.glob("*.rq")):
        if only and rq_path.stem not in only:
            continue
        out_name = f"wikidata_{rq_path.stem}.csv"
        out_path = layout.data_raw / out_name
        try:
            n = process_one_query(rq_path, out_path, session, sleep_sec, force)
            total += n
        except Exception as e:
            log.exception("处理 %s 失败: %s", rq_path.name, e)

    log.info("本轮合计写入约 %s 行（含跳过的已存在文件则不计入）", total)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="从 Wikidata 拉取中英概念对并保存 CSV")
    p.add_argument(
        "--query-dir",
        type=Path,
        default=None,
        help="SPARQL 文件目录（默认 queries/wikidata）",
    )
    p.add_argument("--sleep", type=float, default=3.0, help="每次查询后的休眠秒数（限流）")
    p.add_argument("--force", action="store_true", help="覆盖已存在的原始 CSV")
    p.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="仅运行指定 stem，例如 science_tech institution_policy",
    )
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    layout = DataLayout()
    run_all(layout, args.query_dir, args.sleep, args.force, args.only)


if __name__ == "__main__":
    main()
