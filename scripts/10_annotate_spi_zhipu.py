#!/usr/bin/env python3
"""
读取 data/annotations/spi_batches 下的 JSONL，调用智谱 Chat API 按 prompts/spi_annotation_prompt.txt 逐条生成 SPI，
将结果写入 data/annotations/spi_results（文件名 *en_results* / *zh_results* 便于 06 推断 language）。

需要环境变量 ZHIPUAI_API_KEY（勿写入代码或提交仓库）。

断点续跑：加 --resume，根据已有 *_results.jsonl 的非空行数从下一行追加；勿与 --skip-existing 同时使用。

默认模型为 glm-4-flash（智谱开放文档中的免费/Flash 档位，适合本任务的 SPI 打分；无需改用更贵模型）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from zhipuai import ZhipuAI
from zhipuai.core import ZhipuAIError

from pipeline_common import DataLayout, get_logger, setup_logging

log = get_logger(__name__)

# 智谱文档中的免费 Flash 档；若日后更名可在控制台「模型列表」替换为新的 flash 模型 id。
DEFAULT_MODEL = "glm-4-flash"


def extract_json_object(text: str) -> dict:
    """从模型原文中解析单个 JSON 对象（容忍 ```json 围栏）。"""
    s = (text or "").strip()
    if not s:
        raise ValueError("空响应")
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s)
    if fence:
        s = fence.group(1).strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("未找到 JSON 对象")
    return json.loads(s[start : end + 1])


def build_user_message(record: dict[str, str]) -> str:
    return (
        "请根据系统说明，为下列输入标注 SPI。仅输出一行 JSON 对象。\n\n"
        f"{json.dumps(record, ensure_ascii=False)}\n"
    )


def build_minimal_user_message(record: dict[str, str]) -> str:
    """不含长描述，降低 Wikidata 描述触发内容审核的概率。"""
    cid = (record.get("concept_id") or "").strip()
    lang = (record.get("language") or "").strip()
    label = (record.get("label") or "").strip()
    dom = (record.get("domain") or "").strip()
    sub = (record.get("subdomain") or "").strip()
    return (
        "请根据系统说明标注 SPI，仅输出一行 JSON："
        '{"concept_id":"...","language":"en或zh","spi":0或1或2,"reason":"...","confidence":0到1的小数}\n\n'
        f"concept_id={cid}\nlanguage={lang}\nlabel={label}\ndomain={dom}\nsubdomain={sub}\n"
        "（无描述文本，仅依据 label 与领域判断。）\n"
    )


def is_content_filter_error(exc: BaseException) -> bool:
    """智谱 1301 / contentFilter 等：user 侧被拦截，重试相同内容无意义。"""
    s = str(exc).lower()
    if "1301" in str(exc) or "contentfilter" in s:
        return True
    if "不安全" in str(exc) or "敏感" in str(exc):
        return True
    return False


def completion_raw(
    client: ZhipuAI,
    model: str,
    system_prompt: str,
    user_msg: str,
    *,
    disable_sensitive_check: bool,
) -> str:
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.3,
    }
    if disable_sensitive_check:
        # 部分账号需商务开通才生效；不生效时仍可能走内容安全，但不影响请求发出
        kwargs["sensitive_word_check"] = {"type": "ALL", "status": "DISABLE"}
    resp = client.chat.completions.create(**kwargs)
    if resp.choices and resp.choices[0].message:
        return (resp.choices[0].message.content or "").strip()
    return ""


def parse_model_json_to_row(record: dict[str, str], raw: str) -> dict:
    obj = extract_json_object(raw)
    cid = str(record.get("concept_id", "") or obj.get("concept_id", "") or "").strip()
    lang = str(record.get("language", "") or obj.get("language", "") or "").strip().lower()
    spi = obj.get("spi", "")
    reason = str(obj.get("reason", "") or "")
    conf = obj.get("confidence", None)
    try:
        conf_f = float(conf) if conf is not None and str(conf).strip() != "" else None
    except (TypeError, ValueError):
        conf_f = None
    return {
        "concept_id": cid,
        "language": lang,
        "spi": spi,
        "reason": reason,
        "confidence": conf_f,
    }


def placeholder_row(record: dict[str, str], note: str) -> dict:
    return {
        "concept_id": (record.get("concept_id") or "").strip(),
        "language": (record.get("language") or "").strip().lower(),
        "spi": "",
        "reason": note,
        "confidence": None,
    }


def annotate_one(
    client: ZhipuAI,
    model: str,
    system_prompt: str,
    record: dict[str, str],
    max_transient_retries: int = 3,
) -> dict:
    """
    返回含 concept_id, language, spi, reason, confidence 的字典（与 06 兼容）。
    遇内容安全拦截时依次尝试：关敏感词校验 + 全文 → desc 置空 → 短字段 JSON → 极简行文本；
    再试一轮「不关敏感词校验 + 极简文本」；仍失败则写占位行，不中断整批。
    """
    r_short = {k: (record.get(k) or "") for k in ("concept_id", "language", "label", "domain", "subdomain")}

    strategies: list[tuple[str, str]] = [
        ("完整 JSON（含 desc）", build_user_message(dict(record))),
        ("desc 置空", build_user_message({**record, "desc": ""})),
        ("仅短字段 JSON", build_user_message(r_short)),
        ("极简行文本", build_minimal_user_message(r_short)),
    ]

    last_err: Exception | None = None

    for label, user_msg in strategies:
        for attempt in range(max_transient_retries):
            try:
                raw = completion_raw(
                    client, model, system_prompt, user_msg, disable_sensitive_check=True
                )
                return parse_model_json_to_row(record, raw)
            except ZhipuAIError as e:
                last_err = e
                if is_content_filter_error(e):
                    log.warning(
                        "内容安全拦截 [%s]，换策略: %s",
                        label,
                        str(e)[:200],
                    )
                    break
                wait = 1.2 * (2**attempt)
                log.warning(
                    "调用失败，%.1fs 后重试 (%s/%s) [%s]: %s",
                    wait,
                    attempt + 1,
                    max_transient_retries,
                    label,
                    e,
                )
                time.sleep(wait)
            except (json.JSONDecodeError, ValueError) as e:
                last_err = e
                wait = 0.8 * (2**attempt)
                log.warning(
                    "解析模型 JSON 失败，%.1fs 后重试 (%s/%s) [%s]: %s",
                    wait,
                    attempt + 1,
                    max_transient_retries,
                    label,
                    e,
                )
                time.sleep(wait)

    # 再试：不关敏感词校验 + 极简文本（部分账号/策略下仅此可过）
    try:
        user_msg = build_minimal_user_message(r_short)
        raw = completion_raw(client, model, system_prompt, user_msg, disable_sensitive_check=False)
        return parse_model_json_to_row(record, raw)
    except (ZhipuAIError, json.JSONDecodeError, ValueError) as e:
        last_err = e
        log.error(
            "该条仍无法标注（多为内容审核），已写入占位，请稍后人工复核 concept_id=%s: %s",
            record.get("concept_id"),
            str(e)[:300],
        )

    return placeholder_row(
        record,
        "[api_blocked] 智谱内容安全未放行本条输入，spi 留空；可改描述或人工标注。详情: "
        + (str(last_err)[:200] if last_err else "unknown"),
    )


def count_nonempty_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def load_input_records(in_path: Path) -> list[dict[str, str]]:
    """与写入行一一对应：仅非空行且解析为 dict 的记录（与旧行为一致）。"""
    rows: list[dict[str, str]] = []
    with in_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict):
                continue
            rows.append(rec)
    return rows


def process_file(
    in_path: Path,
    out_path: Path,
    client: ZhipuAI,
    model: str,
    system_prompt: str,
    sleep_sec: float,
    skip_existing: bool,
    resume: bool,
) -> tuple[int, int, int]:
    """
    返回 (输入总条数, 本轮新写入条数, 本轮跳过/已存在条数)。
    """
    if skip_existing and out_path.is_file() and out_path.stat().st_size > 0:
        log.info("跳过已存在输出: %s", out_path.name)
        return 0, 0, 0

    records = load_input_records(in_path)
    n_in = len(records)
    if n_in == 0:
        log.warning("输入无有效行: %s", in_path.name)
        return 0, 0, 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_skip = 0
    if resume and out_path.is_file() and out_path.stat().st_size > 0:
        n_skip = count_nonempty_lines(out_path)
        if n_skip > n_in:
            log.error(
                "输出行数 (%s) 多于输入 (%s)，文件可能损坏或与当前 batch 不一致，请删除后重跑: %s",
                n_skip,
                n_in,
                out_path,
            )
            return n_in, 0, 0
        if n_skip >= n_in:
            log.info("resume: %s 已完成 %s/%s 行，跳过", out_path.name, n_skip, n_in)
            return n_in, 0, n_skip
        log.info(
            "resume: %s 从第 %s 行继续（已写入 %s 行，共 %s 条）",
            out_path.name,
            n_skip + 1,
            n_skip,
            n_in,
        )

    mode = "a" if resume and n_skip > 0 else "w"
    n_ok = 0
    with out_path.open(mode, encoding="utf-8") as fout:
        for rec in records[n_skip:]:
            row = annotate_one(client, model, system_prompt, rec)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            n_ok += 1
            if sleep_sec > 0:
                time.sleep(sleep_sec)
    return n_in, n_ok, n_skip


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="智谱 API 批量 SPI 标注")
    p.add_argument(
        "--batches-dir",
        type=Path,
        default=None,
        help="spi_batches 目录（默认 data/annotations/spi_batches）",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="输出目录（默认 data/annotations/spi_results）",
    )
    p.add_argument(
        "--prompt",
        type=Path,
        default=None,
        help="系统提示词文件（默认 prompts/spi_annotation_prompt.txt）",
    )
    p.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="智谱模型 id；默认 glm-4-flash（免费 Flash，本任务足够）。仅在需要时再改为 glm-4-plus 等",
    )
    p.add_argument("--sleep", type=float, default=0.35, help="每条请求后的休眠秒数（略限流）")
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="若目标 *_results.jsonl 已存在且非空则整文件跳过（与 --resume 互斥用途：不重跑已完成 batch）",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="断点续跑：结果文件已存在时，按已写入行数从下一行追加，不覆盖已跑完的条目",
    )
    p.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="仅处理指定文件名（不含路径），如 spi_batch_001_en.jsonl spi_batch_001_zh.jsonl",
    )
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if not os.environ.get("ZHIPUAI_API_KEY"):
        log.error("未设置环境变量 ZHIPUAI_API_KEY")
        sys.exit(1)

    layout = DataLayout()
    layout.ensure_dirs()
    batches_dir = args.batches_dir or layout.spi_batches
    out_dir = args.out_dir or (layout.data_annotations / "spi_results")
    prompt_path = args.prompt or (layout.prompts / "spi_annotation_prompt.txt")

    if not prompt_path.is_file():
        log.error("找不到提示词: %s", prompt_path)
        sys.exit(1)
    system_prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not system_prompt:
        log.error("提示词为空")
        sys.exit(1)

    if not batches_dir.is_dir():
        log.error("目录不存在: %s", batches_dir)
        sys.exit(1)

    client = ZhipuAI()
    patterns = ("spi_batch_*_en.jsonl", "spi_batch_*_zh.jsonl")
    files: list[Path] = []
    for pat in patterns:
        files.extend(sorted(batches_dir.glob(pat)))
    if args.only:
        only_set = set(args.only)
        files = [f for f in files if f.name in only_set]
    if not files:
        log.error("未找到匹配的 batch 文件: %s / %s", batches_dir, patterns)
        sys.exit(1)

    if args.resume and args.skip_existing:
        log.error("请只使用 --resume 或 --skip-existing 之一")
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in files:
        stem = in_path.stem
        out_name = f"{stem}_results.jsonl"
        out_path = out_dir / out_name
        log.info("处理 %s -> %s", in_path.name, out_name)
        try:
            n_in, n_ok, n_skipped = process_file(
                in_path,
                out_path,
                client,
                args.model,
                system_prompt,
                args.sleep,
                args.skip_existing,
                args.resume,
            )
            log.info(
                "完成 输入=%s 本轮新写入=%s 续跑跳过=%s -> %s",
                n_in,
                n_ok,
                n_skipped,
                out_path,
            )
        except OSError as e:
            log.exception("读写失败: %s", e)
            sys.exit(1)


if __name__ == "__main__":
    main()
