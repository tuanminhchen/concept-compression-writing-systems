# Concept Compression Research Pipeline

面向论文《语言信息传递系统与概念压缩》的数据处理管线：从 Wikidata 构建中英概念对，计算基于 tiktoken 的 **CCR（Concept Compression Ratio）**，并为后续大模型标注 **SPI**、规则/模型 **LAT** 预留模块化接口。

## 项目目标

- **SPI（Semantic Packaging Index）**：标签语义可解释性，由 `05` 生成 batch + `prompts/spi_annotation_prompt.txt` 供 API 标注，`06` 合并回主表。
- **CCR**：\( \mathrm{CCR}_i = T_{\mathrm{EN},i} / T_{\mathrm{ZH},i} \)，由 `04` 用 OpenAI `tiktoken` 对 `en_label` / `zh_label` 计数。
- **LAT（Lexical Absorption Type）**：`07` 提供可扩展 **规则基线**（S/B/H）与 **AI 占位接口**。

## 环境

```bash
cd concept_compression_project
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 目录与数据流

| 阶段 | 脚本 | 主要输入 | 主要输出 |
|------|------|----------|----------|
| 抓取 | `scripts/01_query_wikidata.py` | `queries/wikidata/*.rq` | `data/raw/wikidata_*.csv` |
| 清洗 | `scripts/02_clean_candidates.py` | `data/raw/wikidata_*.csv` | `data/interim/candidates_clean.csv` |
| 抽样 | `scripts/03_sample_balance.py` | `candidates_clean.csv` | `data/interim/master_sample.csv` |
| CCR | `scripts/04_compute_tokens.py` | `master_sample.csv` | `data/interim/master_with_ccr.csv` |
| SPI batch | `scripts/05_prepare_spi_batches.py` | `master_with_ccr.csv` | `data/annotations/spi_batches/*` |
| 合并 SPI | `scripts/06_merge_spi_results.py` | `master_with_ccr.csv` + `data/annotations/spi_results/*` | `data/interim/master_with_spi.csv` |
| LAT | `scripts/07_lat_classification.py` | `master_with_spi.csv` | `data/interim/master_with_lat.csv` |
| 终表 | `scripts/08_build_final_table.py` | `master_with_lat.csv` | `data/processed/final_dataset.csv` |
| 统计图 | `scripts/09_summary_stats.py` | `final_dataset.csv` | `outputs/tables/*`, `outputs/figures/*.png` |

**推荐运行顺序**：`01 → 02 → 03 → 04 → 05` →（人工/程序调用 LLM 标注 SPI，结果放入 `data/annotations/spi_results/`）→ `06 → 07 → 08 → 09`。

若尚未有 SPI 结果，可将 `06` 的 `--results-dir` 留空目录，再运行 `07`；此时 `spi_*` 为空，部分行 `qc_flag` 可能为 `needs_review`。

## 从项目根运行脚本

脚本通过将 `scripts/` 加入 `sys.path` 导入 `pipeline_common`，可在项目根执行：

```bash
cd concept_compression_project
python scripts/01_query_wikidata.py --sleep 3
python scripts/02_clean_candidates.py
python scripts/03_sample_balance.py
python scripts/04_compute_tokens.py
python scripts/05_prepare_spi_batches.py
# 将模型输出 JSONL/CSV 放入 data/annotations/spi_results/
python scripts/06_merge_spi_results.py
python scripts/07_lat_classification.py --mode rules
python scripts/08_build_final_table.py
python scripts/09_summary_stats.py
```

### 断点续跑要点

- **01**：默认若 `data/raw/wikidata_<stem>.csv` 已存在且非空则跳过；`--force` 覆盖。
- **02**：若 `candidates_clean.csv` 已存在则跳过；`--force` 覆盖。
- **04**：`--resume` 时跳过已在输出中且 `en_tokens` 已填的行。
- **05**：`--skip-existing` 跳过已存在的 batch 文件。

## Wikidata 查询扩展说明

- SPARQL 存放在 `queries/wikidata/`（如 `science_tech.rq`）。若端点超时或命中偏少，可调小/调大 `LIMIT`，或按子领域拆分为更多 `.rq` 并在 `scripts/01_query_wikidata.py` 的 `QUERY_REGISTRY` 中注册 `domain/subdomain`。
- Wikidata 对 **User-Agent** 有要求；脚本已设置标识字符串。
- 中文标签语言码在不同条目上可能是 `zh`、`zh-cn`、`zh-hans` 等，查询中已用 `IN (...)` 兼容。

## 最终主表字段（`data/processed/final_dataset.csv`）

`id`, `domain`, `subdomain`, `concept_id`, `en_label`, `zh_label`, `en_desc`, `zh_desc`, `en_tokens`, `zh_tokens`, `ccr`, `spi_en`, `spi_zh`, `lat_en`, `lat_zh`, `qc_flag`, `notes`

- `qc_flag`：`ok` / `needs_review` / `drop`（清洗阶段主要用前两者；`drop` 预留给后续人工规则）。
- `ccr`：`en_tokens / zh_tokens`；`zh_tokens==0` 时在 `04` 中记 `needs_review` 且 `ccr` 为空。

## LAT 与 SPI 的后续工作

- **LAT**：`07_lat_classification.py` 中 `RuleBasedLatClassifier` 为可迭代基线；`AIPlaceholderClassifier` 为占位。可在不改动管线外壳的情况下新增 `LatClassifier` 子类并接入批量 JSON。
- **SPI**：请使用 `prompts/spi_annotation_prompt.txt`，保证每行输出为含 `spi`, `reason`, `confidence` 的 JSON；`06` 按 `concept_id` + `language` 合并，置信度低于 0.8（可调）将 `qc_flag` 升为 `needs_review`。

## 许可与引用

研究用代码；使用 Wikidata 数据请遵循 [Wikidata 数据许可](https://www.wikidata.org/wiki/Wikidata:Licensing)。
