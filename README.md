# CookRAG — 本地中文菜谱 RAG

一个面向个人学习的中文菜谱 RAG（Retrieval-Augmented Generation，检索增强生成）项目：把 HowToCook 的 Markdown 菜谱解析为结构化数据，经切分与向量化后写入向量库，支持混合检索、拒答判定、基于上下文的 LLM 问答、多轮对话以及离线检索评测。

## 项目简介

项目以「菜品检索与问答」为场景，完整实践了 RAG 的主要环节：

- **数据解析**：用 `markdown-it-py` 解析 Markdown AST，抽取菜名、分类、难度、原料、步骤等结构化字段。
- **事实层与索引分离**：SQLite 保存原始文档、菜谱与切分结果（事实源）；ChromaDB 保存可重建的向量索引。
- **章节级切分**：按「概览 / 原料 / 份量与难度 / 步骤 / 技巧」切分，存储文本与 embedding 文本分离。
- **混合检索**：dense 向量召回 + 菜名精确匹配加权 + 按菜谱折叠 + 章节权重 + 分数差裁剪。
- **拒答机制**：检索与拒答解耦，支持 `single / dual / evidence / name_guard / hybrid` 多种判据。
- **RAG 问答**：上下文预算组装、带来源引用的回答、多轮对话与规则式追问改写。
- **离线评估**：45 条评测集（按类型分层切分 dev/test），提供 Hit / Recall / MRR / nDCG / 无答案准确率等指标，以及候选池落盘、失败归因、引用一致性检查与 reranker 实验入口。

## 数据来源

菜品数据采集自开源菜谱仓库 [HowToCook](https://github.com/Anduin2017/HowToCook)（程序员在家做饭方法指南）。解析时跳过 `template` 目录。

> 说明：仓库的 `.gitignore` 忽略了 `/data/`，因此菜谱语料、SQLite 数据库与 Chroma 索引默认不随仓库提交。首次运行前需要自行准备 `data/dishes/` 下的 Markdown 文件，再执行导入与建库步骤。

## 技术栈

| 层次 | 技术 | 用途 |
|---|---|---|
| 语言与运行时 | Python ≥ 3.11 | 项目运行环境 |
| 依赖管理 | [uv](https://docs.astral.sh/uv/) | 依赖锁定与虚拟环境（`uv.lock`） |
| 文档解析 | `markdown-it-py` | Markdown 词法与标题结构解析 |
| 数据建模 | `pydantic` v2 | 菜谱、检索结果与配置的数据校验 |
| 事实存储 | SQLite（标准库 `sqlite3`） | `documents / recipes / chunks` 三表事实源 |
| 向量存储 | `chromadb` | 持久化向量库（cosine 距离、HNSW 索引） |
| 向量模型 | `FlagEmbedding` + `torch`（`BAAI/bge-m3`） | 中英文 dense 文本向量化 |
| 重排实验 | `FlagEmbedding`（`BAAI/bge-reranker-base`） | 候选菜谱级 rerank 离线实验（结论：不采纳） |
| LLM 接入 | `openai` Python SDK | OpenAI 兼容接口的对话模型调用，支持流式输出 |
| 配置管理 | `python-dotenv` | 从 `.env` 读取模型服务配置 |
| CLI | 标准库 `argparse` | `scripts/` 下各功能入口 |
| 测试 | `pytest` | 单元测试（`tests/`，离线可运行） |
| 代码规范 | `ruff` | Lint 与导入排序（`E/F/I/UP/B`） |

## 目录结构

```text
rag_dish/
├── data/                      # 本地数据（不纳入版本管理）
│   ├── dishes/                #   菜谱 Markdown（按分类存放）
│   ├── sqlite/cookrag.db      #   SQLite 事实层
│   └── chroma/                #   Chroma 向量索引 + index_state.json
├── src/cookrag/
│   ├── ingestion/             # Markdown 解析、章节切分、导入流水线
│   ├── embeddings/            # BGE-M3 向量化服务
│   ├── storage/               # SQLite 事实层、Chroma 封装、索引构建
│   ├── retrieval/             # 向量召回、聚合折叠、菜名索引、检索服务
│   ├── generation/            # 上下文组装、Prompt、LLM 调用、问答编排、会话
│   ├── evaluation/            # 评测指标、拒答策略、引用检查、离线排序实验
│   └── schemas/               # Pydantic 数据模型
├── scripts/                   # 可执行的命令行入口
├── tests/                     # pytest 单元测试与评测集（含 dev/test 切分）
├── pyproject.toml             # 依赖、pytest 与 ruff 配置
└── uv.lock                    # 依赖锁文件
```

## 处理流程

```text
data/dishes/*.md
      │  scripts/ingest.py（解析 + 章节切分 + 幂等写入）
      ▼
SQLite 事实层（documents / recipes / chunks）
      │  scripts/index.py（全量或按文档增量）
      ▼
ChromaDB 向量索引（bge-m3, cosine）
      │  scripts/ask.py / scripts/chat.py
      ▼
检索（召回候选 → 菜名加权 → 按菜谱折叠 → 拒答判定）
      │
      ▼
上下文组装（章节排序 + 分数差裁剪 + 预算截断）
      │
      ▼
LLM 生成回答 + 来源引用
```

核心模块职责：

- `ingestion/markdown_parser.py`：纯函数解析单篇 Markdown，输出结构化 `ParsedDocument` 与解析告警。
- `ingestion/chunker.py`：章节级切分；`text` 为干净正文，`embed_text` 附带菜名与章节标题仅用于向量化；步骤按 4 条一组保留全局编号。
- `storage/sqlite_store.py`：事实层读写，基于 `content_hash` 实现幂等导入，先删旧 chunk 再写新 chunk。
- `storage/index_builder.py`：从 SQLite 构建 Chroma，支持全量重建与基于 `index_state.json` 的增量重建。
- `retrieval/service.py`：检索服务本体，负责候选召回、菜名权重、按菜谱折叠与拒答判据。
- `retrieval/fusion.py`：菜谱级聚合与打分（`max` / 支持聚合 / 章节权重）。
- `evaluation/policy.py`：拒答策略的纯函数实现，便于离线对比。
- `generation/context.py`：从 SQLite 读取命中菜谱的完整章节，按预算拼装 LLM 上下文。
- `generation/answer.py`：检索 → 上下文 → LLM 的编排，拒答时不调用模型。
- `generation/session.py`：多轮会话状态、规则式追问改写与斜杠命令格式化。

## 环境准备

### 1. 安装依赖

需要 Python ≥ 3.11 与 uv：

```bash
uv sync
```

### 2. 配置环境变量

在项目根目录创建 `.env`（不提交到版本库）：

```dotenv
LLM_API_KEY=你的 API Key
LLM_BASE_URL=OpenAI 兼容服务的 Base URL
LLM_MODEL_ID=对话模型名称
```

仅使用 `--no-llm` 检索调试或离线评测时，不需要配置 LLM 相关变量。

### 3. 离线加载向量模型（可选）

首次运行会从 HuggingFace 下载 `BAAI/bge-m3`。若网络受限或遇到 429，可先设置：

```bash
# PowerShell
$env:HF_HUB_OFFLINE="1"
```

## 快速开始

以下命令以 Windows + `.venv` 为例；在 Linux / macOS 下将 `.venv/Scripts/python.exe` 替换为 `.venv/bin/python` 即可。

```bash
# 1. 导入 Markdown 到 SQLite 事实层（幂等，重复执行只处理变化文档）
.venv/Scripts/python.exe scripts/ingest.py

# 2. 从 SQLite 全量构建 Chroma 向量索引
.venv/Scripts/python.exe scripts/index.py

# 3. 单轮问答（仅检索、不调用 LLM，便于先验证链路）
.venv/Scripts/python.exe scripts/ask.py "宫保鸡丁怎么做？" --no-llm --debug

# 4. 调用 LLM 生成回答
.venv/Scripts/python.exe scripts/ask.py "宫保鸡丁怎么做？"

# 5. 多轮对话
.venv/Scripts/python.exe scripts/chat.py --stream
```

## 命令行入口

### 数据导入与索引

| 脚本 | 说明 | 常用参数 |
|---|---|---|
| `scripts/ingest.py` | Markdown → SQLite 事实层 | `--force` 忽略哈希强制重写、`--limit N` 调试、`--stats` 查看统计 |
| `scripts/index.py` | SQLite → Chroma 向量索引 | 默认全量重建；`--changed-only` 只重建变化文档；`--doc-id <id>` 强制重建指定文档；`--limit N` 冒烟测试 |
| `scripts/build_vector_index.py` | 兼容旧命令，实际转发到 `scripts/index.py` | — |

### 问答与对话

| 脚本 | 说明 | 常用参数 |
|---|---|---|
| `scripts/ask.py` | 单轮问答：检索 → 上下文 → LLM → 答案与来源 | `--no-llm`、`--debug`、`--stream`、`--max-tokens`、`--score-margin`、`--top-k`、`--budget`、`--min-similarity`、`--save <json>` |
| `scripts/chat.py` | 多轮对话，支持规则式追问改写 | `--stream`、`--max-tokens`、`--max-history`、`--no-llm`、`--debug`；会话内命令：`/sources`、`/history`、`/debug`、`/clear`、`/exit` |
| `scripts/test_search.py` | 交互式纯向量检索调试（输入 `exit` 退出） | — |

说明：`ask.py` 与 `chat.py` 默认使用拒答策略 `name_guard`；当问题被判定为无可靠依据时会直接拒答，且不调用 LLM（`ask.py` 此时退出码为 2）。

### 评测与实验

| 脚本 | 说明 |
|---|---|
| `scripts/run_eval.py` | 在 45 条评测集上计算检索指标；`--mode baseline/collapse/collapse_boost/all`、`--sweep`、`--abstain-policy`、`--output` |
| `scripts/split_dataset.py` | 按问题类型分层切分 `dataset.json` 为 dev/test（默认拒绝覆盖已冻结文件） |
| `scripts/dump_candidates.py` | 将候选池落盘并输出失败归因表；`--candidate-k`、`--with-text`、`--from-dump`、`--limit` |
| `scripts/rank_lab.py` | 离线融合与拒答实验台，不加载向量模型、秒级运行；`--split`、`--folds`、`--policy`、`--policies`、`--grid` |
| `scripts/rerank_candidates.py` | 对候选池做菜谱级 reranker 打分（离线实验，保留入口备查） |
| `scripts/make_citation_samples.py` | 从 dev 集生成引用一致性检查样本（需要真实调用 LLM） |
| `scripts/check_citations.py` | 离线检查回答中的「数字 + 单位」能否在上下文中找到依据；有 unsupported 断言时退出码为 1 |

## 测试与代码检查

```bash
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe -m ruff check src scripts tests
```

`pytest` 配置见 `pyproject.toml`：测试目录为 `tests/`，并自动把 `src` 与项目根目录加入 `pythonpath`。单元测试以离线为主（使用假 embedder / 本地数据），不需要网络。

## 检索与评测说明（摘要）

- **默认配置**：`top_k=5`、`candidate_k=40`、`min_similarity=0.55`、`name_boost=0.1`、`max_chunks_per_recipe=2`。
- **存储与索引状态**：当前索引包含 322 篇菜谱文档、2146 个 chunk；章节分布以 `steps`、`ingredients`、`calculation` 为主。
- **评测集**：45 条，覆盖 `name / semantic / ingredient / multi_condition / step / quantity / no_answer` 七类，按 2:1 分层切分为 29 条 dev 与 16 条 test。
- **当前检索基线（v2，Top-5）**：Hit@5 0.900、Recall@5 0.760、MRR 0.786、nDCG@5 0.741；无答案判定准确率在阈值 0.55 下为 0.40，`name_guard` 策略用于改善纯菜名类问题的拒答表现。
- **生成层约束**：Prompt 要求仅依据检索上下文作答，资料缺失时明确说明「资料里没有写」，不补充外部常识。

更详细的实验记录、失败归因与变更日志维护在本地 `PROGRESS.md`（未纳入版本控制）。

## 已知限制与后续方向

- 当前为本地 CLI 项目，不包含 Web 前端、HTTP 服务、用户体系与生产级部署。
- 拒答判据目前以规则为主（纯菜名检测、双阈值、原料证据），尚未接入基于语义的 QueryAnalyzer。
- 生成质量评估（Faithfulness、Answer Relevancy）与富终端展示（Rich）尚未实现。
