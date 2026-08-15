# ScholarAgent

[![CI](https://github.com/HirasawaNiji/scholar-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/HirasawaNiji/scholar-agent/actions/workflows/ci.yml)

**对话式学术写作 Copilot** —— 上传文献，通过对话协作完成学术文档的生成与迭代修订。

```
UI   Streamlit：文献库侧栏 | 对话流（SSE 渲染 agent 思考/工具轨迹）| PDF 预览
API  FastAPI：/api/documents /api/sessions/{id}/chat(SSE) /api/sessions/{id}/pdf /api/generate
Agent LangGraph ReAct：LLM 自主调度检索/起草/修订/编译工具，护栏限流
质量层 引用溯源协议（[C:...] → 源文献 chunk）+ Reviewer faithfulness 校验
生成层 Planner / Drafter(asyncio 并发) / Compiler + Reflexion 编译自修复
数据层 MinerU/pypdf 解析 + 双重过滤 + 物理切章 + Chroma 持久化文献库
```

> 架构设计与决策详见 [docs/architecture.md](docs/architecture.md)。

## Quick Start

### 1. Python 依赖

```bash
uv venv --python 3.11
uv sync --extra dev        # 基础运行 + 测试工具
# uv sync --extra benchmark   # 需要跑 benchmark 图表时
# uv sync --extra mineru      # 可选：MinerU 视觉解析后端（见下方说明）
```

### 2. 配置 LLM 端点

```bash
copy .env.example .env     # Windows；Linux/macOS 用 cp
# 填入 LLM_API_KEY（任意 OpenAI 兼容端点：DeepSeek/Qwen/Moonshot/Ollama…）
```

### 3. 下载嵌入模型（**仓库不含模型权重**，约 100MB）

```bash
uv run python scripts/download_model.py   # bge-small-zh-v1.5 → data/models/
# 在 .env 追加：EMBEDDING_MODEL=./data/models/bge-small-zh-v1.5
# 国内网络可在 .env 打开 HF_ENDPOINT=https://hf-mirror.com
```

### 4. 安装 LaTeX 引擎（**仓库不含**，编译出 PDF 必需）

```bash
# Windows（MiKTeX，首次编译会自动安装缺失宏包）：
winget install MiKTeX.MiKTeX
# 若 xelatex 不在 PATH，在 .env 追加：
# LATEX_ENGINE=C:/Users/<you>/AppData/Local/Programs/MiKTeX/miktex/bin/x64/xelatex.exe

# Ubuntu/Debian：
sudo apt install texlive-xetex texlive-lang-chinese texlive-latex-extra fonts-noto-cjk
```

### 5. 启动

```bash
make run-api      # FastAPI :8000
make run-ui       # Streamlit :8501（访问 http://localhost:8501）

# 可选：Docker 一键起（镜像自带 XeLaTeX 与中文字体）
docker compose up --build
```

### 仓库之外的大文件说明

clone 后仓库只有源码（约 6MB），以下三类依赖需按上面步骤自行准备：

| 依赖 | 大小 | 位置 | 说明 |
| ---- | ---- | ---- | ---- |
| bge-small-zh-v1.5 | ~100MB | `data/models/`（gitignored） | `scripts/download_model.py` 直连下载，支持断点续传 |
| MinerU 视觉解析模型 | 数 GB | 用户缓存目录（`~/.cache/modelscope` 等） | 仅 `uv sync --extra mineru` 后首次解析时自动下载；**不安装则自动降级 pypdf 后端**，功能可用但公式识别减弱 |
| MiKTeX 宏包 | 按需 | MiKTeX 自身管理 | 首次编译自动补装（mpm AutoInstall） |

## 三种使用方式

| 模式 | 入口 | 说明 |
| ---- | ---- | ---- |
| Copilot 对话 | Streamlit UI / `POST /api/sessions/{id}/chat` | ReAct 循环自主调度工具，SSE 流式返回思考轨迹 |
| 快速模式 | `POST /api/generate` | Planner→Drafter(并发)→Compiler+Reflexion 流水线一键出 PDF |
| Benchmark | `benchmark/*.py` | Reflexion 修复轮次 / RAG 消融 / 引用忠实度真实复现 |

## Copilot 工具集（8）

| 工具 | 作用 |
| ---- | ---- |
| `search_library` | 检索本地文献库（Chroma），预注册 `[C:...]` 引用 |
| `search_arxiv` | 搜 arXiv（Atom API，无需 key） |
| `parse_paper` | PDF/URL/arXiv id → 解析入库 |
| `plan_document` | 确定性文档骨架（main.tex + 章节树） |
| `draft_section` | 单章起草（检索证据 → 带引用标注的 LaTeX） |
| `edit_section` | 章节修订，返回 diff 摘要 |
| `compile_document` | XeLaTeX 双轮编译 + 确定性 ghost 指针修复 |
| `verify_citations` | Reviewer faithfulness 审校（supported/partial/unsupported） |

## 测试与质量

```bash
make test         # 28 tests，全 mock LLM，零费用零网络
make lint         # ruff check + format
make bench-reflexion   # 真实复现 Reflexion 修复轮次（消耗 API 额度）
```

## Benchmark 实测结果

真实 LLM 端点（deepseek-v4-flash）跑完三项基准，总费用约 ¥0.64。原始数据与运行条件见
[benchmark/results/latest](benchmark/results/latest/README.md)。

**Reflexion 编译自修复**：76 个章节切片，首遍编译通过 75%，1 轮结构化诊断修复后达 **93%**：

![Reflexion cumulative compile success](benchmark/results/latest/cumulative_success.png)

| 基准 | 关键结论 |
| ---- | ---- |
| Reflexion 修复 | 75% → 93%（毕业论文基线：43% → 93%，需 5 轮） |
| 引用忠实度 | 37 条声明中 12 supported / 19 partial / 6 无支撑，加权支撑率 ≈ 58% |
| RAG 消融 | top-3 检索上下文仅为全文注入的 29%，judge 评分接近（coverage 3.8 vs 4.3）且编译通过率更高 |

## 目录结构

```
src/scholar_agent/     # 核心包（config/llm/parsing/rag/pipeline/latex/agent/api/ui）
tests/                 # pytest 套件（mock LLM）
benchmark/             # 三脚本 + data（两篇样本论文 MD+images）
docs/                  # architecture.md 架构设计与决策
scripts/               # download_model.py（bge 模型 hf-mirror 直下）
examples/              # test_paper.pdf（端到端演示样本）
```

## License

MIT
