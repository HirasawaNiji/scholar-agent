# ScholarAgent 架构设计

> 对话式学术写作 Copilot：以 ReAct 循环为执行引擎、引用溯源为质量契约的学术文档协作系统。

## 总体架构

```mermaid
flowchart TB
    subgraph UI["UI 层 (Streamlit)"]
        chat[对话流<br/>SSE 渲染 agent 轨迹]
        lib[文献库侧栏]
        pdf[PDF 预览 + 章节树]
    end

    subgraph API["API 层 (FastAPI)"]
        docs_api["/api/documents 上传解析入库"]
        sess["/api/sessions/{id}/chat (SSE)"]
        quick["/api/generate 快速模式"]
    end

    subgraph Agent["Agent 层 (LangGraph ReAct)"]
        react[agent 节点 ⇄ tools 节点循环]
        guard[护栏: recursion_limit=25<br/>LLM 调用预算=40<br/>工具白名单]
    end

    subgraph Tools["工具集 (8)"]
        t1[search_library]
        t2[search_arxiv]
        t3[parse_paper]
        t4[plan_document]
        t5[draft_section]
        t6[edit_section]
        t7[compile_document]
        t8[verify_citations]
    end

    subgraph Quality["质量层"]
        reg[引用注册表<br/>marker → 源文献 chunk]
        rev[Reviewer 审校器<br/>faithfulness 二分类]
    end

    subgraph Gen["生成层"]
        pipe[快速模式流水线<br/>Planner→Drafter(并发)→Compiler]
        refl[Reflexion 编译自修复<br/>确定性 purge + 结构化诊断修复]
    end

    subgraph Data["数据层"]
        parse[MinerU / pypdf 解析]
        dvf[双重过滤 DualViewFilter]
        split[递归切分 800/150]
        chroma[(Chroma 持久化文献库)]
        xelatex[XeLaTeX 双轮编译<br/>结构化日志解析]
    end

    chat --> sess --> react
    lib --> docs_api --> parse --> dvf --> split --> chroma
    react --> Tools
    react --> guard
    t1 --> chroma
    t5 --> reg
    t8 --> rev
    reg --> rev
    t7 --> xelatex
    refl --> xelatex
    quick --> pipe --> refl
    pdf --> xelatex
```

## 核心设计决策

### 1. pipeline vs agent：控制权交给 LLM

原毕业论文系统是固定流水线（代码持有控制权，本质是"文档转换器"）。
Copilot 版的关键转变是**控制流归属**：

| | 快速模式（保留） | Copilot 模式（新增） |
|---|---|---|
| 控制权 | 代码（LangGraph 固定边） | LLM（tool_calls 自主调度） |
| 用途 | benchmark 对照基线、一键演示 | 对话式协作主路径 |
| 引用协议 | 无 | 强制 `[C:docid-chunkid]` 溯源 |

快速模式流水线（`pipeline/graph.py`）被完整保留——它既是演示路径，
也是 `benchmark/reflexion_bench.py` 与论文数据"同口径"复现的载体。

### 2. 引用溯源协议（Citation Tracing Protocol）

幻觉抑制的核心契约，贯穿生成→编译→审校全链路：

```
检索: search_library 预注册 chunk → 注册表持有 [C:docid-0007]
生成: drafter prompt 注入编号 blocks，要求"论断 [C:docid-0007]" 格式
校验: draft/edit 后未注册 marker 立即报告（违规可见）
编译: 注册 marker → \footnote{Source: ...}；未注册 marker 静默丢弃（不泄露协议符号）
审校: Reviewer(temperature=0) 逐句比对源文 → supported / partial / unsupported
修复: unsupported 触发 edit_section 重写，最多 reviewer_max_rounds 轮
```

**双文件机制**：每章维护 `.tex.src`（原始，保留 markers，供审校与 diff）
与 `.tex`（渲染 footnote 后的可编译版）。分离"证据视图"与"排版视图"。

### 3. 工具设计哲学：机械归工具，判断归 LLM

- `compile_document` 只做**确定性**修复（citation 渲染、image 暂存、ghost 指针 purge），
  失败时返回结构化诊断给 LLM——修复决策属于 orchestrator；
- `plan_document` 用确定性模板而非 LLM（大纲已由上层 LLM 决定，此处再问 LLM 是浪费）；
- 工具失败以字符串形式内联返回（`ERROR: ...`），不中断 ReAct 循环。

### 4. Reflexion 编译自修复（论文遗产的强化）

```
编译失败 → Pass 1: remove_dangling_graphics（无 LLM 的确定性 purge）
        → Pass 2: 结构化诊断（parse_latex_log 提取 fatal/行号/file_not_found）
                  而非"日志尾部 1500 字符"启发式 → LLM 修复 → 重编译
最多 max_compile_revisions 轮（默认 3，benchmark 用 5）
```

论文基准（100 切片）：首轮 43% → 5 轮累计 93%，平均修复 0.85 轮。
本仓库 `benchmark/reflexion_bench.py` 以相同测量协议在两篇样本论文上真实复现。

### 5. 双重过滤 DualViewFilter

视觉解析器（MinerU）会产生 <100px 装饰碎片及其 Markdown 幽灵指针：
- **物理层**：像素扫描，删除小图文件；
- **逻辑层**：正则擦除 `![..](..)` 指针，LLM 上下文零噪声。

两层解耦（原型曾交织在一个循环里），各自独立可测。

### 6. 事件流与可观测性

ReAct 循环的每个节点/工具调用经 `asyncio.Queue` 冒泡为 SSE 事件：
`thought / tool_call / tool_result / parse / retrieval / draft / edit /
compile / faithfulness / final`。UI 实时渲染 agent 的"思考过程"，
这也是面试可讲的可观测性设计。

## 目录结构

```
src/scholar_agent/
├── config.py               # pydantic-settings：LLM/检索/并发/护栏全参数化
├── llm/client.py           # AsyncOpenAI：空响应拦截+退避重试+Semaphore 限流+预算计数
├── parsing/                # base 接口 / mineru(Popen 进度回调) / pypdf 降级
├── rag/                    # splitter / retriever(dense|mmr|hybrid) / library(多文档 Chroma)
├── pipeline/               # filters / chaptering / prompts / graph(快速模式流水线)
├── latex/compiler.py       # XeLaTeX 双轮编译 + 结构化日志解析 + 确定性 ghost purge
├── agent/                  # state(文档状态树+引用注册表) / tools(8工具) / copilot(ReAct) / reviewer
├── api/                    # FastAPI：documents / sessions(SSE) / generate / tasks
└── ui/streamlit_app.py     # 三栏：文献库 | Copilot 对话 | PDF 预览

benchmark/                  # reflexion_bench / rag_ablation / faithfulness_eval
tests/                      # 28 tests，全 mock LLM（无网络、零费用）
scripts/download_model.py   # bge-small-zh-v1.5 直连 hf-mirror 下载
```

## 护栏清单

| 护栏 | 机制 | 位置 |
|---|---|---|
| 循环长度 | `recursion_limit=25`（LangGraph config） | copilot.py |
| LLM 调用预算 | `calls_made >= 40` 抛错友好终止 | llm/client.py |
| 工具白名单 | 未知工具名内联返回错误消息 | copilot.py `_tool_node` |
| 并发限流 | `asyncio.Semaphore(4)` | llm/client.py |
| 编译超时 | `compile_timeout=60s` | latex/compiler.py |
| 审校轮数 | `reviewer_max_rounds=2` | config.py |
| 未注册引用 | draft 时报告违规；编译时丢弃 | tools.py / state.py |
| 推理模型空响应 | `thinking.type=disabled` + 空 content 拦截重试 | llm/client.py |
| fixer 输出截断 | \\begin/\\end 配平校验，不平衡不落盘 | pipeline/graph.py |
| 无 bib 引用命令 | `remove_unresolved_citations` 确定性 purge | latex/compiler.py |
