# Benchmark 结果快照（2026-08-15）

真实 LLM 端点运行产物。时间戳原始目录（含逐 slice 工作区）不入 git，本目录为精选快照：
关键产物（CSV/图/汇总）直接平铺，逐 slice 全量证据打包在同目录的 `*-detail.zip` 中。

## 文件清单

| 文件 | 内容 |
| ---- | ---- |
| `summary.txt` / `slices.csv` / `cumulative_success.png` | Reflexion 基准汇总、逐切片记录、累计成功率曲线 |
| `faithfulness.csv` | 引用忠实度逐节判定 |
| `ablation.csv` | RAG 消融逐章判定 |
| `reflexion-*-detail.zip` | 76 个切片的完整证据（.tex 生成稿 / 编译 .log / main.pdf / aux），不含重复图片 |
| `faithfulness-*-detail.zip` | 10 节的起草稿（.tex.src，含 `[C:...]` markers） |
| `rag-ablation-*-detail.zip` | 36 个 regime 工作区（草稿 + 编译日志） |

重新打包（原始时间戳目录还在本机时）：`uv run python scripts/archive_results.py`

## 运行条件

| 项 | 值 |
| ---- | ---- |
| 模型 | `deepseek-v4-flash`（https://api.deepseek.com，thinking 已禁用） |
| 数据 | `benchmark/data/` 两篇样本论文（tang_2026 / ma_lifting，MinerU 解析的 Markdown + 图片） |
| LaTeX | MiKTeX xelatex（Windows） |
| 实际费用 | 约 ¥0.64（含一次中途修复重跑） |

## 1. Reflexion 编译自修复（reflexion_bench.py）

- `slices.csv`：76 个章节切片逐一起草 + 编译，失败进入结构化诊断修复循环（最多 5 轮）
- `cumulative_success.png`：累计成功率曲线 vs 毕业论文基线

结果：首遍 75% → 1 轮修复后 **93%**（论文基线：43% → 93%，需 5 轮）。
失败切片集中在长证明章节（`B. Proofs` 两个 part），属输出长度极限而非修复逻辑缺陷。

## 2. 引用忠实度（faithfulness_eval.py）

- `faithfulness.csv`：每节按引用协议起草后由 Reviewer 逐条声明判定

结果：10 节 37 条声明 —— supported 12 / partial 19 / unsupported+unverifiable 6，
加权支撑率 (supported + 0.5×partial) ≈ **58%**。

## 3. RAG 上下文消融（rag_ablation.py）

- `ablation.csv`：每章在 top-3 检索 / 全文注入 / 无上下文三种模式起草并评分

结果（12 章 × 3 模式）：

| 模式 | 编译通过 | 平均上下文字符 | judge coverage | judge accuracy |
| ---- | ---- | ---- | ---- | ---- |
| top3 | 4/12 | 903 | 3.8 | 4.2 |
| full | 1/12 | 3132 | 4.3 | 5.0 |
| none | 1/12 | 0 | – | – |

结论：top-3 检索把提示词上下文压缩到全文注入的约 29%，质量评分轻微下降
（coverage 3.8 vs 4.3）且编译通过率更高——支持"章内 top-k 检索是默认档"的设计选择。

## 复现

```bash
uv sync --extra benchmark
uv run python benchmark/reflexion_bench.py --plot
uv run python benchmark/faithfulness_eval.py
uv run python benchmark/rag_ablation.py
```
