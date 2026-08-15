# ScholarAgent 面试 FAQ

> 面向 LLM/Agent 应用开发岗的问答准备。每个问题给出"一句话结论 + 展开深度 + 可追问点"。

---

## 项目定位类

**Q1：一句话介绍这个项目。**

ScholarAgent 是对话式学术写作 Copilot：用户上传文献，通过对话让 agent 自主完成检索、起草、审校、编译的闭环，所有生成内容强制携带可溯源引用，幻觉由 Reviewer 智能体拦截。

**Q2：它和普通的"PDF 转 LaTeX"工具有什么本质区别？**

控制流归属不同。转换器的控制流在代码里（固定流水线），agent 的控制流在 LLM 手里（ReAct 循环自主选择工具）。本项目的核心升级就是把"文档转换器"重构为"持有文档状态树、能多轮自我修正的协作 agent"。

**Q3：为什么从毕业论文项目重构，而不是新项目？**

论文项目有真实积累（Reflexion 实验数据、双重过滤算法、MinerU 集成经验），但工程化低、无溯源、不可测试。重构保留了"有数据支撑的算法遗产"，补齐了"可面试的工程能力"——这是增量叙事而非重写。

---

## 架构设计类

**Q4：为什么用 LangGraph 而不是直接写 while 循环？**

三个理由：①条件路由与状态机显式建模，循环结构可视化可审计；②checkpoint/state 抽象天然支持会话恢复；③recursion_limit 等护栏是一等公民。纯 while 循环在工具调用、事件流、护栏上都要自己造轮子。追问点：快速模式流水线也是 LangGraph（固定边），与 ReAct（条件边）形成对照——同一个框架两种控制权归属。

**Q5：ReAct 循环怎么防止失控？**

三道护栏：recursion_limit=25 限制循环深度；LLM 调用预算计数器（40 次）在 client 层拦截（而非 agent 层，因为所有调用必经 client）；工具白名单——未知工具名不崩溃而是内联返回错误消息让 LLM 自行纠正。

**Q6：工具失败怎么办？**

工具异常被捕获后以 `ERROR: ...` 字符串作为 ToolMessage 返回给 LLM，循环继续。LLM 能看到失败原因并决定重试/换路径。这比 raise 中断整个会话的体验好得多——agent 的价值之一就是容错决策。

**Q7：为什么 compile_document 失败后不自动调 LLM 修？**

设计哲学是"机械归工具，判断归 LLM"。工具只做确定性修复（ghost 指针 purge），然后把结构化诊断返回给 orchestrator——因为"改哪一章、怎么改"是判断，属于 agent 循环的决策空间。如果工具内部偷偷修，用户看不到修复轨迹，agent 也失去了协调机会。

---

## 引用溯源类（核心卖点）

**Q8：引用溯源协议具体怎么运作？**

五步闭环：①search_library 检索时把每个 chunk 预注册进引用注册表，marker 形如 `[C:docid-0007]`；②drafter prompt 注入带编号的 context blocks，要求"论断后紧跟 marker"；③生成后立即校验——未注册 marker 视为违规并报告；④编译时注册 marker 渲染为 footnote，未注册 marker 静默丢弃（不泄露协议符号进 PDF）；⑤Reviewer 逐句比对源文打 supported/partial/unsupported 标签。

**Q9：为什么不直接让 LLM 输出 \cite{key} 这种 LaTeX 原生引用？**

\cite 依赖 bibtex 条目和人工维护的 key，而我们的"引用"粒度是检索 chunk——marker 直接绑定 chunk_id，可程序化验证每个论断是否有源文支撑。footnote 只是渲染层的选择，可换成 biblatex。

**Q10：Reviewer 怎么判定 faithfulness？**

temperature=0 的严格二分类 prompt：对每个（论断, 源文片段）对输出 supported/partial/unsupported + 理由，JSON 数组。保守策略——改写弱化/强化的最多算 partial。未注册 marker 不经 LLM 直接判 unsupported（规则兜底，省调用）。

**Q11：双文件机制（.tex.src / .tex）解决什么问题？**

分离证据视图和排版视图：.src 保留 `[C:...]` markers 供审校和 diff 对比；.tex 是渲染 footnote 后的可编译版。如果只有一份文件，要么 markers 泄露进 PDF，要么审校时找不到溯源标记。

---

## 性能与数据类

**Q12：Reflexion 93% 的数字是怎么来的？**

论文实验：100 个文档切片各自独立编译，首轮 43 个直接成功，经最多 5 轮"结构化诊断 → LLM 修复 → 重编译"后累计 93 个成功，平均修复轮数 0.85（=79 次修复 ÷ 93 个成功）。注意口径：切片数 100 = 43+32+11+4+2+1+7（各轮新增成功数）。本仓库 benchmark/reflexion_bench.py 用相同协议在两篇真实论文上复现测量过程。

**Q13：Map-Reduce 并发是怎么做的？**

物理切章（H1/H2 标题切分）→ 每章独立 \input{} 子文件 → drafter 阶段 asyncio.gather 并发草拟。切章的动机不是"并行快"，而是"失败隔离"——单章编译失败可独立重试，不用整篇重来。LLM 侧用 asyncio.Semaphore(4) 限流防 429。

**Q14：双重过滤解决什么？**

视觉解析器（MinerU）的噪声两类：物理层 <100px 装饰碎片图、逻辑层 Markdown 里的幽灵图片指针。不过滤的后果是 `! LaTeX Error: File not found` 编译失败或 overfull 版面。两层解耦后可独立测试——原型把两者交织在一个循环里是重构前的技术债。

---

## 工程实践类

**Q15：测试怎么覆盖 LLM 应用？**

28 个测试全部 mock LLM（FakeLLM 脚本化返回），零网络零费用。测的是：协议逻辑（marker 提取/渲染/违规检测）、纯函数（日志解析/切章/过滤）、SSE 事件流契约（TestClient 流式断言）。LLM 本身的输出质量用 benchmark 脚本真实跑（花钱的部分和免费的部分分离）。

**Q16：SSE 事件流怎么从 agent 内部冒泡到前端？**

每个会话持有一个 asyncio.Queue；工具与节点执行时 await ctx.emit(type, data) 入队；SSE handler 并发消费队列逐条 yield `data: {...}`。工具执行在 asyncio.create_task 里跑，消费循环 0.4s 超时轮询兼听任务完成——解决了"生成式任务 + 流式响应"的经典并发问题。

**Q17：多模型端点怎么支持？**

pydantic-settings 暴露 LLM_BASE_URL/LLM_MODEL/LLM_API_KEY，任何 OpenAI 兼容端点（DeepSeek/硅基流动/Ollama）零代码切换。function calling 用 convert 到 OpenAI schema 的格式传给 chat.completions。

**Q18：如果让你加一个功能，优先做什么？**

edit_section 的句级 diff——现在修订是整章重写，句级定位（按 marker 找到违规句 → 只重写该句）能减少 token 消耗和无关变更。实现上 citation registry 已存 claims 列表，可反查句子位置。

---

## 诚实边界类（防翻车）

**Q19：这个项目的局限性？**

①Reviewer 的 LLM 判定本身有误差，faithfulness_eval 给出的是支持率而非绝对真值；②长文档章节间一致性（术语/符号）没有全局协调机制；③会话状态在内存中，重启丢失（持久化是明确的下一步）；④MinerU 解析质量依赖模型，pypdf 降级时公式丢失。

**Q20：93% 的数据能直接写在简历上吗？**

原始数据（100 切片）来自毕业论文实验环境；新仓库的 benchmark 用相同协议在两篇论文上真实复现，简历引用时应以 benchmark/results 的最新 CSV 为准，并注明测量条件（模型、切片数、轮数上限）。数据诚实是这类项目面试的生死线。
