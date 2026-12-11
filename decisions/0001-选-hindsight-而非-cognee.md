# 选 Hindsight 而非 cognee 作为外部记忆层

内置 `MEMORY.md` 有硬上限、且每轮全量注入，所以要**叠加**一个外部记忆层（不是替换）。catalog 里候选有 mem0 / honcho / supermemory / cognee / hindsight / byterover / retaindb，但**多轮中文实测过、可比**的只有 cognee 与 Hindsight —— 于是在这两者之间选。

**决定**：用 **Hindsight**，`local_embedded` 模式（LLM 走我们自己的OpenAI 兼容端点）。

四条理由（都有实测/清单依据，不是感觉）：

1. **形态才是「叠加」**：hindsight 是 **memory provider** —— 逐轮自动捕获 + 召回注入，与内置记忆并行；cognee 是 **5 工具 + 2 钩子**，要 agent 自己决定去调 `cognee_recall`，那是加重负担而非叠加。
2. **注入密度**（agent 每轮的稀缺资源是上下文）：cognee 不限注入时 99.2%，但**限到 500 字符崩到 29.8%**；Hindsight 在 **486 字符**下稳在 85.5%（约 438 tok/问 vs cognee 1,566 tok/问）。
3. **我们的OpenAI 兼容端点没有 `/v1/embeddings`**（实测 501），而 cognee 默认 LLM 走 [OI] —— 落地要额外改造。
4. cognee 的库在 `~/.cognee`（**HERMES_HOME 之外、跨 profile 共用**）、默认发匿名遥测、且要常驻一个 uvicorn 服务。

**已知代价**：Hindsight 丢弃「AI 自己说过的话」（131 题里 15 题只对 1 题，cognee 15/15）。对我/Q 来说可用 `session_search` 补，但这是它的真实弱项，不掩盖。

**重新评估的触发条件**：cognee 插件改成 provider 形态、或OpenAI 兼容端点补上 `/v1/embeddings` 时重看。
