# llm-memory-bench

中文长对话下，agent 记忆层方案的实测对比。同一套 12 道题、同一个答题模型、同一个独立判分模型，跑 8 个配置，看谁真能取回旧事实。

被测系统：无记忆基线、全上下文（把原文整段塞进提示词）、mem0（开源版 / 云平台）、cognee、Hindsight（英文默认口径 / 换成中文嵌入与精排后的口径）。

## 结果

| 系统 | 记忆条数 | 得分率 | 满分/半对 | 幻觉 | ⚠️ |
|---|---|---|---|---|---|
| 无记忆基线 | 0 | 8.3% | 1/0 | 0 | |
| 全上下文 | 0 | 87.5% | 9/3 | 0 | |
| mem0 开源版 | 21 | 79.2% | 9/1 | 2 | |
| mem0 云平台 | 25 | 87.5% | 10/1 | 1 | |
| mem0 云平台 + reference_date | 28 | 91.7% | 10/2 | 1 | |
| cognee | 135 | 91.7% | 11/0 | 1 | 嵌入模型不同，非严格公平 |
| Hindsight 英文默认 | 30 | 45.8% | 4/3 | 0 | |
| Hindsight 换中文嵌入/精排 | 30 | 95.8% | 11/1 | 0 | 嵌入与精排与其它系统不同 |

## 三个能直接用的结论

1. 小规模（一千字上下）不必上记忆层。全上下文 87.5%、零幻觉、总成本 0.0036 元；mem0 开源版 79.2%、成本 0.0209 元，贵约 5.8 倍还更差。记忆层的价值出现在上下文窗口装不下的时候。
2. 中文场景下模型配错能毁掉一个方案。同一个 Hindsight、同一套 harness、同一个记忆库，只把英文嵌入与精排换成中文模型，得分从 45.8% 到 95.8%。这是本次最大的变量。
3. 八条线全部答对了「本来就问不存在的狗」这类陷阱题。差距不在幻觉抑制，而在能不能把三个月前的旧事实取回来——两道时间题只有全上下文、cognee、mem0 云平台、中文口径的 Hindsight 答对。

## 目录

| 路径 | 内容 |
|---|---|
| `harness.py` | 公共夹具：统一 LLM、统一答题提示词、统一判分、统一记账 |
| `run_nomemory.py` / `run_fullctx.py` | 两个对照组 |
| `run_mem0.py` / `run_mem0_platform.py` | mem0 开源版与云平台；后者支持 `reference_date` 口径 |
| `run_cognee.py` / `run_cognee_standalone.py` | cognee |
| `run_hindsight.py` | Hindsight，可切英文默认与中文嵌入/精排两套 |
| `gen_corpus_long.py` / `gen_questions_h2h.py` | 语料与题库生成 |
| `analyze_h2h.py` / `analyze_squeeze.py` / `report.py` / `regrade.py` | 汇总、逐题矩阵、复评 |
| `data/` | 语料与题库（合成数据，虚构人物「小李」） |
| `out/` | 逐题结果与汇总报告 |
| `FINDINGS.md` | 完整实测报告，含成本与逐题分析 |
| `decisions/` | 选型过程中的三条决策记录 |
| `tools/md2docx/` | 顺手放在一起的小工具：Markdown 按中文排版规范转 docx |

## 复现

```bash
pip install -r requirements.txt

export BENCH_API_KEY=你的key                 # 任何 OpenAI 兼容端点都行
export BENCH_BASE_URL=https://api.example.com/v1
export BENCH_LLM_MODEL=模型名
export BENCH_JUDGE_MODEL=判分模型名           # 判分模型要独立于被测系统

python run_fullctx.py    # 跑对照组
python report.py         # 出逐题矩阵
```

嵌入走本地 fastembed（`BAAI/bge-small-zh-v1.5`，512 维，CPU 可跑），首次运行会自动下载模型。mem0 云平台另需 `MEM0_API_KEY`。Hindsight / cognee 各自安装见对应 run 脚本头部说明。

## 局限

- 语料是 6 段跨月中文会话、1089 字，题量 12 道。规模小，单题权重高，一款产品差一道题就能差 8 个百分点。
- cognee 与 Hindsight 中文口径没有和其余系统共用同一个嵌入模型，严格说不是同一把尺子，结论里已注明。
- 判分靠 LLM 打分，允许「半对」，判词与逐题答案都留在 `out/`，可以自行复判。
- 只覆盖中文、单用户、纯文本。多模态、多用户隔离、增量写入规模的退化都没测。

## 许可

MIT，见 LICENSE。
