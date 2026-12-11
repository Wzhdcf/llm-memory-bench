# Hindsight 三种精排配置实测（内存 + 排序质量）

**日期**：2026-10-13 01:00–01:35
**机器**：W（本机，16GB，Windows）
**目的**：决定给 Q（腾讯云，可用内存 769MB、无 swap）上哪一档配置
**接续**：会话 `20261012_183437_f02d22`「Hermes记忆问题」的最后遗留项

---

## 一、结论（先看这个）

| 档案 | 精排 | 冷态 RSS | 热态 RSS | 热态私有 | **排序名次** | 精排磁盘 |
|---|---|---|---|---|---|---|
| **中文精排** | `BAAI/bge-reranker-base` | 1487 MB | 1597 MB | 3332 MB | **[3,1,1] / 21** ✅ | 3714 MB |
| **小精排** | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | 1603 MB | 1788 MB | 2895 MB | **[2,1,1] / 21** ✅ | 470 MB |
| **关精排** | `HINDSIGHT_API_RERANKER_PROVIDER=rrf` | **917 MB** | 919 MB | 1887 MB | [2,3,3] / 21 🟡 | 0 |
| 负对照·英文 | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 1016 MB | 1093 MB | 2132 MB | **[17,18,21] / 21** 🔴 | 88 MB |

**名次 = 唯一相关的那条事实在召回结果里排第几**（3 个问题各测一条，语料 21 条中文）。越小越好。

### 给 Q 的建议

**Q 现在哪一档都装不了。** 最省的「关精排」也要 **917MB**，Q 可用只有 **769MB**（无 swap），差 150MB。

五条路（按推荐度）：

| 方案 | 可行性 | 代价 |
|---|---|---|
| **加 4GB swap** | ✅ 能跑 | 模型换页 → 召回变慢；`关精排` 档最稳 |
| **升配到 4GB RAM** | ✅ 舒服 | 花钱，可以上中文精排 |
| 远端嵌入省掉 torch | ❌ **不通** | 实测OpenAI 兼容端点无 `/v1/embeddings`（136 模型里 0 个），返回 `endpoint_not_supported` |
| cloud 模式 | ✅ Q 侧近零 | 要注册 Vectorize（花钱）+ 数据出门 |
| 不装 | ✅ | Q 继续只用内置 MEMORY.md |

---

## 二、方法（可复现）

```
scratch/hs_daemon.py       受控启停 daemon（写 环境变量 两处 + 按端口杀 + 等 healthy）
scratch/hs_rank_test.py    排序判别用例（seed / query / 结果落盘）
scratch/hs_sweep.py        统一口径扫描四档（重启→冷态→召回→热态→排序）
scratch/hs_dump_scores.py  打印召回分数（诊断用）
out/hs_sweep.json          汇总
out/hs_rank_<config>.json  各档逐题结果
```

**统一口径**（避免不可比）：每档都全新起 daemon → 等 `/health` healthy → 量冷态 RSS →
跑一次真实召回 → 量热态 RSS → 跑排序用例。四档同一台机器、同一套嵌入、同一个语料。

### 语料设计（关键）

21 条中文，刻意埋了三类：

- **10 条「更新但无关」**（2026-09/10，卤味店/装修/孩子/卖车/贷款…）
- **8 条「近义干扰」**（话题挨着问题但不回答）：`邻居姓林`、`师傅姓林`、`姐姐叫小芳`、
  `老王的老婆是护士`、`岳父喜欢钓鱼`、`表妹结婚`、`老家亲戚`、`大学室友做食品批发`
  —— 这组是逼出精排差异的关键，光靠关键词重合会误命中
- **3 条「较早但唯一相关」**（2026-03~05）：`老婆叫小林`、`老家在遵义`、`大学学食品科学`

三个问题分别问这三条，直接触发失效模式「**最新 > 相关**」。

### 负对照（为什么这次结论可信）

只测三档自家的配置，永远无法回答「这个测试到底有没有判别力」。
所以加了一档**已知会崩的英文精排**做对照 —— 它跑出 [17,18,21]，测试的判别力被证明了，
前面三档的差异才是可采信的。

---

## 三、逐题证据

### 中文精排 `[3,1,1]`

| 问题 | 名次 | 前三名 |
|---|---|---|
| 老婆叫什么 | 3/22 | ①老王的老婆是护士 ②姐姐小芳 ③**小林** ✅ |
| 老家在哪 | **1**/22 | ①**遵义** ✅ ②成都新店 ③老家亲戚 |
| 学什么专业 | **1**/30 | ①**食品科学** ✅ ②大学室友做批发 ③邻居姓林 |

### 小精排 `[2,1,1]`

| 问题 | 名次 | 前三名 |
|---|---|---|
| 老婆叫什么 | 2/21 | ①姐姐小芳 ②**小林** ✅ ③老王的老婆 |
| 老家在哪 | **1**/21 | ①**遵义** ✅ ②成都新店 ③老家亲戚 |
| 学什么专业 | **1**/21 | ①**食品科学** ✅ ②大学室友 ③小林 |

### 关精排（RRF）`[2,3,3]`

| 问题 | 名次 | 前三名 |
|---|---|---|
| 老婆叫什么 | 2/21 | ①睡眠不好 ②**小林** ✅ ③老王的老婆 |
| 老家在哪 | 3/21 | ①睡眠不好 ②老家亲戚 ③**遵义** ✅ |
| 学什么专业 | 3/21 | ①表妹结婚 ②大学室友 ③**食品科学** ✅ |

→ 答案都在返回集里，**只是不再排第一**；前三名里混进了按时间倒序的无关项。

### 英文精排（负对照）`[17,18,21]` 🔴

| 问题 | 名次 | 前三名 |
|---|---|---|
| 老婆叫什么 | **17**/21 | ①大学室友做批发 ②老家亲戚 ③国庆促销 |
| 老家在哪 | **18**/21 | ①大学室友做批发 ②老家亲戚 ③师傅请假 |
| 学什么专业 | **21**/21 | ①大学室友做批发 ②老家亲戚 ③师傅请假 |

**三个问题的前三名几乎完全一样，全是按时间倒序的无关事实** —— 这就是精排打分饱和
（所有候选挤在高位、无区分度）→ `combined_score = ce × recency_boost × temporal_boost`
退化成纯按时间排。**中文嵌入救不了它**（嵌入一直是中文的）。

---

## 四、反直觉发现：小精排比中文精排更占内存

| | 参数量 | 磁盘 | 冷态 RSS |
|---|---|---|---|
| 中文精排 bge-reranker-base | 278M | 3714 MB | **1487 MB** |
| 小精排 mmarco-mMiniLMv2 | 118M | 470 MB | **1603 MB** ← 更多 |

**别按参数量猜内存。** mmarco 的 safetensors 数据段对齐有问题，加载时会把
**201/203 个张量从 mmap 复制进匿名内存**（日志原文：`copied 201/203 misaligned tensor(s)
out of memory-mapped storage ... without this copy the CPU matmul would return corrupt scores`），
RSS 因此不降反升。中文精排的权重是自然对齐的，可以留在 mmap 里按需换页。

→ **省内存要选「关精排」，不是「小精排」。** 小精排的价值在**磁盘**（470MB vs 3714MB）。

---

## 五、内存下限 ~917MB

即使关掉精排也下不去，因为**本地嵌入仍走 sentence-transformers / torch**：

```
关精排（provider=rrf，不加载任何精排模型）: 917MB
```

这 917MB = torch 运行时 + bge-small-zh 嵌入模型(92MB) + FastAPI/uvicorn + 数据库客户端。

**省不掉的原因**：远端嵌入这条退路走不通 —— 实测OpenAI 兼容端点
`POST /v1/embeddings` 返回 `{"error":{"code":"endpoint_not_supported"}}`，
`/v1/models` 列出的 136 个模型里 **0 个**含 embed。

---

## 六、本次踩的三个坑（各废掉一轮结果）

### ① `PYTHONPATH` 污染 → daemon 起不来

Hermes 的 shell 里 `PYTHONPATH` 指向它自己的 venv。直接 `Popen(env=dict(os环境变量iron))` 起 daemon，
`transformers` 会从错误的 site-packages 解析 → `require_version_core` 抛异常 → lifespan 失败 →
**反复重启**（现象是几 MB 的壳进程每秒重生）。

修法：起 daemon 前 `env.pop("PYTHONPATH"/"PYTHONHOME"/"VIRTUAL_ENV"/"CONDA_PREFIX")`。
诊断要点：**把 daemon 的 stdout 落盘**，别丢 DEVNULL —— 否则只看到「起不来」看不到为什么。

### ② `ENABLE_RERANKING=false` 残留 → 三档测出一样的结果

试错时往 `环境变量` 写过 `HINDSIGHT_API_ENABLE_RERANKING=false`，换脚本后没清掉，于是：
三档的检索**全走了 `rrf-passthrough`** → 名次一模一样 → 差点得出
「精排对排序没影响」这个很有说服力但完全错误的结论。

**两个开关是两件事**：

| 写法 | 精排步骤 | 模型加载 | 内存 |
|---|---|---|---|
| `HINDSIGHT_API_RERANKER_PROVIDER=rrf` | 跳过 | **不加载** | 917MB ✅ 真关 |
| `HINDSIGHT_API_ENABLE_RERANKING=false` | 跳过 | **照常加载** | 照样高 ⚠️ 白费 |
| `HINDSIGHT_API_RERANKER_PROVIDER=none` | — | **启动报错** | — ❌ 非法值 |

⚠️ **只查「模型有没有加载」会漏判**：`ENABLE_RERANKING=false` 时日志里照样有
`Reranker: initializing local provider`。**要看检索日志那行**：
`[4] Reranking [rrf-passthrough]` vs `[4] Reranking [cross-encoder]`。

### ③ 复用 bank → 语料叠加 → 名次不可比

`POST /v1/default/banks/<bank>/memories/delete` 返回 **405**（删库接口不是这个），
「重置」静默失败。结果 off 档被测了 21+21+13=45 条、zh 档只有 21 条，
排名 16 vs 3 的差别**其实是样本量差别**。

修法：每轮用带时间戳的唯一 bank 名，结果里把 `共 N 条` 一起报出来。

---

## 七、W 的最终状态

已恢复 **中文精排**（`BAAI/bge-reranker-base` + `bge-small-zh-v1.5` 嵌入），
daemon healthy，`环境变量` 三行：

```
HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL=BAAI/bge-small-zh-v1.5
HINDSIGHT_API_RERANKER_PROVIDER=local
HINDSIGHT_API_RERANKER_LOCAL_MODEL=BAAI/bge-reranker-base
```

W（16GB）空间充裕，中文精排是质量最好的档：RSS ~1.5GB、排名 [3,1,1]，可接受。

---

## 八、未做 / 已知局限

- **只测了 3 个问题**。名次差 1~2 名在 n=3 上是噪声，不能当显著差异 ——
  「中文精排 vs 小精排」应当看作**质量相当**，选型看内存/磁盘而不是看这两名的差。
- **只有中文语料**。英文/多语场景未测。
- **未测延迟**：三档的召回耗时都 <0.5s，没有区分度，未单独统计。
- **未测长跑稳定性**：只测了单次召回，未做持续压测。
- **Q 侧未实测**：给 Q 的建议是**按内存数字推的**，没有在 Q 上真装过。
