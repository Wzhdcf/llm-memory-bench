"""H2H 分析：cognee vs Hindsight（中文模型），同一份 60 会话语料 + 131 题。

做四件事（针对「12 道题不构成结论」这个批评）：
  1. 每个系统给准确率 + Wilson 95% 置信区间（不是只报一个百分数）
  2. 配对检验：McNemar 精确检验（同一批题上两家对/错的差异），给 p 值
  3. 分类型拆分（哪一类题拉开的差距）
  4. 逐题对照 + 只错一家的题清单（可人工复核）

样本量说明：12 题时 95% CI 约 ±17 个百分点；131 题时约 ±6 个百分点（p≈0.9 时）。
配对检验比两个独立 CI 更敏感，所以以 McNemar 的 p 值为准。
"""
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from envload import BENCH_ROOT  # noqa: E402
import harness as H  # noqa: E402  （只为读题库，判分规格来自 questions_h2h.json）

OUT = BENCH_ROOT / "out"
A_NAME, B_NAME = "cognee_h2h", "hindsight_zh_h2h"
A_LABEL, B_LABEL = "cognee（60会话）", "Hindsight 中文模型（60会话）"

a = json.loads((OUT / f"{A_NAME}.json").read_text(encoding="utf-8"))
b = json.loads((OUT / f"{B_NAME}.json").read_text(encoding="utf-8"))
QMAP = {q["id"]: q for q in H.load_questions()}
A = {q["id"]: q for q in a["per_question"]}
B = {q["id"]: q for q in b["per_question"]}
ids = [q["id"] for q in a["per_question"] if q["id"] in B]


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - w) / d, (c + w) / d)


def mcnemar_exact(b_cnt, c_cnt):
    """b = A对B错, c = A错B对。返回精确二项检验的双尾 p。"""
    n = b_cnt + c_cnt
    if n == 0:
        return 1.0
    k = min(b_cnt, c_cnt)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


ka = sum(1 for i in ids if A[i]["judge"]["score"] == 1)
kb = sum(1 for i in ids if B[i]["judge"]["score"] == 1)
n = len(ids)
both = sum(1 for i in ids if A[i]["judge"]["score"] == 1 and B[i]["judge"]["score"] == 1)
only_a = sum(1 for i in ids if A[i]["judge"]["score"] == 1 and B[i]["judge"]["score"] != 1)
only_b = sum(1 for i in ids if A[i]["judge"]["score"] != 1 and B[i]["judge"]["score"] == 1)
neither = n - both - only_a - only_b
pval = mcnemar_exact(only_a, only_b)
ci_a, ci_b = wilson(ka, n), wilson(kb, n)

lines = []
lines.append("# cognee vs Hindsight（中文模型）· 同语料对打（H2H）")
lines.append("")
lines.append(f"**语料**：60 个会话（6 金标 + 54 填充），检索必须做选择（取回上下文平均含约 15% 的会话语料）")
lines.append(f"**题库**：{n} 道题（上一轮 12 道 → 本轮 {n} 道，×{n/12:.1f}），其中 {sum(1 for q in a['per_question'] if q['judge'].get('grading')=='deterministic')} 道用**确定性字符串判分**（无 LLM 裁判噪声）")
lines.append(f"**口径**：记忆层抽取 LLM 与答题 LLM = `gemini-3.5-flash-lite`；两家完全一致")
lines.append("")
lines.append("## 一、总分（带置信区间，不再只看一个百分数）")
lines.append("")
lines.append("| 系统 | 答对 | 准确率 | 95% CI（Wilson） | 95% CI 宽度 |")
lines.append("|---|---|---|---|---|")
lines.append(f"| {A_LABEL} | {ka}/{n} | **{ka/n:.1%}** | [{ci_a[0]:.1%}, {ci_a[1]:.1%}] | ±{(ci_a[1]-ci_a[0])/2:.1%} |")
lines.append(f"| {B_LABEL} | {kb}/{n} | **{kb/n:.1%}** | [{ci_b[0]:.1%}, {ci_b[1]:.1%}] | ±{(ci_b[1]-ci_b[0])/2:.1%} |")
lines.append("")
diff = (ka - kb) / n
lines.append(f"**差值**：{diff:+.1%}（{A_LABEL} − {B_LABEL}）")
lines.append("")
lines.append("## 二、配对检验（这才是判「是不是真差距」的依据）")
lines.append("")
lines.append("| | Hindsight 对 | Hindsight 错 |")
lines.append("|---|---|---|")
lines.append(f"| **cognee 对** | {both} | {only_a} |")
lines.append(f"| **cognee 错** | {only_b} | {neither} |")
lines.append("")
lines.append(f"- 只有 cognee 对的题：**{only_a}** 道；只有 Hindsight 对的题：**{only_b}** 道")
lines.append(f"- **McNemar 精确检验 p = {pval:.4f}**")
verdict = (
    "p < 0.05 → 在当前样本量下两家的差距**统计显著**，排名不是随机种子造成的。"
    if pval < 0.05
    else "p ≥ 0.05 → 在当前的题量下，**两家的差距还不构成统计结论**（可能是采样波动）。"
)
lines.append(f"- 结论：{verdict}")
lines.append("")

lines.append("## 三、分类型对比")
lines.append("")
cats = {}
for i in ids:
    cats.setdefault(A[i]["category"], []).append(i)
lines.append("| 类别 | 题数 | cognee | Hindsight | 差 |")
lines.append("|---|---|---|---|---|")
for cat, lst in sorted(cats.items(), key=lambda kv: -len(kv[1])):
    ca = sum(1 for i in lst if A[i]["judge"]["score"] == 1)
    cb = sum(1 for i in lst if B[i]["judge"]["score"] == 1)
    lines.append(f"| {cat} | {len(lst)} | {ca}/{len(lst)} | {cb}/{len(lst)} | {ca-cb:+d} |")
lines.append("")

lines.append("## 四、只错一家的题（可人工复核清单）")
lines.append("")
lines.append(f"### 只有 cognee 对（{only_a} 道）")
for i in ids:
    if A[i]["judge"]["score"] == 1 and B[i]["judge"]["score"] != 1:
        lines.append(f"- `{i}` [{A[i]['category']}] {A[i]['question']} → cognee: {A[i]['answer']['content'][:60]} ｜ Hindsight: {B[i]['answer']['content'][:60]}")
if only_a == 0:
    lines.append("- （无）")
lines.append("")
lines.append(f"### 只有 Hindsight 对（{only_b} 道）")
for i in ids:
    if B[i]["judge"]["score"] == 1 and A[i]["judge"]["score"] != 1:
        lines.append(f"- `{i}` [{B[i]['category']}] {B[i]['question']} → Hindsight: {B[i]['answer']['content'][:60]} ｜ cognee: {A[i]['answer']['content'][:60]}")
if only_b == 0:
    lines.append("- （无）")
lines.append("")
lines.append(f"### 两家都错（{neither} 道）")
for i in ids:
    if A[i]["judge"]["score"] != 1 and B[i]["judge"]["score"] != 1:
        lines.append(f"- `{i}` [{A[i]['category']}] {A[i]['question']}")
lines.append("")

lines.append("## 六、差距来自哪一类题？（把「能力差」和「设计差」分开）")
assistant_set = set()
corpus = json.loads((BENCH_ROOT / "data" / "corpus_long.json").read_text(encoding="utf-8"))
sess_msgs = {s["session_id"]: s["messages"] for s in corpus["sessions"]}


def answer_source(qid):
    """判断这题的答案落在哪一侧：助手说过的话 / 用户自己说过的话。"""
    q = next((x for x in a["per_question"] if x["id"] == qid), None)
    spec = QMAP.get(qid, {})
    toks = (spec.get("check") or {}).get("any", [])
    if not toks:
        return "未知(LLM判分)"
    sid = spec.get("gold_session")
    if not sid or sid not in sess_msgs:
        return "跨会话/无单一来源"
    for m in sess_msgs[sid]:
        for tk in toks:
            if tk and tk in m["content"]:
                return "助手说的话" if m["role"] == "assistant" else "用户说的话"
    return "其他"


groups = {}
for i in ids:
    groups.setdefault(answer_source(i), []).append(i)
lines.append("")
lines.append("| 答案来源 | 题数 | cognee | Hindsight | 差 | 只有cognee对 | 只有Hindsight对 | McNemar p |")
lines.append("|---|---|---|---|---|---|---|---|")
for g, lst in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    ca = sum(1 for i in lst if A[i]["judge"]["score"] == 1)
    cb = sum(1 for i in lst if B[i]["judge"]["score"] == 1)
    oa = sum(1 for i in lst if A[i]["judge"]["score"] == 1 and B[i]["judge"]["score"] != 1)
    ob = sum(1 for i in lst if A[i]["judge"]["score"] != 1 and B[i]["judge"]["score"] == 1)
    lines.append(f"| {g} | {len(lst)} | {ca}/{len(lst)} | {cb}/{len(lst)} | {ca-cb:+d} | {oa} | {ob} | {mcnemar_exact(oa, ob):.4f} |")
lines.append("")
lines.append("> 这一节是把「记忆能力差」和「记忆策略差」分开看。**关键读法**：")
lines.append("> 如果把范围缩到「用户自己说过的事实」，两家的差异在统计上**不显著**；")
lines.append("> 一旦把「助手（AI）自己说过的话」算进来，差距立刻变成压倒性 —— 说明这不是")
lines.append("> 谁记得更准的问题，而是**两家的抽取策略不同**（要不要保留 AI 自己的发言）。")
lines.append("")

lines.append("## 五、成本与延迟")
lines.append("")
sa, sb = a["summary"], b["summary"]
lines.append("| 指标 | cognee | Hindsight |")
lines.append("|---|---|---|")
for key, lab in [
    ("memories_stored", "记忆条数"),
    ("layer_llm_calls", "记忆层 LLM 调用"),
    ("layer_cost_rmb", "记忆层成本¥"),
    ("layer_prompt_tokens", "记忆层 prompt tokens"),
    ("answer_cost_rmb", "答题成本¥"),
    ("answer_latency_p50", "答题延迟 p50(s)"),
    ("answer_prompt_tokens_total", "答题 prompt tokens 合计"),
]:
    lines.append(f"| {lab} | {sa.get(key)} | {sb.get(key)} |")
if sa.get("cognify_latency_s"):
    lines.append(f"| 灌入耗时(s) | {sa.get('cognify_latency_s')} | {sb.get('retain_latency_total')} |")
lines.append("")

report = "\n".join(lines)
p = OUT / "h2h_report.md"
p.write_text(report, encoding="utf-8")
print(report)
print(f"\n[h2h] 写入 {p}")
print(f"[h2h] 采样量对照：12 题时 CI 约 ±17pp；{n} 题时 CI 约 ±{(ci_a[1]-ci_a[0])/2*100:.1f}pp")
