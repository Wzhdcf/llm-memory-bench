"""汇总报告：读 out/*.json，输出对比表 + 逐题矩阵（可重复运行，缺哪个系统就跳过哪个）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envload import BENCH_ROOT

OUT = BENCH_ROOT / "out"
ORDER = ["no_memory", "full_context", "mem0", "mem0_platform", "mem0_platform_refdate", "cognee", "hindsight", "hindsight_zh"]
LABEL = {
    "no_memory": "无记忆基线",
    "full_context": "全上下文（暴力塞原文）",
    "mem0": "mem0 OSS",
    "mem0_platform": "mem0 云平台",
    "mem0_platform_refdate": "mem0 云平台（带reference_date）",
    "cognee": "cognee",
    "hindsight": "Hindsight（开箱默认）",
    "hindsight_zh": "Hindsight（中文模型）",
}

rows = {}
for name in ORDER:
    p = OUT / f"{name}.json"
    if p.exists():
        rows[name] = json.loads(p.read_text(encoding="utf-8"))

if not rows:
    raise SystemExit("out/ 下还没有结果文件")

# ---------------------------------------------------------------- 主表
hdr = ["系统", "记忆条数", "得分率", "满分题数", "幻觉", "记忆层LLM调用", "记忆层成本¥", "答题成本¥", "答题延迟p50(s)", "平均召回条数"]
lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for name, data in rows.items():
    s = data["summary"]
    n1 = sum(1 for q in data["per_question"] if q["judge"]["score"] == 1)
    full = sum(1 for q in data["per_question"] if q["judge"]["score"] == 1)
    half = sum(1 for q in data["per_question"] if q["judge"]["score"] == 0.5)
    lines.append(
        "| "
        + " | ".join(
            [
                f"{LABEL.get(name, name)}",
                str(s.get("memories_stored", "-")),
                f"{s['score_pct']}%",
                f"{full}满/{half}半",
                str(s.get("hallucinations", 0)),
                str(s.get("layer_llm_calls", "-")),
                f"{s.get('layer_cost_rmb', 0):.4f}",
                f"{s.get('answer_cost_rmb', 0):.4f}",
                f"{s.get('answer_latency_p50', 0)}",
                str(s.get("avg_recalled", "-")),
            ]
        )
        + " |"
    )

# ---------------------------------------------------------------- 逐题矩阵
qids = []
for data in rows.values():
    for q in data["per_question"]:
        if q["id"] not in qids:
            qids.append(q["id"])
matrix = ["| 题目 | 类别 | " + " | ".join(LABEL.get(n, n) for n in rows) + " |", "|" + "---|" * (len(rows) + 2)]
cat = {q["id"]: q["category"] for data in rows.values() for q in data["per_question"]}
qtxt = {q["id"]: q["question"] for data in rows.values() for q in data["per_question"]}
for qid in qids:
    cells = []
    for name, data in rows.items():
        hit = next((q for q in data["per_question"] if q["id"] == qid), None)
        cells.append("—" if hit is None else str(hit["judge"]["score"]))
    matrix.append(f"| {qid} {qtxt.get(qid, '')[:26]} | {cat.get(qid, '')} | " + " | ".join(cells) + " |")

report = [
    "# 记忆层实测对比（memory-bench v1）",
    "",
    "语料：6 个中文会话（2026-03 → 2026-09，餐饮老板「小李」），12 道题（single-hop / multi-hop / temporal / preference-update / 幻觉检查）。",
    "口径：记忆层抽取 LLM 与答题 LLM = gemini-3.5-flash-lite（OpenAI 兼容端点），判分 LLM = gpt-5.4-mini（对三家一致）。",
    "",
    "## 主表",
    "",
    *lines,
    "",
    "## 逐题得分矩阵",
    "",
    *matrix,
    "",
]
p = OUT / "report.md"
p.write_text("\n".join(report), encoding="utf-8")
print("\n".join(report))
print(f"\n[report] 已写入 {p}（含 {len(rows)} 个系统）")
