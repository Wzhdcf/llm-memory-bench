"""对照组：完整上下文（不抽取、不检索，把全部对话原文塞进提示词）。

这是最重要的一条对照线 —— 记忆层的价值必须超过「暴力塞上下文」才有意义。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H

NAME = "full_context"
corpus = H.load_corpus()
questions = H.load_questions()

lines = []
for s in corpus["sessions"]:
    lines.append(f"--- {s['date']} 会话 ---")
    for msg in s["messages"]:
        who = "用户" if msg["role"] == "user" else "助手"
        lines.append(f"{who}：{msg['content']}")
transcript = "\n".join(lines)

per_q = []
for q in questions:
    ans = H.answer(q["question"], [transcript])
    j = H.judge(q, ans["content"])
    per_q.append(
        {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "recalled": [f"（完整对话 {len(transcript)} 字）"],
            "n_recalled": 1,
            "answer": ans,
            "judge": j,
            "score": j["score"],
        }
    )
    print(f"  {q['id']:>4} [{q['category']:>18}] score={j['score']} | {ans['content'][:70].replace(chr(10), ' ')}")

extras = {
    "memories_stored": 0,
    "transcript_chars": len(transcript),
    "extract_latency_total": 0,
    "layer_llm_calls": 0,
    "layer_cost_rmb": 0.0,
    "layer_prompt_tokens": 0,
    "layer_completion_tokens": 0,
    "answer_cost_rmb": round(sum(x["answer"]["cost_rmb"] for x in per_q), 5),
    "judge_cost_rmb": round(sum(x["judge"].get("judge_cost_rmb", 0) for x in per_q), 5),
    "avg_recalled": 1,
    "answer_prompt_tokens_total": sum(x["answer"]["prompt_tokens"] for x in per_q),
}
summary = H.summarize(NAME, per_q, extras)
H.save(NAME, {"summary": summary, "per_question": per_q})
print("\n== 汇总 ==")
print(json.dumps(summary, ensure_ascii=False, indent=2))
