"""对照组：无记忆基线（提示词里的记忆恒为空，测模型自身的幻觉倾向）。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H

NAME = "no_memory"
questions = H.load_questions()

per_q = []
for q in questions:
    ans = H.answer(q["question"], [])
    j = H.judge(q, ans["content"])
    per_q.append(
        {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "recalled": [],
            "n_recalled": 0,
            "answer": ans,
            "judge": j,
            "score": j["score"],
        }
    )
    print(f"  {q['id']:>4} [{q['category']:>18}] score={j['score']} | {ans['content'][:70].replace(chr(10), ' ')}")

extras = {
    "memories_stored": 0,
    "extract_latency_total": 0,
    "layer_llm_calls": 0,
    "layer_cost_rmb": 0.0,
    "layer_prompt_tokens": 0,
    "layer_completion_tokens": 0,
    "answer_cost_rmb": round(sum(x["answer"]["cost_rmb"] for x in per_q), 5),
    "judge_cost_rmb": round(sum(x["judge"].get("judge_cost_rmb", 0) for x in per_q), 5),
    "avg_recalled": 0,
    "answer_prompt_tokens_total": sum(x["answer"]["prompt_tokens"] for x in per_q),
}
summary = H.summarize(NAME, per_q, extras)
H.save(NAME, {"summary": summary, "per_question": per_q})
print("\n== 汇总 ==")
print(json.dumps(summary, ensure_ascii=False, indent=2))
