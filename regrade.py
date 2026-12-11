"""离线重判：拿已保存的答案，用修正后的判分规格重算分数（不用重跑被测系统）。

为什么需要它：
  确定性判分比 LLM 判分可复现，但它也会产生**假阴性**——实测踩到 3 例：
    · 答案写「他的母亲」，我的规格只收「妈」
    · 答案写「拍摄一条视频」，我的规格只收「探店」
    · 答案写「两个小时」，我的规格只收「两小时」（「两小时」不是「两个小时」的子串）
  这类错会把判分 bug 伪装成「系统能力差异」。修正规格后**免费重判**即可，
  不必让被测系统再跑一遍（Hindsight 一轮要十几分钟）。

用法： python regrade.py out/cognee_h2h.json out/hindsight_zh_h2h.json
"""
import json
import pathlib
import sys

BENCH = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
import harness as H  # noqa: E402

QMAP = {q["id"]: q for q in H.load_questions()}
OUT = BENCH / "out"


def regrade(path: pathlib.Path, write=True):
    d = json.loads(path.read_text(encoding="utf-8"))
    changed = 0
    for item in d["per_question"]:
        q = QMAP.get(item["id"])
        if not q:
            continue
        if not q.get("check"):
            # LLM 判分的题不重判：判分模型本身有随机性，重判会把噪声当成"改动"
            continue
        new = H.grade(q, item["answer"]["content"])
        old_score = item["judge"]["score"]
        if new["score"] != old_score:
            changed += 1
            print(f"  [{item['id']}] {old_score} → {new['score']}  {q['question'][:34]}")
        item["judge"] = new
        item["score"] = new["score"]
    det = [x for x in d["per_question"] if x["judge"].get("grading") == "deterministic"]
    llm = [x for x in d["per_question"] if x["judge"].get("grading") == "llm"]
    n = len(d["per_question"])
    d["summary"] = H.summarize(
        d["summary"]["system"],
        d["per_question"],
        {k: v for k, v in d["summary"].items() if k not in ("system", "questions", "avg_score", "score_pct", "hallucinations", "answer_latency_p50")},
    )
    d["summary"]["grading_deterministic"] = len(det)
    d["summary"]["grading_llm"] = len(llm)
    if write:
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    k = sum(1 for x in d["per_question"] if x["judge"]["score"] == 1)
    print(f"[regrade] {path.name}: {k}/{n} = {k/n:.1%} | 判分改动 {changed} 题 | 确定性 {len(det)} / LLM {len(llm)}")
    return d


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        regrade(OUT / pathlib.Path(arg).name)
