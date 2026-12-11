"""被测系统 1：mem0 OSS（库模式：本地 Qdrant + 本地 fastembed + OpenAI 兼容端点 LLM）

实测踩到的坑都在这里处理：
  ① mem0 2.2.1 的 search/get_all 只认 filters={'user_id': ...}，旧文档里的 user_id= 直接抛错
  ② 本地 Qdrant 模式在 ~/.mem0/migrations_qdrant 上有进程级文件锁 → 一个进程只允许建一个 Memory
  ③ 抽取环节对 JSON 要求高：推理型模型（deepseek-v4.1-flash）返回非法 JSON → 0 条入库
  ④ HF 直连 SSL 断流，统一走 hf-mirror（envload 里已设）
  ⑤ 记忆层内部的 LLM 调用成本默认不可见 → 包一层 client 把它量出来
"""
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H
from envload import BENCH_ROOT, EMBED_MODEL, llm_settings

NAME = "mem0"
STORE = BENCH_ROOT / ".stores" / NAME
USER = "xiaoli"

if STORE.exists():
    shutil.rmtree(STORE)
STORE.mkdir(parents=True, exist_ok=True)

lock_dir = Path.home() / ".mem0" / "migrations_qdrant"
if lock_dir.exists():
    shutil.rmtree(lock_dir, ignore_errors=True)

S = llm_settings()
from mem0 import Memory

config = {
    "llm": {
        "provider": "deepseek",
        "config": {
            "model": H.MODEL,
            "api_key": S["api_key"],
            "deepseek_base_url": S["base_url"],
            "temperature": 0,
            "max_tokens": 1200,
        },
    },
    "embedder": {"provider": "fastembed", "config": {"model": EMBED_MODEL}},
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "path": str(STORE / "qdrant"),
            "collection_name": "bench",
            "embedding_model_dims": 512,
            "on_disk": True,
        },
    },
    "history_db_path": str(STORE / "history.db"),
}

corpus = H.load_corpus()
questions = H.load_questions()

m = Memory.from_config(config)

# ---- 计量：把记忆层内部的每一次 LLM 调用都记下来（默认不可观测）
inner = {"calls": 0, "cost_rmb": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
_orig_create = m.llm.client.chat.completions.create


def _counting_create(*a, **kw):
    r = _orig_create(*a, **kw)
    inner["calls"] += 1
    inner["cost_rmb"] += H._cost(r)
    u = getattr(r, "usage", None)
    if u:
        inner["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
        inner["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
    return r


m.llm.client.chat.completions.create = _counting_create

print(f"[{NAME}] 记忆层 LLM = {H.MODEL} | 答题 LLM = {H.ANSWER_MODEL} | 判分 LLM = {H.JUDGE_MODEL}")
print(f"[{NAME}] 开始灌入 {len(corpus['sessions'])} 个会话…")

extract_latency = 0.0
added = 0
for sess in corpus["sessions"]:
    msgs = [{"role": x["role"], "content": x["content"]} for x in sess["messages"]]
    t0 = time.time()
    # 实测发现：mem0 2.2.1 的 OSS SDK【不支持】timestamp 参数
    #   ValueError: The timestamp parameter is not supported by the OSS Memory SDK.
    # 也就是说官方宣传的 temporal reasoning 属于云平台专有优化，开源版拿不到 →
    # 相对时间（"上个月/这个月"）只能靠 metadata 里的日期字符串间接传递。
    res = m.add(
        msgs,
        user_id=USER,
        metadata={"session": sess["session_id"], "date": sess["date"]},
    )
    dt = time.time() - t0
    extract_latency += dt
    got = res.get("results", []) if isinstance(res, dict) else res
    added += len(got)
    print(f"  {sess['session_id']} ({sess['date']}) 抽取 {len(got)} 条, {dt:.1f}s")
    for r in got[:4]:
        if isinstance(r, dict):
            print("      ·", str(r.get("memory") or r.get("text"))[:100])

time.sleep(1)
allm = m.get_all(filters={"user_id": USER}, top_k=200)
all_mems = allm.get("results", allm) if isinstance(allm, dict) else allm
mem_texts = [str(x.get("memory") or x.get("text") or "") for x in all_mems if isinstance(x, dict)]
print(f"[{NAME}] 记忆库共 {len(mem_texts)} 条（add 累计返回 {added} 条）")
print(f"[{NAME}] 记忆层内部 LLM 调用 {inner['calls']} 次，成本 ¥{inner['cost_rmb']:.5f}")

# ------------------------------------------------------------------ 答题
per_q = []
for q in questions:
    sr = m.search(q["question"], filters={"user_id": USER}, top_k=8)
    hits = sr.get("results", sr) if isinstance(sr, dict) else sr
    recalled = [str(h.get("memory") or h.get("text") or "") for h in hits if isinstance(h, dict)]
    ans = H.answer(q["question"], recalled)
    j = H.judge(q, ans["content"])
    per_q.append(
        {
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "recalled": recalled,
            "n_recalled": len(recalled),
            "answer": ans,
            "judge": j,
            "score": j["score"],
        }
    )
    print(f"  {q['id']:>4} [{q['category']:>18}] score={j['score']} | {ans['content'][:70].replace(chr(10), ' ')}")

extras = {
    "memories_stored": len(mem_texts),
    "extract_latency_total": round(extract_latency, 1),
    "layer_llm_calls": inner["calls"],
    "layer_cost_rmb": round(inner["cost_rmb"], 5),
    "layer_prompt_tokens": inner["prompt_tokens"],
    "layer_completion_tokens": inner["completion_tokens"],
    "answer_cost_rmb": round(sum(x["answer"]["cost_rmb"] for x in per_q), 5),
    "judge_cost_rmb": round(sum(x["judge"].get("judge_cost_rmb", 0) for x in per_q), 5),
    "avg_recalled": round(sum(x["n_recalled"] for x in per_q) / len(per_q), 1),
    "answer_prompt_tokens_total": sum(x["answer"]["prompt_tokens"] for x in per_q),
}
summary = H.summarize(NAME, per_q, extras)
H.save(NAME, {"summary": summary, "per_question": per_q, "memories": mem_texts})
print("\n== 汇总 ==")
print(json.dumps(summary, ensure_ascii=False, indent=2))
