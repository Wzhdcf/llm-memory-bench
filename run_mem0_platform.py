"""被测系统 4：mem0 云平台（MemoryClient / api.mem0.ai）—— 就是 OSS 版缺的那些云版专有能力。

实测摸清的云版契约（SDK 2.2.1 的文档写法是错的，这里用实测可用的写法）：
  ① add 的 user_id 必须放【顶层】。SDK docstring 说「identity 要放 filters」——
     那样调用会被服务端 400 拒（At least one entity ID is required）。
  ② add 是【异步】的：返回 {"event_id":..., "status":"PENDING"}，要等后台跑完才能搜到。
  ③ search / get_all 的 filters={"user_id":...} 是对的。
  ④ timestamp（Unix 秒）云版支持 —— OSS 版明确抛 ValueError。

云版与其它被测系统的公平性差异（结论里必须写明）：
  - 抽取/整合用的是 mem0 自己的模型栈，无法指定成本赛道统一的 gemini-3.5-flash-lite
  - 内部 LLM 调用不可观测 → 记忆层成本无法计量（只能计 API 调用数）
"""
import json
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H

KEY = os环境变量iron.get("MEM0_API_KEY")
if not KEY:
    raise SystemExit("找不到 MEM0_API_KEY")

from mem0 import MemoryClient

CST = timezone(timedelta(hours=8))


def ts(date_str):
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=CST).timestamp())


corpus = H.load_corpus()
questions = H.load_questions()
RUN_REFDATE = os环境变量iron.get("PLATFORM_REFDATE", "")  # 非空则用该日期做 reference_date
SKIP_INGEST = os环境变量iron.get("PLATFORM_SKIP_INGEST", "")  # 非空则跳过灌入、直接答题（续跑用）
NAME = "mem0_platform" + ("_refdate" if RUN_REFDATE else "")
# 两个口径必须用不同的 user_id，否则第二次运行开头的 delete_all 会把第一次的数据清掉
USER = "xiaoli_bench_platform" + ("_refdate" if RUN_REFDATE else "")

c = MemoryClient(api_key=KEY)

# ---------------------------------------------------------------- 清场
try:
    c.delete_all(filters={"user_id": USER})
    print(f"[{NAME}] 已清空 {USER} 的历史数据")
except Exception as e:  # noqa: BLE001
    print(f"[{NAME}] 清场跳过: {str(e)[:150]}")
time.sleep(3)


def all_memories(tries=4):
    """云 API + 代理都可能瞬断，必须重试（实测：VPN 隧道掉线时全走死代理 → 000）"""
    last = None
    for i in range(tries):
        try:
            r = c.get_all(filters={"user_id": USER}, page_size=200)
            items = r.get("results", r) if isinstance(r, dict) else r
            return [str(x.get("memory") or x.get("text") or "") for x in items if isinstance(x, dict)]
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"    [retry {i + 1}/{tries}] get_all 失败 {type(e).__name__}: {str(e)[:90]}")
            time.sleep(5)
    raise last


def wait_until_grew(before: int, timeout=240):
    """add 是异步的：轮询到记忆条数增长（或超时）。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(5)
        n = len(all_memories())
        if n > before:
            return n, time.time() - t0
    return len(all_memories()), time.time() - t0


print(f"[{NAME}] 记忆层 LLM = mem0 云版自带（不可指定） | 答题 = {H.ANSWER_MODEL} | 判分 = {H.JUDGE_MODEL}")

extract_latency = 0.0
if SKIP_INGEST:
    print(f"[{NAME}] PLATFORM_SKIP_INGEST 已设 → 跳过灌入，复用云端已有记忆")
else:
    print(f"[{NAME}] 开始灌入 {len(corpus['sessions'])} 个会话（异步，每个都要等）…")
    for sess in corpus["sessions"]:
        before = len(all_memories())
        msgs = [{"role": m["role"], "content": m["content"]} for m in sess["messages"]]
        r = c.add(msgs, user_id=USER, timestamp=ts(sess["date"]), metadata={"session": sess["session_id"], "date": sess["date"]})
        n, dt = wait_until_grew(before)
        extract_latency += dt
        print(f"  {sess['session_id']} ({sess['date']}) 异步完成 {dt:.1f}s → 库内 {n} 条 (+{n - before})  [{r.get('status')}]")

mems = all_memories()
print(f"[{NAME}] 记忆库共 {len(mems)} 条")
for m in mems[:8]:
    print("   ·", m[:110])

def search_retry(question, kw, tries=4):
    """云 API 偶发 RemoteProtocolError（服务器断连），必须重试，否则整轮结果作废。"""
    last = None
    for i in range(tries):
        try:
            return c.search(question, filters={"user_id": USER}, top_k=8, **kw)
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"    [retry {i + 1}/{tries}] search 失败 {type(e).__name__}: {str(e)[:90]}")
            time.sleep(6)
    raise last


# ---------------------------------------------------------------- 答题
per_q = []
for q in questions:
    kw = {"reference_date": RUN_REFDATE} if RUN_REFDATE else {}
    r = search_retry(q["question"], kw)
    hits = r.get("results", r) if isinstance(r, dict) else r
    recalled = [str(h.get("memory") or h.get("text") or "") for h in hits if isinstance(h, dict)]
    ans = H.answer(q["question"], recalled)
    j = H.judge(q, ans["content"])
    per_q.append(
        {
            "id": q["id"], "category": q["category"], "question": q["question"],
            "recalled": recalled, "n_recalled": len(recalled),
            "answer": ans, "judge": j, "score": j["score"],
        }
    )
    print(f"  {q['id']:>4} [{q['category']:>18}] score={j['score']} | {ans['content'][:70].replace(chr(10), ' ')}")

extras = {
    "memories_stored": len(mems),
    "extract_latency_total": round(extract_latency, 1),
    "layer_llm_calls": -1,        # 云版内部调用不可观测
    "layer_cost_rmb": -1.0,       # 同上，无法计量
    "layer_prompt_tokens": -1,
    "layer_completion_tokens": -1,
    "answer_cost_rmb": round(sum(x["answer"]["cost_rmb"] for x in per_q), 5),
    "judge_cost_rmb": round(sum(x["judge"].get("judge_cost_rmb", 0) for x in per_q), 5),
    "avg_recalled": round(sum(x["n_recalled"] for x in per_q) / len(per_q), 1),
    "answer_prompt_tokens_total": sum(x["answer"]["prompt_tokens"] for x in per_q),
    "reference_date": RUN_REFDATE or "(未使用)",
    "llm_provider": "mem0 云版自带模型栈（不可指定，与其它系统口径不同）",
}
summary = H.summarize(NAME, per_q, extras)
H.save(NAME, {"summary": summary, "per_question": per_q, "memories": mems})
print("\n== 汇总 ==")
print(json.dumps(summary, ensure_ascii=False, indent=2))
