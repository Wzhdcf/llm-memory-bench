"""cognee 独立实测（standalone）：**只测 cognee 一家**，但把上一轮的致命缺陷修掉。

上一轮的问题（我在结论里打了折）：语料只有 6 个会话 → 检索 top_k=8 必然全覆盖，
等于「全上下文 + LLM 摘要」，cognee 的检索能力根本没被检验。

这一轮：data/corpus_long.json = 60 个会话（6 金标 + 54 填充），
  - 填充会话与金标共享词汇（火锅/成都/流水/团购/解放营…），必须靠语义区分；
  - 每题都算「选择性」：取回上下文里出现了多少个不同日期，以及是否落到金标会话上。
这样分数才真正反映 cognee 的记忆能力，而不是「它把全文喂进去了」。

复用的配置来自上一轮已验证的 run_cognee.py（同一个OpenAI 兼容端点 LLM + 本地 fastembed + ASCII 存储根）。
"""
import asyncio
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
import envload  # noqa: E402  必须最先 import：设 HF_ENDPOINT / HF_HOME

S = envload.llm_settings()
NAME = "cognee_standalone"
REAL_STORE = Path(r"D:/cognee-store-long")     # 与上一轮分开，别覆盖
DATASET = "xiaoli_long"

if REAL_STORE.exists():
    shutil.rmtree(REAL_STORE, ignore_errors=True)
REAL_STORE.mkdir(parents=True, exist_ok=True)

os环境变量iron["SYSTEM_ROOT_DIRECTORY"] = str(REAL_STORE / "system")
os环境变量iron["DATA_ROOT_DIRECTORY"] = str(REAL_STORE / "data")
os环境变量iron["CACHE_ROOT_DIRECTORY"] = str(REAL_STORE / "cache")
os环境变量iron["COGNEE_LOGS_DIR"] = str(REAL_STORE / "logs")
os环境变量iron["LLM_PROVIDER"] = "custom"
os环境变量iron["LLM_MODEL"] = "openai/" + S["model"]
os环境变量iron["LLM_ENDPOINT"] = S["base_url"]
os环境变量iron["LLM_API_KEY"] = S["api_key"]
os环境变量iron["LLM_TEMPERATURE"] = "0"
os环境变量iron["EMBEDDING_PROVIDER"] = "fastembed"
os环境变量iron["EMBEDDING_MODEL"] = envload.EMBED_MODEL
os环境变量iron["EMBEDDING_DIMENSIONS"] = "512"
os环境变量iron["ENABLE_BACKEND_ACCESS_CONTROL"] = "false"
os环境变量iron["COGNEE_SKIP_CONNECTION_TEST"] = "true"
os环境变量iron["TELEMETRY_DISABLED"] = "true"
os环境变量iron["GRAPH_EXTRACTOR"] = "llm"
os环境变量iron["CACHING"] = "false"
os环境变量iron["AUTO_FEEDBACK"] = "false"

import cognee  # noqa: E402
from cognee.api.v1.search import SearchType  # noqa: E402

import harness as H  # noqa: E402

DATE_RE = re.compile(r"2026-\d{2}-\d{2}")

# 每题对应「金标会话里才有的特征串」——用来判断检索有没有真的命中金标
GOLD_PROBES = {
    "q1": ["小林"],
    "q2": ["问界M9", "问界 M9", "M9"],
    "q3": ["建设路"],
    "q4": ["小葡萄"],
    "q5": ["7月", "07-30"],
    "q6": ["8月18", "08-18", "18号"],
    "q7": ["戒辣", "不吃辣"],
    "q8": ["冰美式"],
    "q9": ["我妈", "你妈", "母亲"],
    "q11": ["设备", "二十万", "20万"],
}

questions = H.load_questions()
corpus = json.loads((BENCH / "data" / "corpus_long.json").read_text(encoding="utf-8"))
gold_ids = [s["session_id"] for s in corpus["sessions"] if not s["session_id"].startswith("f")]
gold_dates = sorted(s["date"] for s in corpus["sessions"] if not s["session_id"].startswith("f"))

_inner = {"calls": 0, "cost_rmb": 0.0, "prompt_tokens": 0, "completion_tokens": 0}


def _account(r):
    u = getattr(r, "usage", None)
    if u is None:
        return
    _inner["calls"] += 1
    _inner["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
    _inner["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
    c = (getattr(u, "model_extra", None) or {}).get("cost_rmb")
    if c is not None:
        _inner["cost_rmb"] += float(c)


try:
    import litellm

    # 必须同时包「异步」入口：cognee 的 cognify 走 acompletion，
    # 只包 completion 会得到 layer_llm_calls=0（实测踩过：本轮成本因此漏测）
    _o_ac = litellm.acompletion
    _o_c = litellm.completion

    async def _acompletion(*a, **kw):
        r = await _o_ac(*a, **kw)
        _account(r)
        return r

    def _completion(*a, **kw):
        r = _o_c(*a, **kw)
        _account(r)
        return r

    litellm.acompletion = _acompletion
    litellm.completion = _completion
except Exception as e:  # noqa: BLE001
    print(f"[{NAME}] litellm 计量包装失败（不影响运行）：{e}")


def _txt(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)


async def _retrieve(q):
    out = []
    for qt in (SearchType.SUMMARIES, SearchType.CHUNKS):
        try:
            res = await cognee.search(q, query_type=qt, only_context=True, top_k=8, datasets=[DATASET])
        except Exception as e:  # noqa: BLE001
            print(f"[{NAME}] 检索 {qt.name} 出错：{type(e).__name__}: {e}")
            continue
        for item in res or []:
            s = _txt(item).strip()
            if s and s not in out:
                out.append(s)
    return out[:8]


async def main():
    n_sess = len(corpus["sessions"])
    print(f"[{NAME}] 语料 = 60 会话版（{n_sess} 个）| LLM={os环境变量iron['LLM_MODEL']} | 答题={H.ANSWER_MODEL} | 判分={H.JUDGE_MODEL}")
    print(f"[{NAME}] 存储根（ASCII）= {REAL_STORE}")

    print(f"[{NAME}] 灌入 {n_sess} 个会话…")
    t0 = time.time()
    for sess in corpus["sessions"]:
        lines = [f"日期: {sess['date']}"]
        for m in sess["messages"]:
            lines.append(f"{'用户' if m['role'] == 'user' else '助手'}: {m['content']}")
        await cognee.add("\n".join(lines), dataset_name=DATASET)
    print(f"[{NAME}] add 全部完成 {time.time() - t0:.1f}s")

    t0 = time.time()
    print(f"[{NAME}] cognify（建图 + 建索引）…")
    await cognee.cognify(datasets=[DATASET])
    cognify_s = time.time() - t0
    print(f"[{NAME}] cognify 完成 {cognify_s:.1f}s | 记忆层内部 LLM 调用 {_inner['calls']} 次 成本 ¥{_inner['cost_rmb']:.5f}")

    mem_texts = []
    try:
        from cognee.infrastructure.databases.graph import get_graph_engine

        ge = await get_graph_engine()
        nodes, edges = await ge.get_graph_data()
        mem_texts = [str(n[1].get("name") or n[1].get("text") or "") for n in nodes if isinstance(n[1], dict)]
        print(f"[{NAME}] 图：{len(nodes)} 节点 / {len(edges)} 边")
    except Exception as e:  # noqa: BLE001
        print(f"[{NAME}] 读图失败（不影响答题）：{type(e).__name__}: {e}")

    per_q = []
    for q in questions:
        recalled = await _retrieve(q["question"])
        blob = "\n".join(recalled)
        dates = sorted(set(DATE_RE.findall(blob)))
        probes = GOLD_PROBES.get(q["id"], [])
        gold_hit = any(p in blob for p in probes) if probes else None
        ans = H.answer(q["question"], recalled)
        j = H.judge(q, ans["content"])
        per_q.append(
            {
                "id": q["id"], "category": q["category"], "question": q["question"],
                "recalled": recalled, "n_recalled": len(recalled),
                "distinct_dates_in_context": dates,
                "n_distinct_dates": len(dates),
                "gold_hit": gold_hit,
                "answer": ans, "judge": j, "score": j["score"],
            }
        )
        print(
            f"  {q['id']:>4} [{q['category']:>18}] score={j['score']} | 上下文 {len(recalled)} 块 "
            f"/ 含 {len(dates)} 个日期 / 金标命中={gold_hit} | {ans['content'][:48].replace(chr(10), ' ')}"
        )

    probed = [x for x in per_q if x["gold_hit"] is not None]
    extras = {
        "corpus_sessions": n_sess,
        "gold_sessions": gold_ids,
        "memories_stored": len(mem_texts),
        "cognify_latency_s": round(cognify_s, 1),
        "layer_llm_calls": _inner["calls"],
        "layer_cost_rmb": round(_inner["cost_rmb"], 5),
        "layer_prompt_tokens": _inner["prompt_tokens"],
        "layer_completion_tokens": _inner["completion_tokens"],
        "answer_cost_rmb": round(sum(x["answer"]["cost_rmb"] for x in per_q), 5),
        "judge_cost_rmb": round(sum(x["judge"].get("judge_cost_rmb", 0) for x in per_q), 5),
        "avg_recalled": round(sum(x["n_recalled"] for x in per_q) / len(per_q), 1),
        "avg_distinct_dates_in_context": round(sum(x["n_distinct_dates"] for x in per_q) / len(per_q), 1),
        "gold_hit_rate": round(sum(1 for x in probed if x["gold_hit"]) / len(probed), 3) if probed else None,
        "answer_prompt_tokens_total": sum(x["answer"]["prompt_tokens"] for x in per_q),
        "embedding_provider": "fastembed/" + envload.EMBED_MODEL,
        "llm_provider": "custom(openai-compatible)@" + S["base_url"],
    }
    summary = H.summarize(NAME, per_q, extras)
    H.save(NAME, {"summary": summary, "per_question": per_q, "memories": mem_texts[:400]})
    print("\n== 汇总 ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
