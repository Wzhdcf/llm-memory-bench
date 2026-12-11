"""被测系统 2：cognee（库模式 / 进程内嵌入；本地 fastembed + OpenAI 兼容端点 custom LLM）

实测踩到的坑（都在这里处理）：
  ① Windows 上 ladybug/Kuzu 原生图库【无法打开含中文的路径】——
     `RuntimeError: IO exception: Cannot open file ... Error 3` /
     `No mapping for the Unicode character exists in the target multi-byte code page`。
     bench 目录含中文（AI工作区/代码项目），所以所有存储根目录必须落在纯 ASCII 路径。
     做法：真实存储放 D:/cognee-store（纯 ASCII），并在
     <bench>/.stores/cognee 建一个指向它的符号链接，两边都能访问。
  ② cognee 的 ensure_absolute_path() 会 Path.resolve()，会把 ASCII 符号链接解析回中文真路径；
     所以真正给 ladybug 的路径（SYSTEM_ROOT_DIRECTORY）必须是 ASCII 真目录本身。
  ③ 迁移：首次 add() 会自动跑 alembic + 图/向量迁移；图库路径不可用时直接
     `MigrationError: Write aborted: database migration failed for the global database`。
  ④ 会话缓存会把同一 session 的历史问答拼进检索上下文 → 基准测试要 CACHING=false。
  ⑤ 抽取必须走 LLM（GRAPH_EXTRACTOR=llm）才与 mem0 口径一致（GLiNER 是无 LLM 的 demo 路径）。
  ⑥ HF 直连 SSL 断流 → 统 hf-mirror（envload 已设，必须在 import 任何 HF 库之前 import）。
"""
import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent   # 位置无关：脚本搬到哪都能跑，别再硬编码绝对路径
sys.path.insert(0, str(BENCH))
import envload  # MUST precede cognee import: sets HF_ENDPOINT / HF_HOME

S = envload.llm_settings()

NAME = os环境变量iron.get("COGNEE_RUN_NAME", "cognee")
REAL_STORE = Path(r"D:/cognee-store")           # 纯 ASCII 真实存储根（ladybug 要求）
LINK_STORE = BENCH / ".stores" / NAME           # 可见路径（含中文父目录，符号链接）
DATASET = "xiaoli"

# ---- 真实存储：ASCII，干净重建（等量注入对照时要复用，用 COGNEE_SKIP_INGEST 跳过清空）
if not os环境变量iron.get("COGNEE_SKIP_INGEST"):
    if REAL_STORE.exists():
        shutil.rmtree(REAL_STORE, ignore_errors=True)
REAL_STORE.mkdir(parents=True, exist_ok=True)

# ---- .stores/cognee -> D:/cognee-store（便于按任务约定的位置查看产物）
if LINK_STORE.is_symlink():
    LINK_STORE.unlink()
elif LINK_STORE.exists():
    shutil.rmtree(LINK_STORE, ignore_errors=True)
LINK_STORE.parent.mkdir(parents=True, exist_ok=True)
try:
    os.symlink(str(REAL_STORE), str(LINK_STORE), target_is_directory=True)
except OSError as e:  # 符号链接失败不影响正确性，只是没了这个便捷入口
    print(f"[{NAME}] 注意：.stores/{NAME} 符号链接创建失败（不影响运行）：{e}")

os环境变量iron["SYSTEM_ROOT_DIRECTORY"] = str(REAL_STORE / "system")
os环境变量iron["DATA_ROOT_DIRECTORY"] = str(REAL_STORE / "data")
os环境变量iron["CACHE_ROOT_DIRECTORY"] = str(REAL_STORE / "cache")
os环境变量iron["COGNEE_LOGS_DIR"] = str(REAL_STORE / "logs")

# ---- LLM：OpenAI 兼容端点（OpenAI 兼容），cognee 的 custom provider
os环境变量iron["LLM_PROVIDER"] = "custom"
os环境变量iron["LLM_MODEL"] = "openai/" + S["model"]
os环境变量iron["LLM_ENDPOINT"] = S["base_url"]
os环境变量iron["LLM_API_KEY"] = S["api_key"]
os环境变量iron["LLM_TEMPERATURE"] = "0"

# ---- 嵌入：本地 fastembed，统一 bge-small-zh-v1.5（512 维）
os环境变量iron["EMBEDDING_PROVIDER"] = "fastembed"
os环境变量iron["EMBEDDING_MODEL"] = envload.EMBED_MODEL
os环境变量iron["EMBEDDING_DIMENSIONS"] = "512"

os环境变量iron["ENABLE_BACKEND_ACCESS_CONTROL"] = "false"
os环境变量iron["COGNEE_SKIP_CONNECTION_TEST"] = "true"
os环境变量iron["TELEMETRY_DISABLED"] = "true"
os环境变量iron["GRAPH_EXTRACTOR"] = "llm"     # 与 mem0 口径一致：抽取走 LLM
os环境变量iron["CACHING"] = "false"           # 避免历史问答污染单题检索
os环境变量iron["AUTO_FEEDBACK"] = "false"

import cognee
from cognee.api.v1.search import SearchType

import harness as H

print(f"[{NAME}] 记忆层 LLM = {os环境变量iron['LLM_MODEL']} (custom@{S['base_url']}) | 答题 {H.ANSWER_MODEL} | 判分 {H.JUDGE_MODEL}")
print(f"[{NAME}] 真实存储根 = {REAL_STORE}  (ASCII)  |  可见路径 = {LINK_STORE}")

# ---- 计量：包一层 litellm，把记忆层内部的 LLM 调用量出来（cognee 默认不可见）
_inner = {"calls": 0, "cost_rmb": 0.0, "prompt_tokens": 0, "completion_tokens": 0}


def _account(resp):
    try:
        u = getattr(resp, "usage", None)
        if u is None:
            return
        _inner["calls"] += 1
        pt = getattr(u, "prompt_tokens", 0) or 0
        ct = getattr(u, "completion_tokens", 0) or 0
        _inner["prompt_tokens"] += pt
        _inner["completion_tokens"] += ct
        for src in (getattr(u, "model_extra", None) or {}):
            pass
        me = getattr(u, "model_extra", None) or {}
        c = me.get("cost_rmb")
        if c is None:
            c = getattr(u, "cost_rmb", None)
        if c is not None:
            _inner["cost_rmb"] += float(c)
    except Exception:  # noqa: BLE001
        pass


try:
    import litellm

    _orig_acompletion = litellm.acompletion
    _orig_completion = litellm.completion

    async def _acompletion(*a, **kw):
        r = await _orig_acompletion(*a, **kw)
        _account(r)
        return r

    def _completion(*a, **kw):
        r = _orig_completion(*a, **kw)
        _account(r)
        return r

    litellm.acompletion = _acompletion
    litellm.completion = _completion
except Exception as e:  # noqa: BLE001
    print(f"[{NAME}] litellm 计量包装失败（不影响运行）：{e}")

corpus = H.load_corpus()
questions = H.load_questions()


def _txt(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)


async def _retrieve(q):
    """取回记忆：cognee 的「抽取记忆」(chunk summaries) + 原始相关分块，去重后取 ~8 条。

    COGNEE_INJECT_CHARS：注入字符预算（等量注入对照用）。不设=不限（原口径）。
    """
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
    out = out[:8]

    budget = int(os环境变量iron.get("COGNEE_INJECT_CHARS", "0") or 0)
    if budget > 0:
        kept, used = [], 0
        for blk in out:
            room = budget - used
            if room <= 0:
                break
            if len(blk) <= room:
                kept.append(blk)
                used += len(blk)
            else:
                kept.append(blk[:room])      # 单块超预算 → 硬截
                used += room
                break
        out = kept
    return out


async def main():
    if os环境变量iron.get("COGNEE_SKIP_INGEST"):
        print(f"[{NAME}] COGNEE_SKIP_INGEST 已设 → 跳过 add/cognify，复用已有存储")
        extract_latency = 0.0
    else:
        print(f"[{NAME}] 开始灌入 {len(corpus['sessions'])} 个会话…")
        extract_latency = 0.0
        for sess in corpus["sessions"]:
            lines = [f"日期: {sess['date']}"]
            for m in sess["messages"]:
                who = "用户" if m["role"] == "user" else "助手"
                lines.append(f"{who}: {m['content']}")
            text = "\n".join(lines)
            t0 = time.time()
            await cognee.add(text, dataset_name=DATASET)
            dt = time.time() - t0
            extract_latency += dt
            print(f"  {sess['session_id']} ({sess['date']}) add 完成 {dt:.1f}s")

        print(f"[{NAME}] cognify（建图 + 建索引）…")
        t0 = time.time()
        await cognee.cognify(datasets=[DATASET])
        extract_latency += time.time() - t0
        print(f"[{NAME}] cognify 完成，累计 {extract_latency:.1f}s")

    # ---- 抽出图节点/边文本
    mem_texts = []
    try:
        from cognee.infrastructure.databases.graph import get_graph_engine

        ge = await get_graph_engine()
        nodes, edges = await ge.get_graph_data()
        for n in nodes:
            props = n[1] if isinstance(n, (list, tuple)) and len(n) > 1 else n
            if isinstance(props, dict):
                name = props.get("name") or props.get("text") or props.get("description") or ""
                typ = props.get("type") or ""
                if str(name).strip():
                    mem_texts.append(f"{typ}: {str(name).strip()}")
        for e in edges:
            if isinstance(e, (list, tuple)) and len(e) >= 3:
                a_id, b_id, rel = e[0], e[1], e[2]
            elif isinstance(e, dict):
                a_id, b_id, rel = e.get("source_node_id"), e.get("target_node_id"), e.get("relationship_name")
            else:
                continue
            mem_texts.append(f"{a_id} --{rel}--> {b_id}")
        print(f"[{NAME}] 图：{len(nodes)} 节点 / {len(edges)} 边")
    except Exception as e:  # noqa: BLE001
        print(f"[{NAME}] 读取图数据出错：{type(e).__name__}: {e}")

    print(f"[{NAME}] 记忆库共 {len(mem_texts)} 条文本（图节点+边）")
    print(f"[{NAME}] 记忆层内部 LLM 调用 {_inner['calls']} 次，成本 ¥{_inner['cost_rmb']:.5f}")

    # ------------------------------------------------------------------ 答题
    per_q = []
    for q in questions:
        recalled = await _retrieve(q["question"])
        ans = H.answer(q["question"], recalled)
        j = H.grade(q, ans["content"])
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
        print(f"  {q['id']:>4} [{q['category']:>18}] score={j['score']} n_rec={len(recalled)} | {ans['content'][:70].replace(chr(10), ' ')}")

    extras = {
        "memories_stored": len(mem_texts),
        "extract_latency_total": round(extract_latency, 1),
        "layer_llm_calls": _inner["calls"],
        "layer_cost_rmb": round(_inner["cost_rmb"], 5),
        "layer_prompt_tokens": _inner["prompt_tokens"],
        "layer_completion_tokens": _inner["completion_tokens"],
        "answer_cost_rmb": round(sum(x["answer"]["cost_rmb"] for x in per_q), 5),
        "judge_cost_rmb": round(sum(x["judge"].get("judge_cost_rmb", 0) for x in per_q), 5),
        "avg_recalled": round(sum(x["n_recalled"] for x in per_q) / len(per_q), 1),
        "answer_prompt_tokens_total": sum(x["answer"]["prompt_tokens"] for x in per_q),
        "embedding_model": envload.EMBED_MODEL,
        "embedding_provider": "fastembed",
        "llm_provider": "custom(openai-compatible)",
        "graph_extractor": "llm",
        "storage_root_ascii": str(REAL_STORE),
        "storage_root_visible": str(LINK_STORE),
    }
    summary = H.summarize(NAME, per_q, extras)
    H.save(NAME, {"summary": summary, "per_question": per_q, "memories": mem_texts})
    print("\n== 汇总 ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


asyncio.run(main())
