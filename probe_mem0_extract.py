"""选型探针：mem0 真实抽取环节在各模型下的成败 + 顺带修好取数与计费口径。"""
import inspect
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness as H
from envload import BENCH_ROOT, EMBED_MODEL, llm_settings

S = llm_settings()

MODELS = [
    "gemini-3.5-flash-lite",
    "claude-haiku-4-5",
    "gpt-5.4-nano",
    "gpt-5.4-mini",
    "glm-5.3-flash",
    "deepseek-v4.1-flash",
]

# 先确认 2.2.1 的 API 形状，别照着旧文档猜
from mem0 import Memory

print("== API 签名 ==")
for fn in ("add", "search", "get_all", "get_all_users" if hasattr(Memory, "get_all_users") else "get_all"):
    if hasattr(Memory, fn):
        try:
            print(f"  {fn}{inspect.signature(getattr(Memory, fn))}")
        except Exception as e:  # noqa: BLE001
            print(f"  {fn} 签名读取失败 {e}")

corpus = H.load_corpus()
s1 = corpus["sessions"][0]
msgs = [{"role": x["role"], "content": x["content"]} for x in s1["messages"]]

print("\n== 抽取环节各模型表现（会话 s1，9 条消息）==")
print(f"{'model':<24}{'抽出条数':<10}{'耗时':<9}备注")
for mdl in MODELS:
    store = BENCH_ROOT / ".stores" / f"probe_{mdl.replace('.', '_')}"
    if store.exists():
        shutil.rmtree(store)
    store.mkdir(parents=True, exist_ok=True)
    cfg = {
        "llm": {
            "provider": "deepseek",
            "config": {
                "model": mdl,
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
                "path": str(store / "qdrant"),
                "collection_name": "bench",
                "embedding_model_dims": 512,
            },
        },
        "history_db_path": str(store / "history.db"),
    }
    try:
        m = Memory.from_config(cfg)
        t0 = time.time()
        res = m.add(msgs, user_id="probe", metadata={"session": "s1"})
        dt = time.time() - t0
        got = res.get("results", []) if isinstance(res, dict) else res
        n = len(got)
        note = ""
        try:
            allm = m.get_all(filters={"user_id": "probe"})
            note = f"get_all={len(allm.get('results', []))}"
        except Exception as e:  # noqa: BLE001
            note = f"get_all err {str(e)[:40]}"
        print(f"{mdl:<24}{n:<10}{f'{dt:.1f}s':<9}{note}")
        for r in got[:3]:
            if isinstance(r, dict):
                print("      ·", str(r.get("memory") or r.get("text"))[:90])
    except Exception as e:  # noqa: BLE001
        print(f"{mdl:<24}{'FAIL':<10}{'-':<9}{type(e).__name__}: {str(e)[:80]}")
