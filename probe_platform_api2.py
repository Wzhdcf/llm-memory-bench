"""探针 2：把三件事定死
  ① 列表/等待：哪个端点能按 user_id 列记忆（add 是异步的，必须等）
  ② SDK 的 add 用顶层 user_id 能否走通（SDK 文档中的 filters 传法被服务端拒）
  ③ event_id 有没有状态端点可以轮询
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envload  # noqa: F401
import requests

KEY = os环境变量iron["MEM0_API_KEY"]
BASE = "https://api.mem0.ai"
HDR = {"Authorization": f"Token {KEY}", "Content-Type": "application/json"}
U = "bench_probe_a"


def get(tag, path, **params):
    r = requests.get(f"{BASE}{path}", headers=HDR, params=params, timeout=60)
    print(f"--- GET {path} {params} -> {r.status_code} ---")
    print("   ", r.text[:300].replace("\n", " "))
    return r


print("=========== ① 列表端点 ===========")
get("v1 user_id", "/v1/memories/", user_id=U)
get("v2 user_id", "/v2/memories/", user_id=U)
get("v3 user_id", "/v3/memories/", user_id=U)
get("v1 filters-json", "/v1/memories/", filters=json.dumps({"user_id": U}))
get("sdk式 filters-repr", "/v1/memories/", filters=str({"user_id": U}))

print("\n=========== ③ event 状态端点 ===========")
for path in ["/v1/events/", "/v1/event/", "/v2/events/", "/v1/events/ead825f7-1243-4d7d-b62a-c497b61a212b/"]:
    r = requests.get(f"{BASE}{path}", headers=HDR, timeout=60)
    print(f"--- GET {path} -> {r.status_code} {r.text[:120]}")

print("\n=========== ② SDK add 用顶层 user_id ===========")
from mem0 import MemoryClient

c = MemoryClient(api_key=KEY)
try:
    r = c.add(
        [{"role": "user", "content": "我女朋友叫小林，我们养了一只叫豆豆的猫。"}],
        user_id="bench_probe_sdk",
    )
    print("[SDK add 顶层 user_id] OK:", json.dumps(r, ensure_ascii=False)[:250])
except Exception as e:  # noqa: BLE001
    print(f"[SDK add 顶层 user_id] ❌ {type(e).__name__}: {str(e)[:250]}")

time.sleep(20)
try:
    r = c.search("小林 猫 豆豆", filters={"user_id": "bench_probe_sdk"}, top_k=5)
    hits = r.get("results", r) if isinstance(r, dict) else r
    print(f"[SDK search filters] OK 命中 {len(hits)} 条")
    for h in hits[:5]:
        print("   ·", str(h.get("memory") or h.get("text"))[:100])
except Exception as e:  # noqa: BLE001
    print(f"[SDK search filters] ❌ {type(e).__name__}: {str(e)[:250]}")

try:
    r = c.get_all(filters={"user_id": "bench_probe_sdk"})
    n = len(r.get("results", r)) if isinstance(r, dict) else "?"
    print(f"[SDK get_all filters] OK {n} 条")
except Exception as e:  # noqa: BLE001
    print(f"[SDK get_all filters] ❌ {type(e).__name__}: {str(e)[:250]}")
