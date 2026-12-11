"""直连 Mem0 云 API，确认 v3 的正确契约（SDK 的 filters 传法被服务端拒了）。

用 requests 直连，避免 SDK 的序列化/编码问题；中文 payload 由文件内的 UTF-8 保证。
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envload  # noqa: F401

import requests

KEY = os环境变量iron["MEM0_API_KEY"]
BASE = "https://api.mem0.ai"
HDR = {"Authorization": f"Token {KEY}", "Content-Type": "application/json"}

MSG = [{"role": "user", "content": "我叫小李，在成都做餐饮，开的是理想L9，爱喝冰美式。"}]


def show(tag, r):
    body = r.text
    print(f"--- {tag} -> HTTP {r.status_code} ---")
    print("   ", body[:400].replace("\n", " "))


print("=========== 1) v3 add：三种身份传法 ===========")
for tag, payload in [
    ("A 顶层 user_id", {"messages": MSG, "user_id": "bench_probe_a"}),
    ("B filters.user_id", {"messages": MSG, "filters": {"user_id": "bench_probe_b"}}),
    ("C 顶层 user_id + timestamp", {"messages": MSG, "user_id": "bench_probe_c", "timestamp": 1772361600}),
]:
    try:
        show(tag, requests.post(f"{BASE}/v3/memories/add/", headers=HDR, json=payload, timeout=120))
    except Exception as e:  # noqa: BLE001
        print(f"--- {tag} -> 异常 {type(e).__name__}: {str(e)[:200]}")

print("\n=========== 2) v1 add（老接口，对照） ===========")
try:
    show("v1 add", requests.post(f"{BASE}/v1/memories/", headers=HDR, json={"messages": MSG, "user_id": "bench_probe_v1"}, timeout=120))
except Exception as e:  # noqa: BLE001
    print("v1 异常:", str(e)[:200])

print("\n=========== 3) 检索：v3 search 的两种传法 ===========")
for tag, payload in [
    ("v3 search 顶层 user_id", {"query": "小李开什么车", "user_id": "bench_probe_a", "top_k": 5}),
    ("v3 search filters", {"query": "小李开什么车", "filters": {"user_id": "bench_probe_a"}, "top_k": 5}),
    ("v2 search 顶层", {"query": "小李开什么车", "user_id": "bench_probe_a", "limit": 5}),
]:
    for path in ("/v3/memories/search/", "/v2/memories/search/"):
        try:
            r = requests.post(f"{BASE}{path}", headers=HDR, json=payload, timeout=120)
            show(f"{tag} @ {path}", r)
            if r.status_code == 200:
                break
        except Exception as e:  # noqa: BLE001
            print(f"--- {tag} @ {path} -> 异常 {str(e)[:150]}")
