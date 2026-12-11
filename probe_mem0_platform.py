"""冒烟：mem0 云平台（MemoryClient）能不能用这个 key 跑通，顺带验证几件事：
  ① key 有效、账号/项目信息
  ② 云版 add 是否接受 timestamp（OSS 版明确抛 ValueError "not supported by the OSS Memory SDK"）
  ③ 中文抽取质量：是保留中文还是像 OSS 一样抽成英文
  ④ search 支持 reference_date（查询期时间锚定）
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envload  # noqa: F401  （顺带把 环境变量 加载进 os环境变量iron）
import harness as H

KEY = os环境变量iron.get("MEM0_API_KEY")
if not KEY:
    raise SystemExit("找不到 MEM0_API_KEY（应在 环境变量 里）")
print(f"[key] 前缀 {KEY[:6]}… 长度 {len(KEY)}")

from mem0 import MemoryClient

c = MemoryClient(api_key=KEY)

PROBE_USER = "bench_mem0_platform_probe"
# 中国无夏令时，固定 +08:00（venv 里没装 tzdata，不能用 ZoneInfo）
CST = timezone(timedelta(hours=8))


def ts(date_str):
    return int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=CST).timestamp())


# ① 项目/账号信息
for meth in ("users", "projects"):
    if hasattr(c, meth):
        try:
            print(f"[{meth}]", json.dumps(getattr(c, meth)(), ensure_ascii=False)[:300])
        except Exception as e:  # noqa: BLE001
            print(f"[{meth}] 失败: {type(e).__name__}: {str(e)[:200]}")

corpus = H.load_corpus()
s1, s4 = corpus["sessions"][0], corpus["sessions"][3]

# 清掉上一次冒烟（幂等）
try:
    c.delete_all(filters={"user_id": PROBE_USER})
    print("[cleanup] 旧 probe 数据已清")
except Exception as e:  # noqa: BLE001
    print("[cleanup] 跳过:", str(e)[:120])

# ② 带 timestamp 的 add
msgs = [{"role": m["role"], "content": m["content"]} for m in s1["messages"]]
try:
    r = c.add(msgs, filters={"user_id": PROBE_USER}, timestamp=ts(s1["date"]), metadata={"session": "s1", "date": s1["date"]})
    print(f"[add s1 + timestamp] OK 返回 {len(r.get('results', r) if isinstance(r, dict) else r)} 条")
    got = r.get("results", []) if isinstance(r, dict) else r
    for x in got[:5]:
        print("   ·", str(x.get("memory") or x.get("text"))[:110])
except Exception as e:  # noqa: BLE001
    print(f"[add + timestamp] ❌ {type(e).__name__}: {str(e)[:300]}")

# 再加一个更晚的会话（测时间/更新是否被正确处理）
msgs4 = [{"role": m["role"], "content": m["content"]} for m in s4["messages"]]
try:
    c.add(msgs4, filters={"user_id": PROBE_USER}, timestamp=ts(s4["date"]), metadata={"date": s4["date"]})
    print("[add s4 + timestamp] OK")
except Exception as e:  # noqa: BLE001
    print(f"[add s4] ❌ {type(e).__name__}: {str(e)[:200]}")

# ④ 检索（带/不带 reference_date 各一次）
for q in ["小李现在开的是什么车？", "小李是哪个月搬到重庆的？"]:
    for extra in ({}, {"reference_date": "2026-10-01"}):
        try:
            r = c.search(q, filters={"user_id": PROBE_USER}, top_k=5, **extra)
            hits = r.get("results", r) if isinstance(r, dict) else r
            tag = "带reference_date" if extra else "不带"
            print(f"[search {tag}] {q} → {len(hits)} 条")
            for h in hits[:3]:
                print("   ·", str(h.get("memory") or h.get("text"))[:110])
        except Exception as e:  # noqa: BLE001
            print(f"[search {tag}] ❌ {type(e).__name__}: {str(e)[:200]}")
