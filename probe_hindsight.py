"""Hindsight 冒烟探针：只验证「内嵌 pg0 起得来 + OpenAI 兼容端点 LLM 通 + retain/recall 通」。

跑通这个再跑 run_hindsight.py，避免把 30 分钟的下载/迁移失败浪费在全量 run 上。
"""
import os
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))

os环境变量iron.setdefault("PYTHONIOENCODING", "utf-8")
# HF 直连 SSL 断流，统一走镜像（必须在 transformers/huggingface_hub 之前生效）
os环境变量iron.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os环境变量iron.setdefault("HF_HOME", str(BENCH / ".hf"))

from envload import llm_settings  # noqa: E402

S = llm_settings()
MODEL = os环境变量iron.get("BENCH_LLM_MODEL", "gemini-3.5-flash-lite")

os环境变量iron.setdefault("HINDSIGHT_API_LLM_PROVIDER", "openai")
os环境变量iron.setdefault("HINDSIGHT_API_LLM_BASE_URL", S["base_url"])
os环境变量iron.setdefault("HINDSIGHT_API_LLM_API_KEY", S["api_key"])
os环境变量iron.setdefault("HINDSIGHT_API_LLM_MODEL", MODEL)
os环境变量iron.setdefault("HINDSIGHT_API_LLM_MAX_CONCURRENT", "4")
os环境变量iron.setdefault("HINDSIGHT_API_LLM_TIMEOUT", "300")
os环境变量iron.setdefault("HINDSIGHT_API_LLM_CONNECT_TIMEOUT", "30")

from hindsight import HindsightClient, HindsightServer  # noqa: E402
from pg0 import Pg0  # noqa: E402

INSTANCE = "hindsight"
print(f"[probe] LLM model={MODEL} base_url={S['base_url']}", flush=True)

# 干净起步：丢掉上次的 pg0 实例（installation/ 保留，不用重新解包）
try:
    Pg0(name=INSTANCE).drop(force=True)
    print("[probe] dropped previous pg0 instance", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"[probe] drop skipped: {type(e).__name__}: {e}", flush=True)

server = HindsightServer(
    db_url="pg0",
    llm_provider="openai",
    llm_api_key=S["api_key"],
    llm_model=MODEL,
    llm_base_url=S["base_url"],
    host="127.0.0.1",
    log_level="info",
)
print("[probe] starting server (downloads BGE + cross-encoder on first run)…", flush=True)
server.start(timeout=900)
print(f"[probe] server up at {server.url}", flush=True)

client = HindsightClient(base_url=server.url)
try:
    r = client.retain(bank_id="probe-bank", content="小李开的是理想L9，2026年5月换成了问界M9。")
    print(f"[probe] retain -> {r}", flush=True)
    rr = client.recall(bank_id="probe-bank", query="小李开什么车？")
    print(f"[probe] recall -> {len(rr.results)} hits", flush=True)
    for x in rr.results:
        print(f"    · [{x.type}] {x.text}", flush=True)
finally:
    server.stop(timeout=30)
    print("[probe] server stopped", flush=True)
