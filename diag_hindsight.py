"""诊断：复用已灌好的 pg0 实例，看 recall 的打分与排序到底怎么回事。

不改任何东西，只读。用来判断「低分」是抽取问题、排序问题、还是我截断 8 条的问题。
"""
import os
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
os环境变量iron.setdefault("PYTHONIOENCODING", "utf-8")
os环境变量iron.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os环境变量iron.setdefault("HF_HOME", str(BENCH / ".hf"))

from envload import llm_settings  # noqa: E402

S = llm_settings()
MODEL = os环境变量iron.get("BENCH_LLM_MODEL", "gemini-3.5-flash-lite")
os环境变量iron.setdefault("HINDSIGHT_API_LLM_PROVIDER", "openai")
os环境变量iron.setdefault("HINDSIGHT_API_LLM_BASE_URL", S["base_url"])
os环境变量iron.setdefault("HINDSIGHT_API_LLM_API_KEY", S["api_key"])
os环境变量iron.setdefault("HINDSIGHT_API_LLM_MODEL", MODEL)

from hindsight import HindsightClient, HindsightServer  # noqa: E402

server = HindsightServer(
    db_url="pg0",
    llm_provider="openai",
    llm_api_key=S["api_key"],
    llm_model=MODEL,
    llm_base_url=S["base_url"],
    host="127.0.0.1",
    log_level="warning",
)
server.start(timeout=900)
client = HindsightClient(base_url=server.url)
try:
    for q in ["小李的老婆叫什么名字？", "小李现在开的是什么车？", "小李平时爱喝什么？"]:
        for budget in ("mid", "high"):
            rr = client.recall(bank_id="xiaoli", query=q, budget=budget, max_tokens=4096)
            res = list(rr.results)
            print("=" * 90)
            print(f"Q: {q}   budget={budget}   n={len(res)}")
            for i, r in enumerate(res[:12]):
                sc = getattr(r, "scores", None)
                scd = sc.model_dump() if sc is not None and hasattr(sc, "model_dump") else sc
                print(f"  {i:2}. {r.text[:52]!r}")
                print(f"       scores={scd}")
            break  # mid 足够，避免重复太久
finally:
    server.stop(timeout=60)
