"""被测系统 3：Hindsight（hindsight-all 内嵌 pg0 / 官方 Bare Metal(pip) 路线）

环境事实（已实测，别再踩）：
  · 本机 Windows 无 Docker → 只能走官方「Bare Metal (pip)」+「Embedded DB (pg0)」。
  · HindsightServer 是「进程内后台线程 + uvicorn」，不是子进程；db_url="pg0" 即内嵌 PG。
  · pg0 数据根目录固定 %USERPROFILE%\\.pg0，实测不认 HOME/USERPROFILE（走 Windows
    SHGetKnownFolderPath）。因此本目录预先建了目录联接：
        C:\\Users\\<user>\\.pg0  ==>  .stores/hindsight/pg0
    保证数据库与 PG 安装文件都落在 D 盘，不污染家目录。
  · pg0 的 installation/ 只需解包一次；每次 run 只 drop 掉实例、重灌数据，保证可复现。
  · OpenAI 兼容端点网关没有 /v1/embeddings → 嵌入只能用 Hindsight 自带本地 BGE
    （默认 BAAI/bge-small-en-v1.5），与另外两家不同 → 必须写进 fairness_caveats。
  · HF 直连 SSL 断流 → 统一 hf-mirror（envload 里已 setdefault）。

统一口径（harness 说了算，不自己另写提示词/判分）：
  记忆层内部 LLM = OpenAI 兼容端点 OpenAI 兼容端点 + gemini-3.5-flash-lite
  答题 LLM = gemini-3.5-flash-lite ；判分 LLM = gpt-5.4-mini
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))

# ---- 环境必须在 import 任何 HF 相关库之前设好 ----
os环境变量iron.setdefault("PYTHONIOENCODING", "utf-8")
os环境变量iron.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os环境变量iron.setdefault("HF_HOME", str(BENCH / ".hf"))

from envload import BENCH_ROOT, llm_settings  # noqa: E402

import harness as H  # noqa: E402

NAME = os环境变量iron.get("HINDSIGHT_RUN_NAME", "hindsight")
STORE = BENCH_ROOT / ".stores" / NAME
LOGS = BENCH_ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
USER = os环境变量iron.get("HINDSIGHT_BANK", "xiaoli")
PG0_INSTANCE = "hindsight"

# 备用配置（HINDSIGHT_ALT_MODELS=1）：把 Hindsight 自带的两个本地模型换成
# 「与本赛道统一口径同款」的中文模型，用来把「排序崩了」到底是不是
# 「英文模型 + 中文语料」造成的给分离出来。
EMBED_MODEL_LOCAL = os环境变量iron.get("HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL_LOCAL = os环境变量iron.get("HINDSIGHT_API_RERANKER_LOCAL_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
if os环境变量iron.get("HINDSIGHT_ALT_MODELS") == "1":
    os环境变量iron.setdefault("HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL", "BAAI/bge-small-zh-v1.5")
    os环境变量iron.setdefault("HINDSIGHT_API_RERANKER_LOCAL_MODEL", "BAAI/bge-reranker-base")
    EMBED_MODEL_LOCAL = os环境变量iron["HINDSIGHT_API_EMBEDDINGS_LOCAL_MODEL"]
    RERANK_MODEL_LOCAL = os环境变量iron["HINDSIGHT_API_RERANKER_LOCAL_MODEL"]

S = llm_settings()
MODEL = H.MODEL  # = BENCH_LLM_MODEL（环境变量）

# ---- Hindsight 内部 LLM 配置（Server 参数 + 环境变量双保险）----
os环境变量iron.setdefault("HINDSIGHT_API_LLM_PROVIDER", "openai")
os环境变量iron.setdefault("HINDSIGHT_API_LLM_BASE_URL", S["base_url"])
os环境变量iron.setdefault("HINDSIGHT_API_LLM_API_KEY", S["api_key"])
os环境变量iron.setdefault("HINDSIGHT_API_LLM_MODEL", MODEL)
os环境变量iron.setdefault("HINDSIGHT_API_LLM_MAX_CONCURRENT", "4")
os环境变量iron.setdefault("HINDSIGHT_API_LLM_TIMEOUT", "300")
os环境变量iron.setdefault("HINDSIGHT_API_LLM_CONNECT_TIMEOUT", "30")
# 中文语料：让抽取/整合产物也用中文，别被默认英文带偏
os环境变量iron.setdefault("HINDSIGHT_API_LLM_OUTPUT_LANGUAGE", "Chinese")

# ---- 日志 ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOGS / f"{NAME}.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(NAME)

# ---- 记账：把记忆层内部的每一次 LLM 调用量出来（默认不可观测）----
INNER = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_rmb": 0.0, "errors": 0}


def _instrument_openai():
    """Hindsight 的 openai 兼容 provider 用 AsyncOpenAI(...).chat.completions.create。"""
    import openai
    from openai.resources.chat.completions import AsyncCompletions

    orig = AsyncCompletions.create
    if getattr(orig, "_bench_wrapped", False):
        return

    async def counting(self, *a, **kw):
        if kw.get("stream"):
            r = await orig(self, *a, **kw)
            INNER["calls"] += 1
            return r
        r = await orig(self, *a, **kw)
        INNER["calls"] += 1
        u = getattr(r, "usage", None)
        if u:
            INNER["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
            INNER["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
        INNER["cost_rmb"] += H._cost(r)
        return r

    counting._bench_wrapped = True
    AsyncCompletions.create = counting


_instrument_openai()

from hindsight import HindsightClient, HindsightServer  # noqa: E402
from pg0 import Pg0  # noqa: E402

corpus = H.load_corpus()
questions = H.load_questions()

log.info("[%s] 记忆层 LLM = %s | 答题 LLM = %s | 判分 LLM = %s", NAME, MODEL, H.ANSWER_MODEL, H.JUDGE_MODEL)
log.info("[%s] store=%s  pg0 实例=%s", NAME, STORE, PG0_INSTANCE)

# 干净起步：丢掉上次的实例（保留 installation/，不重新解包 PG）
# ⚠️ 实测教训：这一步会把上一轮的记忆库整个删掉（含 bank）——就是它让我第一次
#    带 HINDSIGHT_SKIP_INGEST 的对照跑拿到 0 条记忆（131 题全答「没有相关信息」）。
#    所以只在真的要重新灌入时才 drop。
if os环境变量iron.get("HINDSIGHT_SKIP_INGEST"):
    log.info("[%s] HINDSIGHT_SKIP_INGEST 已设 → 不 drop 实例，保留已有记忆库", NAME)
else:
    try:
        Pg0(name=PG0_INSTANCE).drop(force=True)
        log.info("[%s] dropped previous pg0 instance", NAME)
    except Exception as e:  # noqa: BLE001
        log.info("[%s] pg0 drop skipped: %s: %s", NAME, type(e).__name__, e)

server = HindsightServer(
    db_url="pg0",
    llm_provider="openai",
    llm_api_key=S["api_key"],
    llm_model=MODEL,
    llm_base_url=S["base_url"],
    host="127.0.0.1",
    log_level="info",
)
log.info("[%s] starting embedded Hindsight (pg0 + 本地 BGE/reranker)…", NAME)
server.start(timeout=1200)
log.info("[%s] server up at %s", NAME, server.url)
client = HindsightClient(base_url=server.url)

try:
    # ---------------------------------------------------------- retain
    if os环境变量iron.get("HINDSIGHT_SKIP_INGEST"):
        log.info("[%s] HINDSIGHT_SKIP_INGEST 已设 → 跳过灌入，复用 bank=%s 里已有的记忆", NAME, USER)
        retain_latency = 0.0
        retained = 0
    else:
        log.info("[%s] 开始灌入 %d 个会话…", NAME, len(corpus["sessions"]))
        retain_latency = 0.0
        retained = 0
        for sess in corpus["sessions"]:
            lines = [f"--- {sess['date']} 会话 ---"]
            for msg in sess["messages"]:
                who = "用户" if msg["role"] == "user" else "助手"
                lines.append(f"{who}：{msg['content']}")
            transcript = "\n".join(lines)
            t0 = time.time()
            try:
                res = client.retain(
                    bank_id=USER,
                    content=transcript,
                    timestamp=sess["date"],
                    document_id=sess["session_id"],
                    context=f"{sess['date']} 会话 {sess['session_id']}",
                )
                ok = getattr(res, "success", None)
                cnt = getattr(res, "items_count", None) or getattr(res, "items_retained", None) or 0
                retained += int(cnt or 0)
                dt = time.time() - t0
                retain_latency += dt
                log.info("  %s (%s) ok=%s items=%s %.1fs", sess["session_id"], sess["date"], ok, cnt, dt)
            except Exception as e:  # noqa: BLE001
                dt = time.time() - t0
                retain_latency += dt
                log.error("  %s retain FAILED after %.1fs: %s: %s", sess["session_id"], dt, type(e).__name__, e)

    # 库里到底存了多少条
    mem_texts = []
    try:
        listed = client.memories.list(bank_id=USER, limit=500)
        items = (
            getattr(listed, "memories", None)
            or getattr(listed, "items", None)
            or getattr(listed, "results", None)
            or []
        )
        for m in items:
            t = getattr(m, "text", None) or getattr(m, "content", None) or getattr(m, "summary", None)
            if t:
                mem_texts.append(str(t))
    except Exception as e:  # noqa: BLE001
        log.warning("[%s] memories.list failed: %s: %s", NAME, type(e).__name__, e)

    log.info("[%s] 记忆库共 %d 条（retain 累计返回 %d）", NAME, len(mem_texts), retained)
    log.info("[%s] 记忆层内部 LLM 调用 %d 次，成本 ¥%.5f", NAME, INNER["calls"], INNER["cost_rmb"])

    # ---------------------------------------------------------- 答题 + 判分
    TOP_N = int(os环境变量iron.get("HINDSIGHT_TOP_N", "8"))          # 喂给答题模型几条
    BUDGET = os环境变量iron.get("HINDSIGHT_BUDGET", "mid")           # recall 预算档
    log.info("[%s] 注入口径：top_n=%d budget=%s", NAME, TOP_N, BUDGET)
    per_q = []
    for q in questions:
        try:
            rr = client.recall(bank_id=USER, query=q["question"], budget=BUDGET, max_tokens=4096)
            hits = list(getattr(rr, "results", []) or [])
            recalled = [str(getattr(h, "text", "") or "") for h in hits][:TOP_N]
        except Exception as e:  # noqa: BLE001
            log.error("  %s recall FAILED: %s: %s", q["id"], type(e).__name__, e)
            recalled = []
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
        log.info(
            "  %-4s [%18s] score=%s | %s",
            q["id"],
            q["category"],
            j["score"],
            ans["content"][:70].replace("\n", " "),
        )

    extras = {
        "memories_stored": len(mem_texts),
        "retain_latency_total": round(retain_latency, 1),
        "layer_llm_calls": INNER["calls"],
        "layer_cost_rmb": round(INNER["cost_rmb"], 5),
        "layer_prompt_tokens": INNER["prompt_tokens"],
        "layer_completion_tokens": INNER["completion_tokens"],
        "answer_cost_rmb": round(sum(x["answer"]["cost_rmb"] for x in per_q), 5),
        "judge_cost_rmb": round(sum(x["judge"].get("judge_cost_rmb", 0) for x in per_q), 5),
        "avg_recalled": round(sum(x["n_recalled"] for x in per_q) / len(per_q), 1) if per_q else 0,
        "answer_prompt_tokens_total": sum(x["answer"]["prompt_tokens"] for x in per_q),
        "embedding_model": f"{EMBED_MODEL_LOCAL} (Hindsight 内置 local)",
        "reranker_model": f"{RERANK_MODEL_LOCAL} (Hindsight 内置 local)",
        "server_url": server.url,
        "pg0_data_root": "C:/Users/<user>/.pg0（junction，实测后已用 rmdir 撤销）-> <bench>/.stores/hindsight/pg0",
    }
    summary = H.summarize(NAME, per_q, extras)
    p = H.save(NAME, {"summary": summary, "per_question": per_q, "memories": mem_texts})
    log.info("[%s] saved -> %s", NAME, p)
    print("\n== 汇总 ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
finally:
    try:
        server.stop(timeout=60)
        log.info("[%s] server stopped", NAME)
    except Exception as e:  # noqa: BLE001
        log.warning("[%s] stop failed: %s", NAME, e)
