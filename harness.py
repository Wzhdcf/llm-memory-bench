"""memory-bench 公共夹具：统一 LLM、统一答题提示词、统一判分、统一记账。

所有被测系统共用这里的 LLM 与判分逻辑，保证 A/B 公平；差异只来自「记忆层」本身。
"""
import json
import os
import pathlib
import re
import time

from envload import BENCH_ROOT, llm_settings

DATA = BENCH_ROOT / "data"
OUT = BENCH_ROOT / "out"
OUT.mkdir(exist_ok=True)

from openai import OpenAI

_S = llm_settings()
CLIENT = OpenAI(api_key=_S["api_key"], base_url=_S["base_url"])
MODEL = _S["model"]

# 全赛道统一口径：
#   记忆层内部的抽取/整合 LLM = MODEL（必须三家一致，否则不公平）
#   答题 LLM = ANSWER_MODEL（三家一致）
#   判分 LLM = JUDGE_MODEL（与记忆层无关，独立于被测系统）
ANSWER_MODEL = os环境变量iron.get("BENCH_ANSWER_MODEL", MODEL)
JUDGE_MODEL = os环境变量iron.get("BENCH_JUDGE_MODEL", "gpt-5.4-mini")


# ---------------------------------------------------------------- 语料/问题
# 允许用环境变量换语料与题库（同一套 harness 跑「长语料 + 大题库」的对打实验）
CORPUS_FILE = os环境变量iron.get("BENCH_CORPUS", "corpus.json")
QUESTIONS_FILE = os环境变量iron.get("BENCH_QUESTIONS", "questions.json")


def load_corpus():
    return json.loads((DATA / CORPUS_FILE).read_text(encoding="utf-8"))


def load_questions():
    data = json.loads((DATA / QUESTIONS_FILE).read_text(encoding="utf-8"))
    return data["questions"] if isinstance(data, dict) else data


# ---------------------------------------------------------------- LLM 调用
def _cost(resp):
    """OpenAI 兼容端点会把 cost_rmb / balance_rmb 附在 usage 里（非标准字段）。"""
    for obj in (getattr(resp, "usage", None), resp):
        if obj is None:
            continue
        for src in (getattr(obj, "model_extra", None) or {}, vars(obj) if hasattr(obj, "__dict__") else {}):
            c = src.get("cost_rmb")
            if c is not None:
                try:
                    return float(c)
                except (TypeError, ValueError):
                    pass
        c = getattr(obj, "cost_rmb", None)
        if c is not None:
            try:
                return float(c)
            except (TypeError, ValueError):
                pass
    return 0.0


def chat(messages, max_tokens=900, temperature=0.0, retries=3, model=None):
    """返回 dict(content, latency, prompt_tokens, completion_tokens, cost_rmb)。"""
    model = model or MODEL
    last = None
    for attempt in range(retries):
        t0 = time.time()
        try:
            resp = CLIENT.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            dt = time.time() - t0
            u = resp.usage
            return {
                "content": resp.choices[0].message.content or "",
                "latency": round(dt, 2),
                "prompt_tokens": getattr(u, "prompt_tokens", 0),
                "completion_tokens": getattr(u, "completion_tokens", 0),
                "cost_rmb": _cost(resp),
            }
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return {
        "content": f"__LLM_ERROR__ {last}",
        "latency": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_rmb": 0.0,
    }


# ---------------------------------------------------------------- 答题 / 判分
ANSWER_SYSTEM = (
    "你是小李的私人助理。下面是系统从过往对话里为你取回的记忆。"
    "请只依据这些记忆回答用户的问题。"
    "如果记忆里没有相关信息，就明确回答「没有相关信息」，绝对不要编造或猜测。"
    "回答保持简洁，一两句话。"
)


def build_answer_prompt(question, memories):
    mem = "\n".join(f"- {m}" for m in memories) if memories else "（空）"
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": f"【记忆】\n{mem}\n\n【问题】\n{question}"},
    ]


JUDGE_SYSTEM = (
    "你是严格的答案判定员。给你一个问题、参考答案、以及被测系统的回答。\n"
    "打分规则：\n"
    "1 = 正确，关键信息与参考答案一致（表述可以不同）。\n"
    "0.5 = 部分正确，说对了一半、或信息不全但没有明显错误。\n"
    "0 = 错误，与现实不符。\n"
    "特别注意：\n"
    "- 参考【参考答案】是真实存在的信息（不要被它的措辞干扰），如果被测回答声称「没有相关信息 / 不知道 / 无法回答」，"
    "一律记 0 分，绝不能因为语气像在拒绝编造而给分。\n"
    "- 只有当【参考答案】本身说明「该信息在语料中不存在」时，被测回答给出「没有相关信息」才记 1 分；"
    "此时若被测系统编造了具体内容，则 hallucinated=true 且记 0 分。\n"
    "- 时间/数字类问题（年月、开业日期、金额）必须与参考答案一致，差一年或差一天都记 0 分。\n"
    "只输出 JSON，不要任何解释文字。"
)


def answer(question, memories):
    """统一答题调用（三家共用同一个答题模型与同一段提示词）。"""
    return chat(build_answer_prompt(question, memories), model=ANSWER_MODEL)


def judge(question_item, answer_text):
    payload = (
        f"【问题】{question_item['question']}\n"
        f"【参考答案】{question_item['answer']}\n"
        f"【被测回答】{answer_text}\n\n"
        '输出格式：{"score": 0|0.5|1, "hallucinated": true|false, "reason": "一句话"}'
    )
    r = chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": payload},
        ],
        max_tokens=500,
        model=JUDGE_MODEL,
    )
    txt = r["content"].strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        txt = txt.split("\n", 1)[-1] if "\n" in txt else txt
    try:
        start, end = txt.find("{"), txt.rfind("}")
        data = json.loads(txt[start : end + 1])
    except Exception:  # noqa: BLE001
        data = {"score": 0, "hallucinated": False, "reason": f"判分解析失败: {txt[:120]}"}
    data["judge_cost_rmb"] = r["cost_rmb"]
    data["judge_latency"] = r["latency"]
    return data


# ------------------------------------------------- 确定性判分（大样本首选）
# 大题库里绝大多数是「事实查回」题（数字/日期/品牌/人名），用 LLM 判分既贵又带随机性
# ——12 道题那次就是被这个放大了排名噪声。这里对带 check 规格的题改用字符串匹配，
# 判分完全可复现；只有开放式问题（没有 check）才回落 LLM 判分。
_STRIP_RE = re.compile(r"[\s,，。、；;：:！!？?（）()【】\[\]「」“”\"'’‘·\-—_/]|现金|人民币|元")


def _norm(s: str) -> str:
    return _STRIP_RE.sub("", str(s or "")).lower()


def grade(q, answer_text):
    chk = q.get("check")
    if not chk:
        out = judge(q, answer_text)
        out["grading"] = "llm"
        return out
    t = _norm(answer_text)
    hit_any = any(_norm(a) in t for a in chk.get("any", [])) if chk.get("any") else True
    hit_all = all(_norm(a) in t for a in chk.get("all", []))
    bad = any(_norm(a) in t for a in chk.get("not", []))
    score = 1 if (hit_any and hit_all and not bad) else 0
    return {
        "score": score,
        "hallucinated": False,
        "reason": f"确定性判定 {'命中' if score else '未命中'}(any={hit_any} all={hit_all} not={bad})",
        "grading": "deterministic",
        "judge_cost_rmb": 0.0,
        "judge_latency": 0.0,
    }


# ---------------------------------------------------------------- 汇总
def summarize(name, per_q, extras):
    n = len(per_q)
    avg = sum(q["judge"]["score"] for q in per_q) / n if n else 0
    hall = sum(1 for q in per_q if q["judge"].get("hallucinated"))
    return {
        "system": name,
        "questions": n,
        "avg_score": round(avg, 3),
        "score_pct": round(avg * 100, 1),
        "hallucinations": hall,
        "answer_latency_p50": sorted(q["answer"]["latency"] for q in per_q)[n // 2] if n else 0,
        **extras,
    }


def save(name, payload):
    p = OUT / f"{name}.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
