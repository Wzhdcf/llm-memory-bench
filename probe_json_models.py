"""给「事实抽取」选型：同一段中文语料，各模型各跑 3 次，看 JSON 合规率/延迟/成本。

mem0 这类记忆层的抽取环节要求严格 JSON；先用这个测试把「结构输出不稳定」的模型筛掉。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envload import llm_settings

from openai import OpenAI

S = llm_settings()
C = OpenAI(api_key=S["api_key"], base_url=S["base_url"])

MODELS = [
    "deepseek-v4-flash",
    "deepseek-v4.1-flash",
    "glm-5.3-flash",
    "qwen3.8-flash",
    "gpt-5.4-nano",
    "gpt-5.4-mini",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "claude-haiku-4-5",
    "minimax-m3",
]

PROMPT = """从下面的对话里抽取值得长期记住的事实。

对话：
user: 我叫小李，在成都做餐饮，开了两家店，一家春熙路火锅，一家建设路烧烤。
assistant: 记下了。
user: 我老婆小林怀孕六个多月，我开理想L9，爱喝冰美式，无辣不欢。
assistant: 好的。
user: 建设路那家这个月又亏了三万，我打算撑三个月看看。

只输出 JSON，格式严格如下：
{"facts": ["事实1", "事实2", "事实3"]}
不要输出任何解释、markdown 代码块或多余文字。"""


def run(model, n=3):
    ok = 0
    lat = []
    cost = 0.0
    err = ""
    for _ in range(n):
        t0 = time.time()
        try:
            r = C.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT}],
                temperature=0,
                max_tokens=700,
            )
            lat.append(time.time() - t0)
            extra = getattr(r, "model_extra", None) or {}
            cost += float(extra.get("cost_rmb") or 0)
            txt = (r.choices[0].message.content or "").strip()
            if txt.startswith("```"):
                txt = txt.strip("`")
                txt = txt.split("\n", 1)[-1] if "\n" in txt else txt
            s, e = txt.find("{"), txt.rfind("}")
            data = json.loads(txt[s : e + 1])
            if isinstance(data.get("facts"), list) and data["facts"]:
                ok += 1
            else:
                err = "JSON 里没有 facts 数组"
        except Exception as ex:  # noqa: BLE001
            err = f"{type(ex).__name__}: {str(ex)[:70]}"
    return ok, n, (sum(lat) / len(lat) if lat else 0), cost, err


print(f"{'model':<24}{'JSON合规':<10}{'平均延迟':<10}{'3次成本(元)':<14}备注")
for m in MODELS:
    ok, n, lat, cost, err = run(m)
    print(f"{m:<24}{f'{ok}/{n}':<10}{f'{lat:.2f}s':<10}{f'{cost:.5f}':<14}{err if ok < n else ''}")
