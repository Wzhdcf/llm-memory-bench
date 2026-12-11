"""冒烟测试：① OpenAI 兼容端点 LLM 通不通 ② fastembed 中文模型能不能下载并出向量。"""
import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from envload import EMBED_MODEL, llm_settings

s = llm_settings()
print(f"[LLM] base={s['base_url']} model={s['model']}")

from openai import OpenAI

client = OpenAI(api_key=s["api_key"], base_url=s["base_url"])
t0 = time.time()
r = client.chat.completions.create(
    model=s["model"],
    messages=[
        {"role": "system", "content": "只输出 JSON，不要解释。"},
        {"role": "user", "content": '把这句话抽成 JSON：{"name": ..., "job": ...}。句子：小李是个在成都做餐饮的老板。'},
    ],
    temperature=0,
)
print(f"[LLM] ok {time.time()-t0:.2f}s -> {r.choices[0].message.content[:160]}")
print(f"[LLM] usage={r.usage}")

print(f"[EMB] 下载/加载 fastembed {EMBED_MODEL} …")
from fastembed import TextEmbedding

t0 = time.time()
emb = TextEmbedding(model_name=EMBED_MODEL)
vecs = list(emb.embed(["小李在成都做餐饮", "他女朋友叫小林"]))
print(f"[EMB] ok {time.time()-t0:.2f}s dim={len(vecs[0])} n={len(vecs)}")
