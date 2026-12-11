"""统一的 LLM 与嵌入配置。

所有被测系统共用同一个 LLM、同一个嵌入模型、同一个判分模型，保证 A/B 公平。
凭据从环境变量读取，不写进仓库。
"""
import os
import pathlib

BENCH_ROOT = pathlib.Path(__file__).resolve().parent


def load_env(path=None):
    """可选：从一个 .env 文件里读取 KEY=VALUE，方便本地复现。

    默认不读任何文件；设了 BENCH_ENV_FILE 才读。
    """
    p = pathlib.Path(path or os.environ.get("BENCH_ENV_FILE", ""))
    if not str(p) or not p.exists():
        return
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v:
            os.environ.setdefault(k, v)


def llm_settings():
    """外壳/抽取/答题用的 LLM。任何 OpenAI 兼容端点都能接。"""
    load_env()
    key = os.environ.get("BENCH_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
    base = os.environ.get("BENCH_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("BENCH_LLM_MODEL", "gpt-4o-mini")
    if not key:
        raise SystemExit("缺少凭据：请设置 BENCH_API_KEY 或 OPENAI_API_KEY")
    return {"api_key": key, "base_url": base, "model": model}


# 全赛道统一的嵌入模型（本地、ONNX、CPU 可跑，无 API 依赖）
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"

# 国内直连 huggingface.co 经常 SSL 断流，统一走镜像；必须在 import fastembed 之前生效。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(BENCH_ROOT / ".hf"))
