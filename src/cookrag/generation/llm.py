import os

from dotenv import load_dotenv
from openai import OpenAI

SYSTEM_MESSAGE = (
)

load_dotenv()


def require_env(name: str) -> str:
    value = os.getenv(name)

    if not value:
        raise RuntimeError(
            f"缺少环境变量 {name}，请检查项目根目录下的 .env 文件。"
        )

    return value


def chat(messages: list[dict], *, temperature: float = 0.2) -> str:
    client = OpenAI(
        api_key=require_env("LLM_API_KEY"),
        base_url=require_env("LLM_API_BASE_URL"),
    )

    resp = client.chat.completions.create(
        model=require_env("LLM_MODEL_ID"),
        messages=messages,
        temperature=temperature
    )

    return (resp.choices[0].message.content or "").strip()
