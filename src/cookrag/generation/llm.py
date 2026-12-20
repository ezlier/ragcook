import os
import sys
from collections.abc import Callable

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


def chat(
        messages: list[dict],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        on_token: Callable[[str], None] | None = None,
) -> str:
    client = OpenAI(
        api_key=require_env("LLM_API_KEY"),
        base_url=require_env("LLM_BASE_URL"),
    )

    kwargs = {
        "model": require_env("LLM_MODEL_ID"),
        "messages": messages,
        "temperature": temperature
    }

    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    truncated = False
    if on_token is None:
        resp = client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        truncated = getattr(choice, "finish_reason", None) == "length"
        text = (choice.message.content or "").strip()
    else:
        parts: list[str] = []
        for chunk in client.chat.completions.create(**kwargs, stream=True):
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta.content
            if delta:
                parts.append(delta)
                on_token(delta)
            if getattr(choice, "finish_reason", None) == "length":
                truncated = True
        text = "".join(parts).strip()

    if truncated:
        print("[warn] 输出被 max_tokens 截断（finish_reason=length）", file=sys.stderr)
    return text