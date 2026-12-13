import os

from dotenv import load_dotenv
from openai import OpenAI

SYSTEM_MESSAGE = (
)


def require_env(name: str) -> str:
    value = os.getenv(name)

    if not value:
        raise RuntimeError(
            f"缺少环境变量 {name}，请检查项目根目录下的 .env 文件。"
        )

    return value


def chat() -> str:
    load_dotenv()

    api_key = require_env("LLM_API_KEY")
    base_url = require_env("LLM_BASE_URL")
    model_id = require_env("LLM_MODEL_ID")

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    user_message = input("请输入您的问题：")

    if not user_message:
        raise ValueError("问题不能为空")

    messages = [
        {
            "role": "system",
            "content": SYSTEM_MESSAGE,
        },
        {
            "role": "user",
            "content": user_message,
        }
    ]

    response = client.chat.completions.create(
        model=model_id,
        messages=messages,
    )

    answer = response.choices[0].message.content

    return answer

