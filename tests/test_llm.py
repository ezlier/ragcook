from types import SimpleNamespace

from cookrag.generation import llm


class FakeCompletions:
    def __init__(self, capture):
        self.capture = capture

    def create(self, **kwargs):
        self.capture.append(kwargs)
        if kwargs.get("stream"):
            return iter([
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="AB"))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="C"))])
            ])
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="  ABC  "))
        ])


def fake_client(monkeypatch, capture):
    monkeypatch.setenv("LLM_API_KEY", "x")
    monkeypatch.setenv("LLM_BASE_URL", "http://x")
    monkeypatch.setenv("LLM_MODEL_ID", "m")
    monkeypatch.setattr(llm, "OpenAI", lambda **_: SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions(capture))
    ))


def test_chat_passes_max_tokens(monkeypatch):
    capture = []
    fake_client(monkeypatch, capture)

    assert llm.chat([{"role": "user", "content": "hi"}], max_tokens=128) == "ABC"
    assert capture[0]["max_tokens"] == 128
    assert "stream" not in capture[0]


def test_chat_stream_calls_on_token(monkeypatch):
    capture = []
    fake_client(monkeypatch, capture)
    tokens = []

    result = llm.chat(
        [{"role": "user", "content": "hi"}],
        max_tokens=64,
        on_token=tokens.append,
    )

    assert result == "ABC"
    assert tokens == ["AB", "C"]
    assert capture[0]["stream"] is True
    assert capture[0]["max_tokens"] == 64
