"""log_generation_params prints the sampling parameters without the prompt or messages."""

import pytest

from common import gen_logging
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.types.completion import CompletionRequest


def logged(monkeypatch, params, enabled=True):
    seen = []
    monkeypatch.setattr(gen_logging.config.logging, "log_generation_params", enabled)
    monkeypatch.setattr(gen_logging.logger, "info", seen.append)
    gen_logging.log_generation_params("#1", params, request_id="abc")
    return "\n".join(seen)


@pytest.mark.parametrize(
    "params",
    [
        CompletionRequest(prompt="private text", temperature=0.7),
        ChatCompletionRequest(
            messages=[{"role": "user", "content": "private text"}],
            response_prefix="private text",
            temperature=0.7,
        ),
    ],
    ids=["completion", "chat"],
)
def test_prompt_text_is_not_logged(monkeypatch, params):
    out = logged(monkeypatch, params)
    assert "private text" not in out
    assert "'request_id': 'abc'" in out and "'temperature': 0.7" in out


def test_nothing_is_logged_when_disabled(monkeypatch):
    params = CompletionRequest(prompt="private text")
    assert logged(monkeypatch, params, enabled=False) == ""
