"""log_requests prints headers and bodies without credentials in the console log."""

import asyncio
from types import SimpleNamespace

import pytest

from common import networking


class FakeRequest:
    def __init__(self, headers, body=b"", method="POST"):
        self.headers = headers
        self.method = method
        self.url = "http://127.0.0.1:5000/v1/download"
        self.state = SimpleNamespace(id="abc")
        self._body = body

    async def body(self):
        return self._body


def logged(monkeypatch, request):
    seen = []
    monkeypatch.setattr(networking, "request_tag", lambda r: "#1")
    monkeypatch.setattr(
        networking.logger,
        "info",
        lambda message, *a, **k: seen.append(message),
    )
    asyncio.run(networking.log_request(request))
    return "\n".join(seen)


def test_credentials_are_redacted(monkeypatch):
    out = logged(
        monkeypatch,
        FakeRequest(
            {
                "Authorization": "Bearer sk-secret-1",
                "x-api-key": "sk-secret-2",
                "x-admin-key": "sk-secret-3",
                "user-agent": "curl/8",
                "host": "127.0.0.1:5000",
            },
            b'{"repo_id": "org/model", "token": "hf_secret", "nested": {"api_key": "sk-secret-4"}}',
        ),
    )
    assert "secret" not in out
    assert out.count("[REDACTED]") == 5
    # Non-credential headers and fields stay readable
    assert "curl/8" in out and "127.0.0.1:5000" in out and "org/model" in out


def test_non_object_body_is_logged(monkeypatch):
    out = logged(monkeypatch, FakeRequest({}, b'[{"api_key": "sk-secret"}, 1]'))
    assert "sk-secret" not in out and "Body: [{'api_key': '[REDACTED]'}, 1]" in out


def test_body_with_byte_order_mark_is_logged(monkeypatch):
    out = logged(monkeypatch, FakeRequest({}, b'\xef\xbb\xbf{"x": 1}'))
    assert "Body: {'x': 1}" in out


@pytest.mark.parametrize(
    "body",
    [b'{"api_key": "sk-secret"', b'{"x": "\xe9"}', b"[" * 5000 + b"]" * 5000],
    ids=["malformed", "not UTF-8", "nested too deep"],
)
def test_unparsable_body_is_omitted(monkeypatch, body):
    out = logged(monkeypatch, FakeRequest({"host": "127.0.0.1:5000"}, body))
    assert "sk-secret" not in out
    assert "127.0.0.1:5000" in out
    assert "Body: [omitted: request body could not be parsed as JSON]" in out
