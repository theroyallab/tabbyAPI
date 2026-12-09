"""log_requests prints headers and bodies without credentials, in the console
log and in what it sends to Seq."""

import asyncio
from types import SimpleNamespace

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
        networking.xlogger,
        "info",
        lambda message, extra=None, details="": seen.extend([details, repr(extra)]),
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
    assert out.count("[REDACTED]") == 10
    # Non-credential headers and fields stay readable
    assert "curl/8" in out and "127.0.0.1:5000" in out and "org/model" in out


def test_non_object_body_is_logged(monkeypatch):
    out = logged(monkeypatch, FakeRequest({}, b'[{"api_key": "sk-secret"}, 1]'))
    assert "sk-secret" not in out and "Body: [{'api_key': '[REDACTED]'}, 1]" in out
