"""Optional request fields sent as null act like missing ones."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, Response
from fastapi.testclient import TestClient

from common.auth import check_api_key
from endpoints.OAI import router as oai


class NullRequestFieldTests(unittest.TestCase):
    def post(self, route, **fields):
        """The HTTP status and the request that reached the generator."""

        app = FastAPI()
        app.include_router(oai.router)
        app.dependency_overrides[check_api_key] = lambda: None
        generate = AsyncMock(return_value=Response())
        container = SimpleNamespace(model_dir=Path("model"), prompt_template=object())

        with (
            patch.object(oai.model, "container", container),
            patch.object(oai, "request_tag", lambda request: "test"),
            patch.object(oai, "check_model_container", AsyncMock()),
            patch.object(oai.model, "check_context_length_async", AsyncMock()),
            patch.object(oai, "apply_chat_template", AsyncMock(return_value=("hi", None))),
            patch.object(oai, "generate_completion", generate),
            patch.object(oai, "generate_chat_completion", generate),
        ):
            client = TestClient(app, raise_server_exceptions=False)
            status = client.post(route, json=fields).status_code

        if not generate.called:
            return status, None
        # data is the argument before the request, the model path and the disconnect handler
        return status, generate.call_args.args[-4]

    def check(self, route, **prompt):
        missing_status, missing = self.post(route, **prompt)
        null_status, null = self.post(route, **prompt, response_format=None, n=None)

        self.assertIsNotNone(missing)
        self.assertEqual((missing_status, null_status), (200, 200))
        self.assertEqual(null.response_format.type, "text")
        self.assertEqual(null.n, 1)
        self.assertEqual(null.model_dump(), missing.model_dump())

    def test_completions(self):
        self.check("/v1/completions", prompt="hi")

    def test_chat_completions(self):
        self.check("/v1/chat/completions", messages=[{"role": "user", "content": "hi"}])

    def test_a_given_format_is_kept(self):
        _, data = self.post("/v1/completions", prompt="hi", response_format={"type": "json"}, n=2)
        self.assertEqual(data.json_schema, {"type": "object"})
        self.assertEqual(data.n, 2)


if __name__ == "__main__":
    unittest.main()
