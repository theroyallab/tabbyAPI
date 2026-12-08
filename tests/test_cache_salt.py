import unittest

from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.types.completion import CompletionRequest


class TestCacheSaltRequest(unittest.TestCase):
    def test_chat_completion_accepts_and_hides_cache_salt(self):
        req = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
            cache_salt="secret-tenant-salt-123",
        )
        self.assertEqual(req.cache_salt, "secret-tenant-salt-123")
        dumped = req.model_dump(mode="json")
        self.assertNotIn("cache_salt", dumped)
        self.assertNotIn("secret-tenant-salt-123", repr(req))

    def test_completion_accepts_and_hides_cache_salt(self):
        req = CompletionRequest(
            model="test",
            prompt="hello",
            cache_salt="secret-tenant-salt-456",
        )
        self.assertEqual(req.cache_salt, "secret-tenant-salt-456")
        dumped = req.model_dump(mode="json")
        self.assertNotIn("cache_salt", dumped)
        self.assertNotIn("secret-tenant-salt-456", repr(req))

    def test_cache_salt_defaults_to_none(self):
        req = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
        )
        self.assertIsNone(req.cache_salt)


if __name__ == "__main__":
    unittest.main()
