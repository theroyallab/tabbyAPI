import asyncio
import contextlib
import os
import tempfile
import unittest
from unittest.mock import patch

from loguru import logger

from common import auth

API_KEY = "0123456789abcdef-api"
ADMIN_KEY = "fedcba9876543210-admin"


class AuthReloadTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)

        self.messages = []
        sink = logger.add(self.messages.append, format="{message}", level="DEBUG")
        self.addCleanup(logger.remove, sink)

        self.keys = auth.AuthKeys(api_key="old-api", admin_key="old-admin")

    async def wait_for_message(self):
        while not self.messages:
            await asyncio.sleep(0.01)

    async def reload(self, contents):
        """Change the auth file under a running watcher and return what it logged."""

        with open(auth.AUTH_FILE, "w", encoding="utf8") as auth_file:
            auth_file.write("api_key: old-api\nadmin_key: old-admin\n")
        os.utime(auth.AUTH_FILE, (1, 1))

        self.messages.clear()
        with (
            patch.object(auth, "AUTH_KEYS", self.keys),
            patch.object(auth, "AUTH_FILE_POLL_INTERVAL", 0.01),
        ):
            watcher = asyncio.create_task(auth._watch_auth_file())
            try:
                await asyncio.sleep(0)
                with open(auth.AUTH_FILE, "w", encoding="utf8") as auth_file:
                    auth_file.write(contents)
                await asyncio.wait_for(self.wait_for_message(), 5)
            finally:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
            return "".join(self.messages), auth.AUTH_KEYS

    async def test_failed_reload_does_not_log_the_keys(self):
        broken_files = {
            "missing admin key": f"api_key: {API_KEY}\n",
            "admin key is a list": f"api_key: {API_KEY}\nadmin_key: [{ADMIN_KEY}]\n",
            "not a mapping": f"{API_KEY}\n",
            "invalid YAML": f"api_key: {API_KEY}\nadmin_key: {ADMIN_KEY}: x\n",
            "duplicate key": f"admin_key: {ADMIN_KEY}\nadmin_key: {API_KEY}\n",
        }

        for name, contents in broken_files.items():
            with self.subTest(name):
                log, keys = await self.reload(contents)

                self.assertIn("Failed to reload", log)
                self.assertNotIn(API_KEY, log)
                self.assertNotIn(ADMIN_KEY, log)
                self.assertIs(keys, self.keys)

    async def test_failed_reload_says_what_is_wrong(self):
        log, _ = await self.reload(f"api_key: {API_KEY}\n")
        self.assertIn("admin_key", log)
        self.assertIn("Field required", log)

        log, _ = await self.reload(f"api_key: {API_KEY}\nadmin_key: {ADMIN_KEY}: x\n")
        self.assertIn("line 2", log)

    async def test_valid_reload_replaces_the_keys(self):
        _, keys = await self.reload(f"api_key: {API_KEY}\nadmin_key: {ADMIN_KEY}\n")

        self.assertTrue(keys.verify_key(API_KEY, "api_key"))
        self.assertTrue(keys.verify_key(ADMIN_KEY, "admin_key"))


if __name__ == "__main__":
    unittest.main()
