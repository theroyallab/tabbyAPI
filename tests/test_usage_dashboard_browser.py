"""Browser test for the usage-statistics card.

Starts a throwaway server (venv Python, no model load) and drives
Chromium with the system Python's Playwright. Skipped when either
is unavailable. Run with the project venv:

    .venv/Scripts/python.exe -m unittest tests.test_usage_dashboard_browser -v
"""

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path


def run_dashboard_browser(env_extra):
    venv_python = Path(sys.executable)
    system_python = shutil.which("python")
    if not system_python:
        raise unittest.SkipTest("system Python with Playwright is not available")
    env = {**os.environ, **env_extra}
    server = subprocess.Popen(
        [str(venv_python), "-m", "tests.usage_test_server"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    )
    try:
        base = server.stdout.readline().strip()
        if not base.startswith("http://"):
            raise unittest.SkipTest(f"test server did not start: {base!r}")
        result = subprocess.run(
            [system_python, str(Path(__file__).parent / "usage_browser_driver.py"), base],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


class UsageDashboardBrowserTests(unittest.TestCase):
    def test_collapsed_then_expanded_dashboard(self):
        run_dashboard_browser({})

    def test_dashboard_without_cost_configuration(self):
        # Regression: statistics enabled but no cost parameters must
        # still render every period without a server error
        run_dashboard_browser({"USAGE_TEST_NO_COSTS": "1"})

    def test_dashboard_empty_store(self):
        # Regression: no records at all must show an empty state,
        # not a chart axis back to the Unix epoch
        run_dashboard_browser({"USAGE_TEST_EMPTY": "1"})


if __name__ == "__main__":
    unittest.main()
