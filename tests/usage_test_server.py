"""Throwaway server for the usage-dashboard browser test (venv Python).

Serves the core router + UI with a seeded usage-stats store on a free
port; prints the base URL on stdout. No model is loaded.
"""

import os
import socket
import sys
import tempfile
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI

import common.usage_stats as us
import endpoints.core.router as core_router
from common.auth import check_api_key
from common.config_models import StatisticsConfig
from common.usage_stats import UsageStatsStore
from endpoints.ui.router import mount_ui


def main() -> None:
    tmp = tempfile.mkdtemp()
    store = UsageStatsStore(Path(tmp) / "u.sqlite3")
    store.configure(True, Path(tmp) / "u.sqlite3")
    store.start_server()
    if os.environ.get("USAGE_TEST_EMPTY"):
        # No records at all: the dashboard must show an empty state
        # instead of intervals back to the Unix epoch
        us.usage_stats = store
        core_router.usage_stats = store
        core_router.config.statistics = StatisticsConfig(enabled=True)
        app = FastAPI()
        app.include_router(core_router.router)
        app.dependency_overrides[check_api_key] = lambda: None
        core_router.get_key_permission = lambda request: "admin"
        mount_ui(app)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        print(f"http://127.0.0.1:{port}", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")
        return
    store.record_model_load("test-model")
    now = time.time()
    # Records spread over every period the dashboard offers: this hour,
    # yesterday, last week, this month, 40 days ago and last year.
    # The two newest are recorded at the current time so the exact
    # since-server-start / since-model-load session views see them.
    seeds = [
        (1000, 700, 200, 50, now),
        (2000, 1200, 300, 120, now),
        (1500, 900, 100, 80, now - 8 * 86400),
        (800, 400, 100, 40, now - 40 * 86400),
        (1200, 600, 0, 60, now - 400 * 86400),
    ]
    for i, (inp, vram, ram, out, when) in enumerate(seeds):
        store.record_request(
            "test-model",
            "completed",
            inp,
            vram,
            ram,
            0,
            out,
            0.5,
            1.0,
            recomputed_prefill=10 * i,
            when=when,
        )
    store.record_request("test-model", "aborted", 300, 100, 0, 0, 5, 0.1, 0.2, when=now)
    # A second model so the breakdown header count and the model
    # filter can be exercised; only present in the current session
    store.record_model_load("test-model-2")
    store.record_request("test-model-2", "completed", 500, 200, 100, 0, 25, 0.2, 0.4, when=now)
    us.usage_stats = store
    core_router.usage_stats = store
    if os.environ.get("USAGE_TEST_NO_COSTS"):
        # Regression mode: statistics enabled, no cost parameters at all
        core_router.config.statistics = StatisticsConfig(enabled=True)
    else:
        core_router.config.statistics = StatisticsConfig(
            enabled=True,
            power_watts=300,
            electricity_price_per_kwh=0.35,
            api_price_input_per_million=3.0,
            api_price_cached_per_million=0.3,
            api_price_output_per_million=15.0,
        )
    app = FastAPI()
    app.include_router(core_router.router)
    app.dependency_overrides[check_api_key] = lambda: None
    # get_key_permission is called directly in the handler, not as a dependency
    core_router.get_key_permission = lambda request: "admin"
    mount_ui(app)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    print(f"http://127.0.0.1:{port}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")


if __name__ == "__main__":
    main()
