"""Regression tests for GET /v1/usage-stats cost handling.

The endpoint must work with any subset of the optional cost
configuration, including none at all (the all-models aggregation
used to crash on None api_cost values).
"""

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import endpoints.core.router as core_router
from common.config_models import StatisticsConfig
from common.usage_stats import UsageStatsStore


def call_endpoint(store, cfg, **params):
    original_store = core_router.usage_stats
    original_config = core_router.config
    core_router.usage_stats = store
    core_router.config = SimpleNamespace(statistics=cfg)
    try:
        return asyncio.run(core_router.usage_statistics(**params))
    finally:
        core_router.usage_stats = original_store
        core_router.config = original_config


class UsageStatsEndpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = UsageStatsStore(Path(self.tmp.name) / "usage.sqlite3")
        self.store.configure(
            True, Path(self.tmp.name) / "usage.sqlite3", flush_interval_seconds=0.0
        )
        self.store.start_server()
        self.store.record_model_load("m1")
        now = time.time()
        self.store.record_request("m1", "completed", 1000, 600, 200, 0, 50, 0.5, 1.0, when=now)
        self.store.record_request("m2", "completed", 2000, 1000, 0, 0, 100, 1.0, 2.0, when=now)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_no_cost_config_all_models(self):
        resp = call_endpoint(self.store, StatisticsConfig(enabled=True), period="lifetime")
        self.assertIsNone(resp.totals.electricity_cost)
        self.assertIsNone(resp.totals.api_cost)
        self.assertEqual(resp.totals.requests, 2)
        self.assertEqual(len(resp.models), 2)

    def test_no_cost_config_single_model(self):
        resp = call_endpoint(
            self.store, StatisticsConfig(enabled=True), period="lifetime", model="m1"
        )
        self.assertIsNone(resp.totals.api_cost)
        self.assertEqual(resp.totals.requests, 1)

    def test_electricity_only(self):
        cfg = StatisticsConfig(enabled=True, power_watts=300, electricity_price_per_kwh=0.35)
        resp = call_endpoint(self.store, cfg, period="lifetime")
        self.assertIsNotNone(resp.totals.electricity_cost)
        self.assertIsNone(resp.totals.api_cost)

    def test_api_only(self):
        cfg = StatisticsConfig(
            enabled=True,
            api_price_input_per_million=3.0,
            api_price_cached_per_million=0.3,
            api_price_output_per_million=15.0,
        )
        resp = call_endpoint(self.store, cfg, period="lifetime")
        self.assertIsNone(resp.totals.electricity_cost)
        self.assertIsNotNone(resp.totals.api_cost)

    def test_both_costs_all_periods(self):
        cfg = StatisticsConfig(
            enabled=True,
            power_watts=300,
            electricity_price_per_kwh=0.35,
            api_price_input_per_million=3.0,
            api_price_cached_per_million=0.3,
            api_price_output_per_million=15.0,
        )
        for period in (
            "today",
            "week",
            "month",
            "year",
            "lifetime",
            "since_server_start",
            "since_model_load",
        ):
            resp = call_endpoint(self.store, cfg, period=period)
            self.assertIsNotNone(resp.totals.electricity_cost, period)
            self.assertIsNotNone(resp.totals.api_cost, period)
            self.assertGreaterEqual(len(resp.models), 1, period)

    def test_partial_api_config_is_none(self):
        cfg = StatisticsConfig(enabled=True, api_price_input_per_million=3.0)
        resp = call_endpoint(self.store, cfg, period="lifetime")
        self.assertIsNone(resp.totals.api_cost)

    def test_disabled_store(self):
        self.store.configure(False, Path(self.tmp.name) / "usage.sqlite3")
        resp = call_endpoint(self.store, StatisticsConfig(enabled=False), period="lifetime")
        self.assertFalse(resp.totals.enabled)
        self.assertEqual(resp.totals.requests, 0)

    def test_busy_seconds_exposed_in_totals(self):
        # Regression: busy_seconds was computed server-side but dropped
        # by the UsageTotals response model
        cfg = StatisticsConfig(enabled=True, power_watts=300, electricity_price_per_kwh=0.35)
        for period in ("lifetime", "since_server_start", "since_model_load"):
            resp = call_endpoint(self.store, cfg, period=period)
            self.assertIsInstance(resp.totals.busy_seconds, float, period)
            self.assertGreaterEqual(resp.totals.busy_seconds, 0.0, period)
            self.assertLessEqual(
                resp.totals.busy_seconds,
                resp.totals.prefill_seconds + resp.totals.gen_seconds + 1e-9,
                period,
            )

    def test_since_model_load_api_cost_uses_latest_session_only(self):
        # Regression: unfiltered since_model_load priced every model's
        # latest session while totals showed only the newest load
        cfg = StatisticsConfig(
            enabled=True,
            api_price_input_per_million=3.0,
            api_price_cached_per_million=0.3,
            api_price_output_per_million=15.0,
        )
        self.store.record_model_load("m1")
        self.store.record_request(
            "m1", "completed", 1000, 600, 200, 0, 50, 0.5, 1.0, when=time.time()
        )
        self.store.record_model_load("m2")
        self.store.record_request(
            "m2", "completed", 2000, 1000, 0, 0, 100, 1.0, 2.0, when=time.time()
        )
        resp = call_endpoint(self.store, cfg, period="since_model_load")
        self.assertEqual(resp.totals.input_tokens, 2000)
        # Only m2's share: uncached 1000 * 3 + cached 1000 * 0.3 + out 100 * 15
        self.assertAlmostEqual(resp.totals.api_cost, (1000 * 3.0 + 1000 * 0.3 + 100 * 15.0) / 1e6)
        # Reloading the same model starts a fresh, empty session:
        # no costs from the previous session may leak through
        self.store.record_model_load("m2")
        resp = call_endpoint(self.store, cfg, period="since_model_load")
        self.assertEqual(resp.totals.input_tokens, 0)
        self.assertEqual(resp.totals.api_cost, 0.0)

    def test_empty_store_has_no_first_record(self):
        self.store.close()
        self.store.configure(True, Path(self.tmp.name) / "empty.sqlite3")
        self.store.start_server()
        resp = call_endpoint(self.store, StatisticsConfig(enabled=True), period="lifetime")
        self.assertIsNone(resp.first_record)
        self.assertEqual(resp.series, [])
        self.assertEqual(resp.totals.requests, 0)

    def test_parallel_requests_busy_time_union(self):
        # Two overlapping active requests count as one busy interval:
        # the machine is busy once, not twice
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.begin_request()
        self.store.begin_request()
        time.sleep(0.1)
        self.store.end_request()
        self.store.end_request()
        totals = self.store.query("since_server_start")
        self.assertGreater(totals["busy_seconds"], 0.05)
        self.assertLess(totals["busy_seconds"], 0.25)
        cfg = StatisticsConfig(enabled=True, power_watts=3600, electricity_price_per_kwh=1.0)
        resp = call_endpoint(self.store, cfg, period="since_server_start")
        self.assertLess(resp.totals.electricity_kwh, 0.25 / 3600.0 * 3.6)


if __name__ == "__main__":
    unittest.main()
