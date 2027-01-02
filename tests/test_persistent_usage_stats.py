"""Persistent usage statistics: SQLite store, aggregation, tier split, costs.

No inference or live server is involved. Simulated requests go through the
same record_request entry point the backend calls at request end.
"""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from common.config_models import StatisticsConfig
from common.usage_stats import UsageStatsStore, _hour_bucket, estimate_costs


def make_store(tmp, enabled=True, flush_interval_seconds=0.0, flush_max_records=1000):
    store = UsageStatsStore(Path(tmp) / "usage.sqlite3")
    store.configure(
        enabled,
        Path(tmp) / "usage.sqlite3",
        flush_interval_seconds=flush_interval_seconds,
        flush_max_records=flush_max_records,
    )
    return store


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = make_store(self.tmp.name)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def record(self, model="m1", outcome="completed", **kw):
        base = dict(
            input_tokens=1000,
            cached_vram=600,
            cached_ram=200,
            cached_disk=0,
            output_tokens=50,
            prefill_seconds=0.5,
            gen_seconds=1.0,
        )
        base.update(kw)
        self.store.record_request(model, outcome, **base)

    def test_disabled_store_records_nothing(self):
        self.store.configure(False, Path(self.tmp.name) / "usage.sqlite3")
        self.record()
        self.assertEqual(self.store.query("lifetime")["requests"], 0)

    def test_completed_request_totals(self):
        self.record()
        totals = self.store.query("lifetime")
        self.assertEqual(totals["requests"], 1)
        self.assertEqual(totals["input_tokens"], 1000)
        self.assertEqual(totals["cached_vram"], 600)
        self.assertEqual(totals["cached_ram"], 200)
        self.assertEqual(totals["cached_total"], 800)
        self.assertEqual(totals["uncached"], 200)
        self.assertEqual(totals["output_tokens"], 50)
        self.assertEqual(totals["total_tokens"], 1050)
        self.assertAlmostEqual(totals["hit_rate"], 0.8)
        self.assertAlmostEqual(totals["prefill_tps"], 400.0)
        self.assertAlmostEqual(totals["gen_tps"], 50.0)

    def test_failed_and_aborted_are_separate(self):
        self.record(outcome="failed", input_tokens=10, cached_vram=0, cached_ram=0, output_tokens=3)
        self.record(
            outcome="aborted", input_tokens=20, cached_vram=10, cached_ram=0, output_tokens=5
        )
        totals = self.store.query("lifetime")
        self.assertEqual(totals["requests"], 0)
        self.assertEqual(totals["failed"], 1)
        self.assertEqual(totals["aborted"], 1)
        # Aborted work still counts its tokens
        self.assertEqual(totals["input_tokens"], 30)
        self.assertEqual(totals["output_tokens"], 8)

    def test_hit_rate_is_cumulative_not_averaged(self):
        self.record(input_tokens=100, cached_vram=100, cached_ram=0, output_tokens=1)
        self.record(input_tokens=1000, cached_vram=0, cached_ram=0, output_tokens=1)
        # Cumulative: 100 / 1100, not the mean of 100% and 0%
        self.assertAlmostEqual(self.store.query("lifetime")["hit_rate"], 100 / 1100)

    def test_model_filter_and_all_models(self):
        self.record(model="m1", input_tokens=100, output_tokens=10)
        self.record(model="m2", input_tokens=200, output_tokens=20)
        self.assertEqual(self.store.query("lifetime", "m1")["input_tokens"], 100)
        self.assertEqual(self.store.query("lifetime", "m2")["input_tokens"], 200)
        self.assertEqual(self.store.query("lifetime")["input_tokens"], 300)

    def test_period_bounds_and_custom_range(self):
        now = time.time()
        self.record(when=now - 3600 * 30)
        self.record(when=now - 60)
        self.assertEqual(self.store.query("today")["requests"], 1)
        self.assertEqual(self.store.query("lifetime")["requests"], 2)
        custom = self.store.query("custom", start=now - 7200, end=now + 60)
        self.assertEqual(custom["requests"], 1)

    def test_custom_range_end_on_hour_boundary_excludes_next_bucket(self):
        # Regression: the upper bound used to be _hour_bucket(end) + 3600,
        # pulling in the bucket starting exactly at `end`
        boundary = _hour_bucket(time.time())
        self.record(when=boundary)
        self.assertEqual(
            self.store.query("custom", start=boundary - 3600, end=boundary)["requests"], 0
        )
        self.assertEqual(
            self.store.query("custom", start=boundary, end=boundary + 3600)["requests"], 1
        )
        self.assertEqual(len(self.store.series("custom", start=boundary - 3600, end=boundary)), 0)

    def test_mixed_historical_and_exact_busy_keeps_both(self):
        # Regression: the busy fallback fired only when the whole range
        # had busy_seconds == 0, so historical buckets were lost as soon
        # as one exact busy segment existed
        now = time.time()
        self.record(when=now - 7200, prefill_seconds=10.0, gen_seconds=20.0)
        self.store.begin_request()
        time.sleep(0.05)
        self.store.end_request()
        totals = self.store.query("lifetime")
        self.assertGreaterEqual(totals["busy_seconds"], 30.0)
        self.assertLess(totals["busy_seconds"], 30.5)
        points = self.store.series("lifetime", granularity="hour")
        self.assertGreaterEqual(sum(p["busy_seconds"] for p in points), 30.0)

    def test_series_aggregates_by_granularity(self):
        hour_start = int(time.time() // 3600) * 3600
        self.record(when=hour_start - 3600 + 60)
        self.record(when=hour_start + 60)
        points = self.store.series("lifetime", granularity="hour")
        self.assertEqual(len(points), 2)
        self.assertEqual(sum(p["input_tokens"] for p in points), 2000)
        day_points = self.store.series("week", granularity="day")
        self.assertEqual(sum(p["input_tokens"] for p in day_points), 2000)

    def test_model_load_unload_and_lifetime_summary(self):
        self.store.record_model_load("m1")
        self.record(model="m1")
        time.sleep(0.01)
        self.store.record_model_unload()
        self.store.record_model_load("m1")
        summary = {m["model"]: m for m in self.store.models()}
        self.assertEqual(summary["m1"]["loads"], 2)
        self.assertEqual(summary["m1"]["requests"], 1)
        self.assertGreater(summary["m1"]["loaded_seconds"], 0)
        self.assertGreater(summary["m1"]["inference_seconds"], 0)

    def test_since_model_load_and_server_start(self):
        # Exact session boundaries: a request belongs to the session
        # active when it finished, not to the current hour bucket
        self.store.start_server()
        self.store.record_model_load("m1")
        self.record(model="m1")
        self.assertEqual(self.store.query("since_server_start")["requests"], 1)
        self.assertEqual(self.store.query("since_model_load")["requests"], 1)
        self.record(model="m1")
        self.assertEqual(self.store.query("lifetime")["requests"], 2)
        time.sleep(0.01)
        self.store.record_model_load("m2")
        # The new model session has no requests yet
        self.assertEqual(self.store.query("since_model_load")["requests"], 0)
        # The previous model's latest session is still queryable by filter
        self.assertEqual(self.store.query("since_model_load", "m1")["requests"], 2)

    def test_since_server_start_survives_model_reloads(self):
        # Regression: model loads used to prune session_records of
        # earlier model sessions, emptying "since server start"
        self.store.start_server()
        self.store.record_model_load("m1")
        self.record(model="m1", input_tokens=100)
        self.store.record_model_unload()
        self.store.record_model_load("m1")
        self.record(model="m1", input_tokens=200)
        self.store.record_model_load("m2")
        self.record(model="m2", input_tokens=300)
        totals = self.store.query("since_server_start")
        self.assertEqual(totals["requests"], 3)
        self.assertEqual(totals["input_tokens"], 600)
        self.assertEqual(self.store.query("since_server_start", "m1")["input_tokens"], 300)
        # Series and model breakdown see the same history
        self.assertEqual(
            sum(p["input_tokens"] for p in self.store.series("since_server_start")),
            600,
        )
        rows = {m["model"]: m for m in self.store.models_in_period("since_server_start")}
        self.assertEqual(rows["m1"]["requests"], 2)
        self.assertEqual(rows["m2"]["requests"], 1)

    def test_model_summary_separates_inference_sum_from_busy_union(self):
        # Parallel requests: inference_seconds sums both, busy_seconds
        # counts the overlap once (regression: the two were conflated)
        self.store.record_model_load("m1")
        self.store.begin_request()
        self.store.begin_request()
        time.sleep(0.05)
        self.store.end_request()
        self.store.end_request()
        self.record(model="m1", prefill_seconds=5.0, gen_seconds=5.0)
        self.record(model="m1", prefill_seconds=5.0, gen_seconds=5.0)
        row = {m["model"]: m for m in self.store.models_in_period("lifetime")}["m1"]
        self.assertEqual(row["inference_seconds"], 20.0)
        self.assertLess(row["busy_seconds"], 1.0)
        self.assertLessEqual(row["busy_seconds"], row["inference_seconds"])

    def test_since_server_start_resets_on_real_server_restart(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self.record(model="m1")
        self.assertEqual(self.store.query("since_server_start")["requests"], 1)
        # A real process restart starts a fresh server session
        self.store.start_server()
        self.assertEqual(self.store.query("since_server_start")["requests"], 0)
        self.store.record_model_load("m1")
        self.record(model="m1")
        self.assertEqual(self.store.query("since_server_start")["requests"], 1)
        # Lifetime history is preserved across restarts
        self.assertEqual(self.store.query("lifetime")["requests"], 2)

    def test_models_in_period_filters_tokens_and_clips_sessions(self):
        now = time.time()
        # m1 active in a session spanning the period start; m2 only old data
        self.store.record_model_load("m1")
        self.record(model="m1", when=now - 3600, input_tokens=100)
        self.record(model="m2", when=now - 3 * 86400, input_tokens=200)
        rows = {m["model"]: m for m in self.store.models_in_period("lifetime")}
        self.assertEqual(rows["m1"]["input_tokens"], 100)
        self.assertEqual(rows["m2"]["input_tokens"], 200)
        # A narrow custom window excludes the old m2 request and clips
        # m1's loaded time to the window (hour buckets: keep the window
        # start well before the m1 request's hour)
        window = self.store.models_in_period("custom", start=now - 5400, end=now + 60)
        self.assertEqual([m["model"] for m in window], ["m1"])
        self.assertEqual(window[0]["input_tokens"], 100)
        self.assertLess(window[0]["loaded_seconds"], 5400 + 60)
        # Model filter restricts the breakdown to one model
        filtered = self.store.models_in_period("lifetime", "m2")
        self.assertEqual([m["model"] for m in filtered], ["m2"])

    def test_models_in_period_since_sessions(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self.record(model="m1")
        self.store.record_model_load("m2")
        self.record(model="m2")
        by_server = {m["model"]: m for m in self.store.models_in_period("since_server_start")}
        self.assertEqual(by_server["m1"]["requests"], 1)
        self.assertEqual(by_server["m2"]["requests"], 1)
        by_load = {m["model"]: m for m in self.store.models_in_period("since_model_load")}
        self.assertEqual(by_load["m2"]["requests"], 1)
        self.assertEqual(by_load["m1"]["requests"], 1)
        self.assertEqual(by_load["m1"]["loads"], 1)
        # Empty period: no activity, no rows
        self.assertEqual(
            self.store.models_in_period(
                "custom", start=time.time() + 7200, end=time.time() + 10800
            ),
            [],
        )

    def _insert_busy_interval(self, start, end, model="m1", checkpointed_until=None):
        self.store._conn.execute(
            "INSERT INTO busy_intervals (model, started_at, ended_at, checkpointed_until) "
            "VALUES (?, ?, ?, ?)",
            (model, start, end, checkpointed_until if checkpointed_until is not None else end),
        )
        self.store._conn.commit()

    def test_busy_time_parallel_requests_counted_once(self):
        self.store.record_model_load("m1")
        self.store.begin_request()
        self.store.begin_request()
        self.store.begin_request()
        time.sleep(0.1)
        self.store.end_request()
        self.store.end_request()
        self.store.end_request()
        busy = self.store.query("lifetime")["busy_seconds"]
        self.assertGreater(busy, 0.05)
        self.assertLess(busy, 0.25)  # not 3x the single-request duration

    def test_busy_time_hour_boundary_split(self):
        now = time.time()
        boundary = int(now // 3600) * 3600  # current hour start
        self._insert_busy_interval(boundary - 60, boundary + 60)
        self.store._add_busy_segment(boundary - 60, boundary + 60, "m1")
        rows = dict(
            self.store._conn.execute("SELECT bucket_start, busy_seconds FROM buckets").fetchall()
        )
        self.assertAlmostEqual(rows[_hour_bucket(boundary - 60)], 60.0)
        self.assertAlmostEqual(rows[_hour_bucket(boundary + 60)], 60.0)
        self.assertAlmostEqual(self.store.query("lifetime")["busy_seconds"], 120.0)

    def test_busy_time_crash_recovery_closes_at_checkpoint(self):
        self.store.record_model_load("m1")
        self.store.begin_request()
        time.sleep(0.05)
        self.store._checkpoint_open_interval(time.time())
        self.store.start_server()
        row = self.store._conn.execute(
            "SELECT started_at, ended_at, checkpointed_until FROM busy_intervals"
        ).fetchone()
        self.assertIsNotNone(row[1])  # ended_at set by recovery
        self.assertEqual(row[1], row[2])  # closed at last checkpoint
        self.assertEqual(self.store._active_requests, 0)

    def test_busy_time_model_attribution_on_load(self):
        self.store.record_model_load("m1")
        self.store.begin_request()
        time.sleep(0.02)
        self.store.record_model_load("m2")
        time.sleep(0.02)
        self.store.end_request()
        rows = self.store._conn.execute(
            "SELECT model, started_at, ended_at FROM busy_intervals ORDER BY id"
        ).fetchall()
        self.assertEqual([r[0] for r in rows], ["m1", "m2"])
        self.assertTrue(all(r[2] is not None for r in rows))

    def test_parallel_tokens_and_api_cost_fully_summed(self):
        # Busy time is de-duplicated, tokens and API costs are not
        cfg = StatisticsConfig(
            power_watts=3600,
            electricity_price_per_kwh=1.0,
            api_price_input_per_million=3.0,
            api_price_cached_per_million=0.3,
            api_price_output_per_million=15.0,
        )
        self.store.record_model_load("m1")
        for _ in range(3):
            self.store.begin_request()
        time.sleep(0.1)
        for _ in range(3):
            self.store.end_request()
            self.record(
                model="m1",
                input_tokens=1000,
                cached_vram=600,
                cached_ram=200,
                cached_disk=0,
                output_tokens=50,
            )
        totals = self.store.query("lifetime")
        self.assertEqual(totals["input_tokens"], 3000)
        self.assertEqual(totals["output_tokens"], 150)
        self.assertLess(totals["busy_seconds"], 0.25)
        costs = estimate_costs(totals, cfg)
        # Full token sums: 3 x (200 uncached * 3 + 800 cached * 0.3 + 50 out * 15) / 1e6
        self.assertAlmostEqual(costs["api_cost"], 3 * (200 * 3.0 + 800 * 0.3 + 50 * 15.0) / 1e6)
        self.assertLess(costs["electricity_kwh"], 0.25 / 3600 * 3.6)

    def test_persistence_across_reopen(self):
        self.record()
        self.store.close()
        reopened = make_store(self.tmp.name)
        try:
            self.assertEqual(reopened.query("lifetime")["requests"], 1)
            self.assertIsNotNone(reopened.first_record())
        finally:
            reopened.close()

    def test_concurrent_recording(self):
        def worker():
            for _ in range(25):
                self.record(input_tokens=10, cached_vram=5, cached_ram=0, output_tokens=1)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        totals = self.store.query("lifetime")
        self.assertEqual(totals["requests"], 100)
        self.assertEqual(totals["input_tokens"], 1000)

    def test_estimate_costs(self):
        cfg = StatisticsConfig(
            power_watts=300,
            electricity_price_per_kwh=0.35,
            api_price_input_per_million=3.0,
            api_price_cached_per_million=0.3,
            api_price_output_per_million=15.0,
        )
        totals = {
            "prefill_seconds": 3600.0,
            "gen_seconds": 0.0,
            "uncached": 1_000_000,
            "cached_vram": 500_000,
            "cached_ram": 500_000,
            "cached_disk": 0,
            "output_tokens": 100_000,
        }
        costs = estimate_costs(totals, cfg)
        self.assertTrue(costs["estimate"])
        self.assertAlmostEqual(costs["electricity_kwh"], 0.3)
        self.assertAlmostEqual(costs["electricity_cost"], 0.105)
        self.assertAlmostEqual(costs["api_cost"], 3.0 + 0.3 + 1.5)

    def test_estimate_costs_without_settings_is_none(self):
        costs = estimate_costs({"prefill_seconds": 10.0, "gen_seconds": 10.0}, StatisticsConfig())
        self.assertIsNone(costs["electricity_cost"])
        self.assertIsNone(costs["electricity_kwh"])
        self.assertIsNone(costs["api_cost"])

    def test_estimate_costs_partial_settings_are_none(self):
        # Only one of the electricity pair configured: no estimate
        cfg = StatisticsConfig(power_watts=300)
        costs = estimate_costs({"prefill_seconds": 3600.0}, cfg)
        self.assertIsNone(costs["electricity_cost"])
        # Only one API price configured: no partial estimate
        cfg = StatisticsConfig(api_price_input_per_million=3.0)
        costs = estimate_costs({"uncached": 1_000_000}, cfg)
        self.assertIsNone(costs["api_cost"])

    def test_estimate_costs_per_model_override(self):
        from common.config_models import ApiPriceConfig

        cfg = StatisticsConfig(
            api_price_input_per_million=3.0,
            api_price_cached_per_million=0.3,
            api_price_output_per_million=15.0,
            api_prices={
                "special": ApiPriceConfig(
                    input_per_million=1.0, cached_per_million=0.1, output_per_million=5.0
                )
            },
        )
        totals = {"uncached": 1_000_000, "cached_vram": 1_000_000, "output_tokens": 1_000_000}
        self.assertAlmostEqual(estimate_costs(totals, cfg, "special")["api_cost"], 6.1)
        self.assertAlmostEqual(estimate_costs(totals, cfg, "other")["api_cost"], 18.3)


class TierSplitTests(unittest.TestCase):
    def _container(self):
        from backends.exllamav3.model import ExllamaV3Container

        return object.__new__(ExllamaV3Container)

    def _job(self, pages, cached_pages, cached_tokens=0):
        return SimpleNamespace(
            job=SimpleNamespace(
                sequences=[
                    SimpleNamespace(
                        allocated_pages=[
                            SimpleNamespace(phash=phash, kv_position=kvp) for phash, kvp in pages
                        ]
                    )
                ],
                cached_pages=cached_pages,
                cached_tokens=cached_tokens,
            )
        )

    def test_classify_by_provenance(self):
        container = self._container()
        snapshot = {"vram": {b"a", b"b"}, "ram": {b"c", b"d"}, "disk": {b"e"}}
        job = self._job(
            [(b"a", 256), (b"c", 256), (b"e", 256), (b"x", 256), (b"f", 0)],
            cached_pages=4,
            cached_tokens=40,
        )
        # a=vram, c=ram, e=disk, x=unclassified->vram, +40 partial->vram
        vram, ram, disk = container._classify_allocated_prefix(job, snapshot)
        self.assertEqual((vram, ram, disk), (256 + 256 + 40, 256, 256))

    def test_classify_without_snapshot_is_none(self):
        container = self._container()
        self.assertIsNone(container._classify_allocated_prefix(self._job([], 0), None))

    def test_classify_stops_at_first_incomplete_page(self):
        container = self._container()
        snapshot = {"vram": {b"a"}, "ram": set(), "disk": set()}
        job = self._job([(b"a", 256), (b"a", 0), (b"a", 256)], cached_pages=1)
        self.assertEqual(container._classify_allocated_prefix(job, snapshot), (256, 0, 0))


class SessionExactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = make_store(self.tmp.name)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_same_hour_model_switch_is_exact(self):
        # Two loads in the same hour: only the second session's request
        # may appear in since_model_load
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.record_request("m1", "completed", 100, 50, 0, 0, 10, 0.1, 0.2)
        self.store.record_model_load("m2")
        self.store.record_request("m2", "completed", 200, 100, 0, 0, 20, 0.2, 0.4)
        self.assertEqual(self.store.query("since_model_load")["input_tokens"], 200)
        self.assertEqual(self.store.query("since_model_load", "m1")["input_tokens"], 100)
        self.assertEqual(self.store.query("since_server_start")["input_tokens"], 300)
        # Lifetime buckets still contain both
        self.assertEqual(self.store.query("lifetime")["input_tokens"], 300)

    def test_unload_and_reload(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.record_request("m1", "completed", 100, 0, 0, 0, 5, 0.1, 0.1)
        self.store.record_model_unload()
        self.store.record_model_load("m1")
        self.assertEqual(self.store.query("since_model_load")["requests"], 0)
        self.store.record_request("m1", "completed", 50, 0, 0, 0, 2, 0.1, 0.1)
        self.assertEqual(self.store.query("since_model_load")["requests"], 1)

    def test_recomputed_prefill_is_separate(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.record_request(
            "m1", "completed", 1000, 600, 200, 0, 50, 0.5, 1.0, recomputed_prefill=300
        )
        totals = self.store.query("since_model_load")
        self.assertEqual(totals["recomputed_prefill"], 300)
        # Logical invariant: cached + uncached == input
        self.assertEqual(totals["cached_total"] + totals["uncached"], totals["input_tokens"])
        self.assertEqual(self.store.query("lifetime")["recomputed_prefill"], 300)

    def test_quarter_and_year_granularity(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.record_request(
            "m1", "completed", 100, 50, 0, 0, 10, 0.1, 0.2, when=1736899200.0
        )  # 2025-01-15 UTC
        self.store.record_request(
            "m1", "completed", 200, 100, 0, 0, 20, 0.2, 0.4, when=1744886400.0
        )  # 2025-04-15 UTC
        quarters = self.store.series("lifetime", granularity="quarter")
        self.assertEqual(len(quarters), 2)
        self.assertEqual(sum(p["input_tokens"] for p in quarters), 300)
        years = self.store.series("lifetime", granularity="year")
        self.assertEqual(len(years), 1)
        self.assertEqual(years[0]["input_tokens"], 300)

    def test_session_series_excludes_previous_session(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.record_request("m1", "completed", 100, 0, 0, 0, 5, 0.1, 0.1)
        self.store.record_model_load("m2")
        self.store.record_request("m2", "completed", 200, 0, 0, 0, 5, 0.1, 0.1)
        points = self.store.series("since_model_load", granularity="hour")
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]["input_tokens"], 200)


class WriteBufferTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = make_store(self.tmp.name, flush_interval_seconds=60.0, flush_max_records=1000)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def _record(self, model="m1", **kw):
        base = dict(
            input_tokens=1000,
            cached_vram=600,
            cached_ram=200,
            cached_disk=0,
            output_tokens=50,
            prefill_seconds=0.5,
            gen_seconds=1.0,
        )
        base.update(kw)
        self.store.record_request(model, "completed", **base)

    def test_buffered_records_visible_before_flush(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self._record()
        self.assertEqual(len(self.store._pending), 1)
        # Live views see the buffered record without a flush
        self.assertEqual(self.store.query("lifetime")["input_tokens"], 1000)
        self.assertEqual(self.store.query("since_server_start")["input_tokens"], 1000)
        self.assertEqual(self.store.query("since_model_load")["input_tokens"], 1000)
        self.assertEqual(sum(p["input_tokens"] for p in self.store.series("lifetime")), 1000)
        self.assertEqual(self.store.first_record(), self.store._pending[0]["finished_at"])

    def test_flush_persists_and_matches_immediate(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self._record()
        self._record(input_tokens=2000, cached_vram=1200, cached_ram=400, output_tokens=100)
        before = self.store.query("lifetime")
        self.store.flush()
        self.assertEqual(len(self.store._pending), 0)
        after = self.store.query("lifetime")
        # Compare statistics only; period_end is a live timestamp
        for key in (
            "requests",
            "input_tokens",
            "cached_vram",
            "cached_ram",
            "cached_disk",
            "uncached",
            "output_tokens",
            "total_tokens",
            "prefill_seconds",
            "gen_seconds",
        ):
            self.assertEqual(before[key], after[key], key)
        self.assertEqual(after["input_tokens"], 3000)
        self.assertEqual(after["requests"], 2)

    def test_record_limit_flushes_early(self):
        self.store.configure(
            True,
            Path(self.tmp.name) / "usage.sqlite3",
            flush_interval_seconds=60.0,
            flush_max_records=2,
        )
        self.store.start_server()
        self.store.record_model_load("m1")
        self._record()
        self.assertEqual(len(self.store._pending), 1)
        self._record()
        self.assertEqual(len(self.store._pending), 0)
        self.assertEqual(self.store.query("lifetime")["requests"], 2)

    def test_interval_flush(self):
        self.store.configure(
            True,
            Path(self.tmp.name) / "usage.sqlite3",
            flush_interval_seconds=0.2,
            flush_max_records=0,
        )
        self.store.start_server()
        self.store.record_model_load("m1")
        self._record()
        deadline = time.time() + 5.0
        while len(self.store._pending) and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(len(self.store._pending), 0)
        self.assertEqual(self.store.query("lifetime")["requests"], 1)

    def test_close_flushes_buffer(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self._record()
        self.store.close()
        reopened = UsageStatsStore(Path(self.tmp.name) / "usage.sqlite3")
        reopened.configure(True, Path(self.tmp.name) / "usage.sqlite3", flush_interval_seconds=0.0)
        self.assertEqual(reopened.query("lifetime")["input_tokens"], 1000)
        reopened.close()

    def test_restart_keeps_persisted_data(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self._record()
        self.store.flush()
        self.store.close()
        reopened = UsageStatsStore(Path(self.tmp.name) / "usage.sqlite3")
        reopened.configure(True, Path(self.tmp.name) / "usage.sqlite3", flush_interval_seconds=0.0)
        self.assertEqual(reopened.query("lifetime")["input_tokens"], 1000)
        reopened.close()

    def test_write_error_keeps_records_for_retry(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self._record()
        # Break the connection so the flush fails
        self.store._conn.close()
        self.store.flush()
        self.assertEqual(len(self.store._pending), 1)
        # Reopen and retry: the record is persisted exactly once
        self.store._conn = None
        self.store.open()
        self.store.flush()
        self.assertEqual(len(self.store._pending), 0)
        self.assertEqual(self.store.query("lifetime")["requests"], 1)

    def test_parallel_queries_during_recording(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        errors = []

        def writer():
            try:
                for _ in range(50):
                    self._record()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def reader():
            try:
                for _ in range(50):
                    self.store.query("lifetime")
                    self.store.series("lifetime")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.store.flush()
        self.assertEqual(self.store.query("lifetime")["requests"], 50)

    def test_flush_preserves_hour_boundary_counts(self):
        # A record finished after `end` but in the same hour bucket as
        # `end` must be counted identically before and after flush:
        # bucket queries select whole hour buckets, so the pending
        # merge must use bucket boundaries, not exact timestamps
        self.store.start_server()
        self.store.record_model_load("m1")
        end = _hour_bucket(time.time()) + 1800
        self._record(when=end - 100)
        self._record(when=end + 600)
        before = self.store.query("custom", start=end - 3600, end=end)["requests"]
        self.store.flush()
        after = self.store.query("custom", start=end - 3600, end=end)["requests"]
        # Both records share the hour bucket of `end`; bucket queries
        # select whole buckets, so the count must not change on flush
        self.assertEqual(before, 2)
        self.assertEqual(after, before)

    def test_record_captures_session_under_lock(self):
        # A record recorded while a model switch is in flight must
        # belong to the session active at record time, not the next one
        self.store.start_server()
        self.store.record_model_load("m1")
        self._record()
        self.store.record_model_load("m2")
        self.store.flush()
        self.assertEqual(self.store.query("since_model_load", model="m1")["requests"], 1)
        self.assertEqual(self.store.query("since_model_load", model="m2")["requests"], 0)

    def test_configure_none_uses_defaults(self):
        # None means "not configured": defaults, not immediate / disabled
        self.store.configure(
            True,
            Path(self.tmp.name) / "usage.sqlite3",
            flush_interval_seconds=None,
            flush_max_records=None,
        )
        self.assertEqual(self.store._flush_interval, 5.0)
        self.assertEqual(self.store._flush_max_records, 1000)

    def test_busy_interval_writes_are_buffered_until_flush(self):
        # Opening and closing a busy interval must not commit on its
        # own: both are deferred to the next flush, so sequential
        # requests pay no commit per request in buffered mode
        import sqlite3

        def visible_count():
            other = sqlite3.connect(str(Path(self.tmp.name) / "usage.sqlite3"))
            try:
                return other.execute("SELECT COUNT(*) FROM busy_intervals").fetchone()[0]
            finally:
                other.close()

        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.begin_request()
        self.assertEqual(visible_count(), 0)
        self.store.end_request()
        self.assertEqual(visible_count(), 0)
        # Live queries still see the interval via the same connection
        self.assertEqual(
            self.store._conn.execute("SELECT COUNT(*) FROM busy_intervals").fetchone()[0],
            1,
        )
        self.store.flush()
        self.assertEqual(visible_count(), 1)

    def test_sequential_requests_commit_only_on_flush(self):
        # With the busy-interval writes buffered, sequential
        # begin/record/end cycles must not commit at all until flush
        import sqlite3

        class Counting:
            def __init__(self, conn):
                self._c = conn
                self.commits = 0
                self.writes = 0

            def execute(self, sql, params=()):
                if sql.lstrip().split()[0].upper() in ("INSERT", "UPDATE", "DELETE"):
                    self.writes += 1
                return self._c.execute(sql, params)

            def commit(self):
                self.commits += 1
                return self._c.commit()

            def __getattr__(self, name):
                return getattr(self._c, name)

        self.store.start_server()
        self.store.record_model_load("m1")
        counter = Counting(self.store._conn)
        self.store._conn = counter
        for _ in range(20):
            self.store.begin_request()
            time.sleep(0.05)  # let the checkpoint see elapsed time
            self._record()
            self.store.end_request()
        self.assertEqual(counter.commits, 0)
        # Four deferred writes per cycle: interval open, busy segment
        # on close, checkpoint update, close update
        self.assertEqual(len(self.store._pending_ops), 80)
        self.store.flush()
        self.assertEqual(counter.commits, 1)
        self.assertEqual(self.store.query("lifetime")["requests"], 20)

    def test_flush_failure_replays_deferred_busy_writes(self):
        # A failed flush rolls back deferred busy writes; the retry
        # must replay them exactly once (no lost or doubled segments)
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.begin_request()
        time.sleep(0.05)
        self.store.end_request()
        self._record()
        self.store._conn.close()
        self.store.flush()
        self.assertEqual(len(self.store._pending), 1)
        self.assertGreater(len(self.store._pending_ops), 0)
        self.store._conn = None
        self.store.open()
        self.store.flush()
        self.assertEqual(len(self.store._pending), 0)
        self.assertEqual(len(self.store._pending_ops), 0)
        self.assertEqual(self.store.query("lifetime")["requests"], 1)
        row = self.store._conn.execute("SELECT ended_at FROM busy_intervals").fetchone()
        self.assertIsNotNone(row[0])

    def test_flush_failure_while_interval_open_keeps_busy_time(self):
        # A failed flush rolls back the open interval INSERT; the
        # retry must replay it and end_request must still close the
        # interval, so busy time is neither lost nor doubled
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.begin_request()
        time.sleep(0.05)
        self.store._conn.close()
        self.store.flush()
        self.assertFalse(self.store._ops_applied)
        self.store._conn = None
        self.store.open()
        self.store.flush()
        self.store.end_request()
        self.store.flush()
        rows = self.store._conn.execute("SELECT id, ended_at FROM busy_intervals").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertIsNotNone(rows[0][1])
        self.assertGreater(self.store.query("lifetime")["busy_seconds"], 0.03)

    def test_lifecycle_commit_persists_deferred_ops_once(self):
        # A lifecycle commit persists deferred busy writes; a later
        # failed flush must not replay them again (no duplicate
        # intervals or doubled busy segments)
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.begin_request()
        time.sleep(0.05)
        self.store.end_request()
        self.store.record_model_load("m2")
        self.assertEqual(len(self.store._pending_ops), 0)
        self._record()
        self.store._conn.close()
        self.store.flush()
        self.assertFalse(self.store._ops_applied)
        self.store._conn = None
        self.store.open()
        self.store.flush()
        rows = self.store._conn.execute("SELECT COUNT(*) FROM busy_intervals").fetchone()
        self.assertEqual(rows[0], 1)
        busy = self.store._conn.execute("SELECT SUM(busy_seconds) FROM buckets").fetchone()[0]
        self.assertGreater(busy, 0.03)
        self.assertLess(busy, 0.2)

    def test_checkpoint_after_failed_flush_does_not_double_count(self):
        # A lifecycle commit persists the open interval, then a failed
        # flush rolls back a checkpointed segment. The next checkpoint
        # must replay first and then read the fresh checkpointed_until,
        # not re-add the already replayed segment from the stale value
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.begin_request()
        started = self.store._conn.execute(
            "SELECT started_at FROM busy_intervals ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]
        self.store._commit_locked()
        self.store._checkpoint_open_interval(started + 0.10)
        self.store._pending_ops.append(("INSERT INTO no_such_table VALUES (?)", (1,)))
        self.store._ops_applied = False
        self.store.flush()
        self.assertFalse(self.store._ops_applied)
        # Drop the poison op (it blocked the flush) and re-enter the
        # rolled-back state the next checkpoint must recover from
        self.store._pending_ops = [
            op for op in self.store._pending_ops if "no_such_table" not in op[0]
        ]
        self.store._ops_applied = False
        self.store._checkpoint_open_interval(started + 0.10)
        self.store.flush()
        busy = self.store._conn.execute("SELECT SUM(busy_seconds) FROM buckets").fetchone()[0]
        self.assertAlmostEqual(busy, 0.10, places=6)

    def test_lifecycle_commit_survives_failed_replay(self):
        # Deferred ops rolled back by a failed flush must be replayed
        # before lifecycle writes; a failing replay must not roll
        # back the new model session
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store._pending_ops.append(("INSERT INTO no_such_table VALUES (?)", (1,)))
        self.store._ops_applied = False
        self.store.record_model_load("m2")
        row = self.store._conn.execute(
            "SELECT id FROM model_sessions WHERE model = 'm2'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row[0], self.store._model_session_id)
        self.assertIn(("INSERT INTO no_such_table VALUES (?)", (1,)), self.store._pending_ops)

    def test_long_interval_hard_cap_flushes(self):
        # flush_max_records=0 with a long interval must still bound
        # memory: the hard cap flushes early instead of growing
        self.store.configure(
            True,
            Path(self.tmp.name) / "usage.sqlite3",
            flush_interval_seconds=3600.0,
            flush_max_records=0,
        )
        self.store.start_server()
        self.store.record_model_load("m1")
        for _ in range(100_000):
            self.store.begin_request()
            self.store.end_request()
            self._record()
        # The hard cap flushed early instead of growing unbounded
        self.assertLess(len(self.store._pending) + len(self.store._pending_ops), 100_000)
        self.store.flush()
        self.assertEqual(self.store.query("lifetime")["requests"], 100_000)

    def test_restart_closes_orphan_model_sessions(self):
        # A crash leaves a model session open; the next start_server
        # must close it instead of leaving it open forever
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store._conn.close()
        self.store._conn = None
        self.store.open()
        self.store.start_server()
        open_sessions = self.store._conn.execute(
            "SELECT COUNT(*) FROM model_sessions WHERE ended_at IS NULL"
        ).fetchone()[0]
        self.assertEqual(open_sessions, 0)

    def test_checkpoint_writes_are_buffered(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.begin_request()
        time.sleep(0.05)
        self.store._checkpoint_open_interval(time.time())
        self.assertGreater(len(self.store._pending_ops), 0)
        self.store.flush()
        self.assertEqual(len(self.store._pending_ops), 0)
        self.store.end_request()
        self.store.flush()
        self.assertEqual(len(self.store._pending_ops), 0)

    def test_series_since_start_counts_each_record_once(self):
        # DB read and pending snapshot must share one lock: a flush
        # between them would lose (or double-count) buffered records
        self.store.start_server()
        self.store.record_model_load("m1")
        for _ in range(20):
            self._record()
        self.store.flush()
        for _ in range(20):
            self._record()
        self.assertEqual(len(self.store._pending), 20)
        total = sum(p["input_tokens"] for p in self.store.series("since_server_start"))
        self.assertEqual(total, 40 * 1000)
        self.store.flush()
        total = sum(p["input_tokens"] for p in self.store.series("since_server_start"))
        self.assertEqual(total, 40 * 1000)

    def test_series_consistent_under_concurrent_flush(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        errors = []

        def writer():
            try:
                for _ in range(30):
                    self._record()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def flusher():
            try:
                for _ in range(20):
                    self.store.flush()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        def reader():
            try:
                for _ in range(20):
                    self.store.series("lifetime")
                    self.store.series("since_server_start")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            threading.Thread(target=writer),
            threading.Thread(target=writer),
            threading.Thread(target=flusher),
            threading.Thread(target=reader),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.store.flush()
        self.assertEqual(self.store.query("lifetime")["requests"], 60)
        self.assertEqual(sum(p["requests"] for p in self.store.series("lifetime")), 60)

    def test_time_filters_exclude_future_buffered_records(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        now = time.time()
        self._record(when=now)
        self._record(when=now + 3600)
        # Custom range ending now excludes the future record
        self.assertEqual(self.store.query("custom", start=now - 10, end=now + 1)["requests"], 1)
        self.store.flush()
        self.assertEqual(self.store.query("custom", start=now - 10, end=now + 1)["requests"], 1)

    def test_restart_closes_all_orphan_busy_intervals(self):
        # A crash can leave more than one busy interval open; restart
        # must close every one, not just the newest
        self.store.start_server()
        self.store.record_model_load("m1")
        self.store.begin_request()
        now = time.time()
        self.store._conn.execute(
            "INSERT INTO busy_intervals (model, started_at, checkpointed_until) VALUES (?, ?, ?)",
            ("m1", now - 10, now - 10),
        )
        self.store._conn.commit()
        self.store.start_server()
        open_count = self.store._conn.execute(
            "SELECT COUNT(*) FROM busy_intervals WHERE ended_at IS NULL"
        ).fetchone()[0]
        self.assertEqual(open_count, 0)

    def test_busy_seconds_in_range_uses_union_not_sum(self):
        # Overlapping intervals from different models must not be
        # double-counted when no model filter is given
        self.store.start_server()
        self.store.record_model_load("m1")
        now = time.time()
        self.store._conn.execute(
            "INSERT INTO busy_intervals (model, started_at, ended_at, checkpointed_until) "
            "VALUES (?, ?, ?, ?)",
            ("m1", now - 10, now, now - 10),
        )
        self.store._conn.execute(
            "INSERT INTO busy_intervals (model, started_at, ended_at, checkpointed_until) "
            "VALUES (?, ?, ?, ?)",
            ("m2", now - 5, now + 5, now - 5),
        )
        self.store._conn.commit()
        self.assertAlmostEqual(self.store._busy_seconds_in_range(0, now + 10, None), 15.0)
        self.assertAlmostEqual(self.store._busy_seconds_in_range(0, now + 10, "m1"), 10.0)

    def test_series_since_server_start_filters_by_model(self):
        self.store.start_server()
        self.store.record_model_load("m1")
        self._record(model="m1")
        self.store.record_model_load("m2")
        self._record(model="m2", input_tokens=2000)
        self.store.flush()
        total = sum(p["input_tokens"] for p in self.store.series("since_server_start", model="m1"))
        self.assertEqual(total, 1000)
        total = sum(p["input_tokens"] for p in self.store.series("since_server_start"))
        self.assertEqual(total, 3000)


if __name__ == "__main__":
    unittest.main()
