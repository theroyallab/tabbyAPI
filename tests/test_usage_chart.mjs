// Node unit tests for the usage chart helpers (no DOM).
// Run with: node --test tests/test_usage_chart.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  derivedMetrics,
  drillTarget,
  fmtAxis,
  fmtCount,
  fmtDuration,
  granularityForSpan,
  intervalCosts,
  intervalLabel,
  intervalSequence,
  intervalTitle,
  niceTicks,
  thinStride,
} from "../endpoints/ui/static/usage_chart.js";

const DAY = 86400000;
const HOUR = 3600000;

test("granularityForSpan follows the lifetime rules", () => {
  assert.equal(granularityForSpan(23 * HOUR), "hour");
  assert.equal(granularityForSpan(24 * HOUR), "hour");
  assert.equal(granularityForSpan(25 * HOUR), "day");
  assert.equal(granularityForSpan(31 * DAY), "day");
  assert.equal(granularityForSpan(32 * DAY), "week");
  assert.equal(granularityForSpan(90 * DAY), "week");
  assert.equal(granularityForSpan(91 * DAY), "month");
  assert.equal(granularityForSpan(2 * 365 * DAY), "month");
  assert.equal(granularityForSpan(2 * 365 * DAY + DAY), "quarter");
  assert.equal(granularityForSpan(5 * 365 * DAY), "quarter");
  assert.equal(granularityForSpan(5 * 365 * DAY + DAY), "year");
});

test("drillTarget steps down one level", () => {
  assert.equal(drillTarget("year"), "month");
  assert.equal(drillTarget("quarter"), "month");
  assert.equal(drillTarget("month"), "day");
  assert.equal(drillTarget("week"), "day");
  assert.equal(drillTarget("day"), "hour");
  assert.equal(drillTarget("hour"), null);
});

test("intervalSequence covers a full day in hours", () => {
  const start = new Date(2026, 0, 15, 0, 0).getTime() / 1000;
  const end = new Date(2026, 0, 16, 0, 0).getTime() / 1000;
  const seq = intervalSequence(start, end, "hour");
  assert.equal(seq.length, 24);
  assert.equal(seq[0].start, start);
  assert.equal(seq[23].end, end);
});

test("intervalSequence weeks start on Monday", () => {
  // 2026-01-15 is a Thursday; the week interval starts Monday 2026-01-12
  const start = new Date(2026, 0, 15, 12, 0).getTime() / 1000;
  const end = new Date(2026, 0, 16, 12, 0).getTime() / 1000;
  const seq = intervalSequence(start, end, "week");
  assert.equal(new Date(seq[0].start * 1000).getDay(), 1);
  assert.equal(seq.length, 1);
});

test("intervalSequence months align to calendar months", () => {
  const start = new Date(2026, 0, 15).getTime() / 1000;
  const end = new Date(2026, 2, 15).getTime() / 1000;
  const seq = intervalSequence(start, end, "month");
  assert.deepEqual(seq.map((s) => new Date(s.start * 1000).getMonth()), [0, 1, 2]);
});

test("intervalSequence quarters align to calendar quarters", () => {
  const start = new Date(2026, 1, 15).getTime() / 1000;
  const end = new Date(2026, 4, 15).getTime() / 1000;
  const seq = intervalSequence(start, end, "quarter");
  assert.deepEqual(seq.map((s) => new Date(s.start * 1000).getMonth()), [0, 3]);
});

test("niceTicks scales to k/M/B magnitudes", () => {
  assert.equal(fmtAxis(1500), "1.5k");
  assert.equal(fmtAxis(2_400_000), "2.4M");
  assert.equal(fmtAxis(1_860_000_000), "1.9B");
  const { ticks, top } = niceTicks(1_860_000_000, 4);
  assert.ok(top >= 1_860_000_000);
  assert.ok(ticks.length <= 6);
});

test("fmtAxis and fmtCount cover T and Q tiers", () => {
  assert.equal(fmtAxis(1e12), "1T");
  assert.equal(fmtAxis(2.5e12), "2.5T");
  assert.equal(fmtAxis(1e15), "1Q");
  assert.equal(fmtAxis(3.2e15), "3.2Q");
  assert.equal(fmtAxis(999_000_000_000), "999B");
  assert.equal(fmtCount(999), "999");
  assert.equal(fmtCount(12_345), "12.3k");
  assert.equal(fmtCount(1_000_000), "1.00M");
  assert.equal(fmtCount(1.5e12), "1.50T");
  assert.equal(fmtCount(2.5e15), "2.50Q");
  assert.equal(fmtCount(null), "–");
});

test("thinStride thins labels without dropping data", () => {
  assert.equal(thinStride(24, 12), 2);
  assert.equal(thinStride(10, 12), 1);
  assert.equal(thinStride(100, 10), 10);
});

test("derivedMetrics weights rates from cumulative sums", () => {
  const d = derivedMetrics({
    input_tokens: 1000, cached_vram: 600, cached_ram: 200, cached_disk: 0,
    uncached: 200, output_tokens: 50, prefill_seconds: 0.5, gen_seconds: 1.0,
    requests: 1, failed: 1, aborted: 1,
  });
  assert.equal(d.hitRate, 0.8);
  assert.equal(d.prefillTps, 400);
  assert.equal(d.genTps, 50);
  assert.equal(d.requests, 3);
});

test("intervalCosts uses configured prices only", () => {
  const settings = {
    power_watts: 300, electricity_price_per_kwh: 0.35,
    api_price_input_per_million: 3.0, api_price_cached_per_million: 0.3,
    api_price_output_per_million: 15.0,
  };
  const c = intervalCosts({ uncached: 1_000_000, cached_vram: 500_000, cached_ram: 500_000, cached_disk: 0, output_tokens: 100_000, prefill_seconds: 3600, gen_seconds: 0 }, settings);
  assert.ok(Math.abs(c.electricity - 0.105) < 1e-9);
  assert.ok(Math.abs(c.api - 4.8) < 1e-9);
  assert.equal(intervalCosts({}, {}), null);
});

test("fmtAxis formats metric-specific units", () => {
  assert.equal(fmtAxis(0.68, "hit_rate"), "68%");
  assert.equal(fmtAxis(1, "hit_rate"), "100%");
  assert.equal(fmtAxis(45, "inference_seconds"), "45s");
  assert.equal(fmtAxis(3725, "inference_seconds"), "1h 02m");
  assert.equal(fmtAxis(45, "busy_seconds"), "45s");
  assert.equal(fmtAxis(3725, "busy_seconds"), "1h 02m");
  assert.equal(fmtAxis(1.38, "electricity"), "1.38");
  assert.equal(fmtAxis(846.4, "gen_tps"), "846");
  assert.equal(fmtAxis(68.3, "gen_tps"), "68.3");
  assert.equal(fmtAxis(100, "requests"), "100");
});

test("intervalCosts prefers persistent busy_seconds", () => {
  const settings = {
    power_watts: 400, electricity_price_per_kwh: 0.30,
    api_price_input_per_million: 3.0, api_price_cached_per_million: 0.3,
    api_price_output_per_million: 15.0,
  };
  // 17.5h of summed request time but only 4.607h of busy time
  const c = intervalCosts({ prefill_seconds: 63000, gen_seconds: 0, busy_seconds: 16585.2,
    uncached: 0, cached_vram: 0, cached_ram: 0, cached_disk: 0, output_tokens: 0 }, settings);
  // 16585.2s * 0.4kW / 3600 = 1.842 kWh (not the 7.0 kWh request sum)
  assert.ok(Math.abs(c.kwh - 1.842) < 0.01);
  assert.ok(Math.abs(c.electricity - 0.55) < 0.01);
  // Historical points without busy_seconds fall back to the sum
  const legacy = intervalCosts({ prefill_seconds: 3600, gen_seconds: 0 }, settings);
  assert.ok(Math.abs(legacy.kwh - 0.4) < 1e-9);
});

test("interval labels and titles are local-time based", () => {
  const hour = new Date(2026, 0, 15, 9, 0).getTime() / 1000;
  assert.equal(intervalLabel(hour, "hour"), "09:00");
  assert.match(intervalTitle(hour, "hour"), /09:00/);
  const month = new Date(2026, 2, 1).getTime() / 1000;
  assert.equal(intervalLabel(month, "month"), "Mar");
});
