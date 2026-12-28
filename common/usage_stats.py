"""Persistent usage statistics for the status page.

Counts are recorded once per finished request, at the point the backend
already assembles its finish chunk, so nothing is written per generated
token and no prompt or response text is ever stored. Records are aggregated
into hourly buckets keyed by model, which bounds the table size regardless
of request volume and makes every period view (today, week, month, year,
lifetime, custom) a plain sum over buckets.

The store is disabled unless ``statistics.enabled`` is set in config.yml.
When disabled, every entry point is a no-op, so the inference path pays
only a flag check. Recording failures never break generation: errors are
logged once and the request proceeds.

Cache-hit figures are always derived from the cumulative token counts, never
from averaging per-request hit rates.
"""

import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from loguru import logger

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS buckets (
    bucket_start INTEGER NOT NULL,
    model TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    aborted INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_vram INTEGER NOT NULL DEFAULT 0,
    cached_ram INTEGER NOT NULL DEFAULT 0,
    cached_disk INTEGER NOT NULL DEFAULT 0,
    uncached INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    prefill_seconds REAL NOT NULL DEFAULT 0.0,
    gen_seconds REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (bucket_start, model)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS model_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL
);
CREATE INDEX IF NOT EXISTS idx_sessions_model ON model_sessions (model);
"""

_BUCKET_COLUMNS = (
    "requests, failed, aborted, input_tokens, cached_vram, cached_ram, "
    "cached_disk, uncached, output_tokens, prefill_seconds, gen_seconds"
)


def _hour_bucket(epoch: float) -> int:
    return int(epoch // 3600) * 3600


def _empty_totals() -> dict:
    return {
        "requests": 0,
        "failed": 0,
        "aborted": 0,
        "input_tokens": 0,
        "cached_vram": 0,
        "cached_ram": 0,
        "cached_disk": 0,
        "uncached": 0,
        "output_tokens": 0,
        "prefill_seconds": 0.0,
        "gen_seconds": 0.0,
    }


def _add_into(target: dict, row) -> None:
    for key, value in zip(_BUCKET_COLUMNS.split(", "), row):
        target[key] += value


class UsageStatsStore:
    """Thread-safe SQLite store for aggregated usage statistics."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._enabled = False
        self._warned = False

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> bool:
        with self._lock:
            if self._conn is not None:
                return True
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(
                    str(self.db_path), check_same_thread=False, timeout=10.0
                )
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(_SCHEMA)
                conn.commit()
                self._conn = conn
                return True
            except Exception as exc:  # noqa: BLE001 - recording must not break serving
                if not self._warned:
                    logger.warning(f"Usage statistics database unavailable: {exc}")
                    self._warned = True
                return False

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:  # noqa: BLE001
                    pass
                self._conn = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def configure(self, enabled: bool, db_path: str | Path) -> None:
        """Apply the statistics section of config.yml. Safe to call repeatedly."""
        with self._lock:
            if self._enabled and not enabled:
                self.close()
            self._enabled = bool(enabled)
            if self.db_path != Path(db_path):
                self.close()
                self.db_path = Path(db_path)
            if self._enabled and self._conn is None:
                self.open()

    def _require(self) -> bool:
        if not self._enabled:
            return False
        if self._conn is None:
            return self.open()
        return True

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def _get_meta(self, key: str) -> Optional[str]:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    # -- server / model lifecycle ------------------------------------------

    def start_server(self) -> None:
        """Record a fresh process start; 'since server start' views use it."""
        if not self._require():
            return
        with self._lock:
            now = time.time()
            self._set_meta("server_start", repr(now))
            self._conn.commit()

    def record_model_load(self, model: str) -> None:
        if not self._require() or not model:
            return
        with self._lock:
            now = time.time()
            self._set_meta("last_model_load", repr(now))
            self._set_meta("last_model", model)
            self._conn.execute(
                "INSERT INTO model_sessions (model, started_at) VALUES (?, ?)",
                (model, now),
            )
            self._conn.commit()

    def record_model_unload(self) -> None:
        if not self._require():
            return
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM model_sessions WHERE ended_at IS NULL "
                "ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE model_sessions SET ended_at = ? WHERE id = ?",
                    (time.time(), row[0]),
                )
                self._conn.commit()

    # -- request recording ---------------------------------------------------

    def record_request(
        self,
        model: str,
        outcome: str,
        input_tokens: int,
        cached_vram: int,
        cached_ram: int,
        cached_disk: int,
        output_tokens: int,
        prefill_seconds: float,
        gen_seconds: float,
        when: Optional[float] = None,
    ) -> None:
        """Record one finished request. ``outcome`` is completed/failed/aborted."""
        if not self._require():
            return
        cached_total = max(0, cached_vram + cached_ram + cached_disk)
        if input_tokens < 0 or output_tokens < 0:
            return
        with self._lock:
            bucket = _hour_bucket(when if when is not None else time.time())
            self._conn.execute(
                f"INSERT INTO buckets (bucket_start, model, {_BUCKET_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(bucket_start, model) DO UPDATE SET "
                + ", ".join(f"{c} = {c} + excluded.{c}" for c in _BUCKET_COLUMNS.split(", ")),
                (
                    bucket,
                    model or "unknown",
                    1 if outcome == "completed" else 0,
                    1 if outcome == "failed" else 0,
                    1 if outcome == "aborted" else 0,
                    int(input_tokens),
                    int(cached_vram),
                    int(cached_ram),
                    int(cached_disk),
                    max(0, int(input_tokens) - cached_total),
                    int(output_tokens),
                    float(prefill_seconds or 0.0),
                    float(gen_seconds or 0.0),
                ),
            )
            self._conn.commit()

    # -- queries ---------------------------------------------------------------

    def _sum_buckets(self, start: float, end: float, model: Optional[str]) -> dict:
        totals = _empty_totals()
        if not self._require():
            return totals
        with self._lock:
            if model:
                rows = self._conn.execute(
                    f"SELECT {_BUCKET_COLUMNS} FROM buckets "
                    "WHERE bucket_start >= ? AND bucket_start < ? AND model = ?",
                    (_hour_bucket(start), _hour_bucket(end) + 3600, model),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT {_BUCKET_COLUMNS} FROM buckets "
                    "WHERE bucket_start >= ? AND bucket_start < ?",
                    (_hour_bucket(start), _hour_bucket(end) + 3600),
                ).fetchall()
            for row in rows:
                _add_into(totals, row)
        return totals

    def period_bounds(self, period: str, now: Optional[float] = None) -> tuple[float, float]:
        """(start, end) epoch bounds for a named period, in local time."""
        now = now if now is not None else time.time()
        local_now = datetime.fromtimestamp(now).astimezone()
        if period == "today":
            start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
            return start.timestamp(), now
        if period == "week":
            start = (local_now - timedelta(days=local_now.weekday())).replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            return start.timestamp(), now
        if period == "month":
            return local_now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp(), now
        if period == "year":
            return local_now.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0).timestamp(), now
        if period == "lifetime":
            return 0.0, now
        return 0.0, now

    def query(
        self,
        period: str = "lifetime",
        model: Optional[str] = None,
        start: Optional[float] = None,
        end: Optional[float] = None,
    ) -> dict:
        """Totals for a period, plus derived weighted rates and hit rate."""
        if period == "since_server_start":
            stored = self._get_meta("server_start") if self._require() else None
            lo = float(stored) if stored else 0.0
            hi = time.time()
        elif period == "since_model_load":
            stored = self._get_meta("last_model_load") if self._require() else None
            lo = float(stored) if stored else 0.0
            hi = time.time()
        elif start is not None and end is not None:
            lo, hi = start, end
        else:
            lo, hi = self.period_bounds(period)
        totals = self._sum_buckets(lo, hi, model)
        totals["period_start"] = lo
        totals["period_end"] = hi
        totals["cached_total"] = totals["cached_vram"] + totals["cached_ram"] + totals["cached_disk"]
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
        totals["hit_rate"] = (
            totals["cached_total"] / totals["input_tokens"] if totals["input_tokens"] else None
        )
        totals["prefill_tps"] = (
            totals["uncached"] / totals["prefill_seconds"] if totals["prefill_seconds"] > 0 else None
        )
        totals["gen_tps"] = (
            totals["output_tokens"] / totals["gen_seconds"] if totals["gen_seconds"] > 0 else None
        )
        return totals

    def series(
        self,
        period: str = "lifetime",
        model: Optional[str] = None,
        start: Optional[float] = None,
        end: Optional[float] = None,
        granularity: Optional[str] = None,
    ) -> list[dict]:
        """Aggregated history points for charts.

        Granularity defaults to the period: hour for today, day for week and
        month, week for year, day for lifetime/custom.
        """
        if period in ("since_server_start", "since_model_load"):
            meta_key = "server_start" if period == "since_server_start" else "last_model_load"
            stored = self._get_meta(meta_key) if self._require() else None
            lo = float(stored) if stored else 0.0
            hi = time.time()
        elif start is not None and end is not None:
            lo, hi = start, end
        else:
            lo, hi = self.period_bounds(period)
        if granularity is None:
            granularity = {"today": "hour", "week": "day", "month": "day", "year": "week"}.get(period, "day")
        if not self._require():
            return []
        with self._lock:
            if model:
                rows = self._conn.execute(
                    f"SELECT bucket_start, {_BUCKET_COLUMNS} FROM buckets "
                    "WHERE bucket_start >= ? AND bucket_start < ? AND model = ? ORDER BY bucket_start",
                    (_hour_bucket(lo), _hour_bucket(hi) + 3600, model),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT bucket_start, {_BUCKET_COLUMNS} FROM buckets "
                    "WHERE bucket_start >= ? AND bucket_start < ? ORDER BY bucket_start",
                    (_hour_bucket(lo), _hour_bucket(hi) + 3600),
                ).fetchall()
        points: dict[int, dict] = {}
        for row in rows:
            key = _series_key(row[0], granularity)
            point = points.setdefault(key, {"bucket_start": key, **_empty_totals()})
            _add_into(point, row[1:])
        result = []
        for key in sorted(points):
            point = points[key]
            point["cached_total"] = point["cached_vram"] + point["cached_ram"] + point["cached_disk"]
            point["total_tokens"] = point["input_tokens"] + point["output_tokens"]
            result.append(point)
        return result

    def models(self) -> list[dict]:
        """Per-model lifetime summary: loads, loaded time, inference time, speeds."""
        if not self._require():
            return []
        with self._lock:
            names = [
                r[0]
                for r in self._conn.execute(
                    "SELECT DISTINCT model FROM buckets UNION SELECT DISTINCT model FROM model_sessions"
                ).fetchall()
            ]
            now = time.time()
            out = []
            for name in sorted(names):
                totals = self._sum_buckets(0.0, now, name)
                sessions = self._conn.execute(
                    "SELECT started_at, ended_at FROM model_sessions WHERE model = ?", (name,)
                ).fetchall()
                loaded = sum((ended or now) - started for started, ended in sessions)
                out.append(
                    {
                        "model": name,
                        "loads": len(sessions),
                        "loaded_seconds": loaded,
                        "inference_seconds": totals["prefill_seconds"] + totals["gen_seconds"],
                        "requests": totals["requests"],
                        "failed": totals["failed"],
                        "aborted": totals["aborted"],
                        "input_tokens": totals["input_tokens"],
                        "cached_total": totals["cached_vram"] + totals["cached_ram"] + totals["cached_disk"],
                        "output_tokens": totals["output_tokens"],
                        "prefill_tps": totals["uncached"] / totals["prefill_seconds"]
                        if totals["prefill_seconds"] > 0
                        else None,
                        "gen_tps": totals["output_tokens"] / totals["gen_seconds"]
                        if totals["gen_seconds"] > 0
                        else None,
                    }
                )
        return out

    def first_record(self) -> Optional[float]:
        if not self._require():
            return None
        with self._lock:
            row = self._conn.execute("SELECT MIN(bucket_start) FROM buckets").fetchone()
            return float(row[0]) if row and row[0] is not None else None


def _series_key(epoch: int, granularity: str) -> int:
    dt = datetime.fromtimestamp(epoch).astimezone()
    if granularity == "hour":
        return int(dt.replace(minute=0, second=0, microsecond=0).timestamp())
    if granularity == "week":
        monday = dt - timedelta(days=dt.weekday())
        return int(monday.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    if granularity == "month":
        return int(dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp())
    return int(dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())


def estimate_costs(totals: dict, settings) -> dict:
    """Estimated electricity and hypothetical API costs. Estimates only.

    Electricity uses the recorded busy inference time (prefill + generation)
    at the configured average draw. API cost prices uncached input, cached
    input and output separately, per million tokens.
    """
    busy_seconds = totals.get("prefill_seconds", 0.0) + totals.get("gen_seconds", 0.0)
    kwh = busy_seconds / 3600.0 * (settings.power_watts or 0.0) / 1000.0
    electricity = kwh * (settings.electricity_price_per_kwh or 0.0)
    cached_total = totals.get("cached_vram", 0) + totals.get("cached_ram", 0) + totals.get("cached_disk", 0)
    api = (
        totals.get("uncached", 0) * (settings.api_price_input_per_million or 0.0)
        + cached_total * (settings.api_price_cached_per_million or 0.0)
        + totals.get("output_tokens", 0) * (settings.api_price_output_per_million or 0.0)
    ) / 1_000_000.0
    return {
        "electricity_cost": electricity,
        "electricity_kwh": kwh,
        "busy_seconds": busy_seconds,
        "api_cost": api,
        "estimate": True,
    }


def _default_db_path() -> Path:
    return Path(__file__).resolve().parents[1] / "stats" / "usage.sqlite3"


# Process-wide singleton, configured from config.yml at startup.
usage_stats = UsageStatsStore(_default_db_path())


def apply_config() -> None:
    """Configure the singleton from the loaded TabbyConfig. Safe to call repeatedly."""
    try:
        from common.tabby_config import config

        stats_cfg = config.statistics
        usage_stats.configure(stats_cfg.enabled, stats_cfg.db_path or _default_db_path())
    except Exception as exc:  # noqa: BLE001 - statistics must never block startup
        logger.warning(f"Usage statistics configuration failed: {exc}")
