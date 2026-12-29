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
CREATE TABLE IF NOT EXISTS server_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at REAL NOT NULL,
    ended_at REAL
);
CREATE TABLE IF NOT EXISTS session_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    server_session_id INTEGER NOT NULL,
    model_session_id INTEGER,
    model TEXT NOT NULL,
    finished_at REAL NOT NULL,
    outcome TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_vram INTEGER NOT NULL DEFAULT 0,
    cached_ram INTEGER NOT NULL DEFAULT 0,
    cached_disk INTEGER NOT NULL DEFAULT 0,
    uncached INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    recomputed_prefill INTEGER NOT NULL DEFAULT 0,
    prefill_seconds REAL NOT NULL DEFAULT 0.0,
    gen_seconds REAL NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_session_records_server ON session_records (server_session_id);
CREATE INDEX IF NOT EXISTS idx_session_records_model ON session_records (model_session_id);
CREATE TABLE IF NOT EXISTS busy_intervals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    checkpointed_until REAL NOT NULL
);
"""

_BUCKET_COLUMNS = (
    "requests, failed, aborted, input_tokens, cached_vram, cached_ram, "
    "cached_disk, uncached, output_tokens, recomputed_prefill, "
    "prefill_seconds, gen_seconds, busy_seconds"
)


def _hour_bucket(epoch: float) -> int:
    return int(epoch // 3600) * 3600


def _interval_union(intervals: list[tuple[float, float]]) -> float:
    """Total length of the union of (start, end) intervals."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    cur_start, cur_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    return total + (cur_end - cur_start)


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
        "recomputed_prefill": 0,
        "prefill_seconds": 0.0,
        "gen_seconds": 0.0,
        "busy_seconds": 0.0,
    }


def _add_into(target: dict, row) -> None:
    for key, value in zip(_BUCKET_COLUMNS.split(", "), row, strict=False):
        target[key] += value


def _effective_busy(row) -> tuple:
    """Bucket row with the busy-time fallback applied per bucket.

    Buckets recorded before busy tracking carry ``busy_seconds == 0``
    although work was done; for those, fall back to the per-request sum
    of prefill + generation. Buckets with exact busy segments keep them,
    so mixed historical/exact ranges neither lose the historical part
    nor double-count the exact part.
    """
    if row[12] > 0:
        return row
    return row[:12] + (row[10] + row[11],)


class UsageStatsStore:
    """Thread-safe SQLite store for aggregated usage statistics."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._enabled = False
        self._warned = False
        self._server_session_id: Optional[int] = None
        self._model_session_id: Optional[int] = None
        self._active_requests = 0
        self._current_model: Optional[str] = None
        self._busy_interval_id: Optional[int] = None
        self._checkpoint_thread: Optional[threading.Thread] = None
        self._checkpoint_stop = threading.Event()

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> bool:
        with self._lock:
            if self._conn is not None:
                return True
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(_SCHEMA)
                # Migrate buckets created before recomputed_prefill / busy_seconds existed
                columns = [row[1] for row in conn.execute("PRAGMA table_info(buckets)").fetchall()]
                if "recomputed_prefill" not in columns:
                    conn.execute(
                        "ALTER TABLE buckets ADD COLUMN recomputed_prefill "
                        "INTEGER NOT NULL DEFAULT 0"
                    )
                if "busy_seconds" not in columns:
                    conn.execute(
                        "ALTER TABLE buckets ADD COLUMN busy_seconds REAL NOT NULL DEFAULT 0.0"
                    )
                conn.commit()
                self._conn = conn
                return True
            except Exception as exc:  # noqa: BLE001 - recording must not break serving
                if not self._warned:
                    logger.warning(f"Usage statistics database unavailable: {exc}")
                    self._warned = True
                return False

    def close(self) -> None:
        self._checkpoint_stop.set()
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

    # -- busy-time tracking --------------------------------------------------
    # Machine busy time is the union of active request intervals: the
    # first active request opens an interval, the last one closes it,
    # so parallel requests never inflate it. Only electricity costs
    # use it; token counts are always summed per request.

    def begin_request(self) -> None:
        """Mark one request as active (started prefill/generation)."""
        if not self._require():
            return
        with self._lock:
            self._active_requests += 1
            if self._active_requests == 1:
                self._open_busy_interval(time.time())
                self._ensure_checkpoint_thread()

    def end_request(self) -> None:
        """Mark one request as finished."""
        if not self._require():
            return
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            if self._active_requests == 0:
                self._close_busy_interval(time.time())

    def _open_busy_interval(self, now: float) -> None:
        cursor = self._conn.execute(
            "INSERT INTO busy_intervals (model, started_at, checkpointed_until) VALUES (?, ?, ?)",
            (self._current_model, now, now),
        )
        self._busy_interval_id = cursor.lastrowid

    def _add_busy_segment(self, start: float, end: float, model: Optional[str]) -> None:
        """Add [start, end] to busy_seconds, split at hour boundaries."""
        cursor = start
        while cursor < end:
            nxt = min(end, (int(cursor // 3600) + 1) * 3600)
            self._conn.execute(
                "INSERT INTO buckets (bucket_start, model, busy_seconds) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(bucket_start, model) DO UPDATE SET "
                "busy_seconds = busy_seconds + excluded.busy_seconds",
                (_hour_bucket(cursor), model or "unknown", nxt - cursor),
            )
            cursor = nxt

    def _checkpoint_open_interval(self, now: float) -> None:
        if self._busy_interval_id is None:
            return
        row = self._conn.execute(
            "SELECT model, checkpointed_until FROM busy_intervals WHERE id = ?",
            (self._busy_interval_id,),
        ).fetchone()
        if row and now > row[1]:
            self._add_busy_segment(row[1], now, row[0])
            self._conn.execute(
                "UPDATE busy_intervals SET checkpointed_until = ? WHERE id = ?",
                (now, self._busy_interval_id),
            )
            self._conn.commit()

    def _close_busy_interval(self, now: float) -> None:
        if self._busy_interval_id is None:
            return
        self._checkpoint_open_interval(now)
        self._conn.execute(
            "UPDATE busy_intervals SET ended_at = ? WHERE id = ?",
            (now, self._busy_interval_id),
        )
        self._conn.commit()
        self._busy_interval_id = None

    def _ensure_checkpoint_thread(self) -> None:
        if self._checkpoint_thread is not None and self._checkpoint_thread.is_alive():
            return
        self._checkpoint_stop.clear()

        def loop() -> None:
            while not self._checkpoint_stop.wait(30.0):
                try:
                    with self._lock:
                        if self._conn is not None:
                            self._checkpoint_open_interval(time.time())
                except Exception:  # noqa: BLE001 - checkpointing must not crash
                    pass

        self._checkpoint_thread = threading.Thread(
            target=loop, name="usage-stats-checkpoint", daemon=True
        )
        self._checkpoint_thread.start()

    def _busy_seconds_in_range(self, lo: float, hi: float, model: Optional[str]) -> float:
        if not self._require():
            return 0.0
        with self._lock:
            if model:
                rows = self._conn.execute(
                    "SELECT started_at, ended_at FROM busy_intervals "
                    "WHERE model = ? AND started_at < ? AND (ended_at IS NULL OR ended_at > ?)",
                    (model, hi, lo),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT started_at, ended_at FROM busy_intervals "
                    "WHERE started_at < ? AND (ended_at IS NULL OR ended_at > ?)",
                    (hi, lo),
                ).fetchall()
            now = time.time()
            return sum(
                min(ended or now, hi) - max(started, lo)
                for started, ended in rows
                if min(ended or now, hi) > max(started, lo)
            )

    # -- server / model lifecycle ------------------------------------------

    def start_server(self) -> None:
        """Record a fresh process start; 'since server start' views use it.

        Session records of the previous process are dropped: they exist
        only to answer exact since-start queries for the current run,
        while hourly buckets keep the long-term history.
        """
        if not self._require():
            return
        with self._lock:
            now = time.time()
            # Recover from a previous process: close any interval left
            # open by a crash at its last checkpoint, discarding at most
            # one checkpoint interval of unrecorded time
            row = self._conn.execute(
                "SELECT id, model, checkpointed_until FROM busy_intervals "
                "WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row:
                self._busy_interval_id = row[0]
                self._checkpoint_open_interval(row[2])
                self._conn.execute(
                    "UPDATE busy_intervals SET ended_at = ? WHERE id = ?",
                    (row[2], row[0]),
                )
                self._busy_interval_id = None
            self._active_requests = 0
            self._set_meta("server_start", repr(now))
            self._conn.execute(
                "UPDATE server_sessions SET ended_at = ? WHERE ended_at IS NULL", (now,)
            )
            cursor = self._conn.execute(
                "INSERT INTO server_sessions (started_at) VALUES (?)", (now,)
            )
            self._server_session_id = cursor.lastrowid
            self._model_session_id = None
            self._conn.execute("DELETE FROM session_records")
            self._conn.commit()

    def record_model_load(self, model: str) -> None:
        if not self._require() or not model:
            return
        with self._lock:
            now = time.time()
            # Attribute busy time to the newly loaded model
            if self._busy_interval_id is not None:
                self._close_busy_interval(now)
            self._current_model = model
            if self._active_requests > 0:
                self._open_busy_interval(now)
            self._set_meta("last_model_load", repr(now))
            self._set_meta("last_model", model)
            self._conn.execute(
                "UPDATE model_sessions SET ended_at = ? WHERE ended_at IS NULL", (now,)
            )
            cursor = self._conn.execute(
                "INSERT INTO model_sessions (model, started_at) VALUES (?, ?)",
                (model, now),
            )
            self._model_session_id = cursor.lastrowid
            # Keep only the newest session's records per model, so a
            # filtered "since model load" query can still show that
            # model's latest session after a switch. Records belonging
            # to the current server session must survive: "since server
            # start" aggregates across all model loads of the process.
            if self._server_session_id is not None:
                self._conn.execute(
                    "DELETE FROM session_records WHERE model_session_id IS NOT NULL "
                    "AND server_session_id != ? "
                    "AND model_session_id NOT IN "
                    "(SELECT MAX(id) FROM model_sessions GROUP BY model)",
                    (self._server_session_id,),
                )
            self._conn.commit()

    def record_model_unload(self) -> None:
        if not self._require():
            return
        with self._lock:
            if self._busy_interval_id is not None:
                self._close_busy_interval(time.time())
            self._current_model = None
            if self._active_requests > 0:
                self._open_busy_interval(time.time())
            row = self._conn.execute(
                "SELECT id FROM model_sessions WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE model_sessions SET ended_at = ? WHERE id = ?",
                    (time.time(), row[0]),
                )
                self._conn.commit()
            self._model_session_id = None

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
        recomputed_prefill: int = 0,
        when: Optional[float] = None,
    ) -> None:
        """Record one finished request. ``outcome`` is completed/failed/aborted."""
        if not self._require():
            return
        cached_total = max(0, cached_vram + cached_ram + cached_disk)
        if input_tokens < 0 or output_tokens < 0:
            return
        with self._lock:
            finished_at = when if when is not None else time.time()
            bucket = _hour_bucket(finished_at)
            self._conn.execute(
                f"INSERT INTO buckets (bucket_start, model, {_BUCKET_COLUMNS}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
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
                    int(recomputed_prefill or 0),
                    float(prefill_seconds or 0.0),
                    float(gen_seconds or 0.0),
                    0.0,  # busy_seconds is tracked separately
                ),
            )
            # Exact per-request record for the current sessions only;
            # pruned on the next server start or model load
            if self._server_session_id is not None:
                self._conn.execute(
                    "INSERT INTO session_records (server_session_id, model_session_id, "
                    "model, finished_at, outcome, input_tokens, cached_vram, cached_ram, "
                    "cached_disk, uncached, output_tokens, recomputed_prefill, "
                    "prefill_seconds, gen_seconds) VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        self._server_session_id,
                        self._model_session_id,
                        model or "unknown",
                        finished_at,
                        outcome,
                        int(input_tokens),
                        int(cached_vram),
                        int(cached_ram),
                        int(cached_disk),
                        max(0, int(input_tokens) - cached_total),
                        int(output_tokens),
                        int(recomputed_prefill or 0),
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
                    (_hour_bucket(start), end, model),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT {_BUCKET_COLUMNS} FROM buckets "
                    "WHERE bucket_start >= ? AND bucket_start < ?",
                    (_hour_bucket(start), end),
                ).fetchall()
            for row in rows:
                _add_into(totals, _effective_busy(row))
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
            return local_now.replace(
                day=1, hour=0, minute=0, second=0, microsecond=0
            ).timestamp(), now
        if period == "year":
            return local_now.replace(
                month=1, day=1, hour=0, minute=0, second=0, microsecond=0
            ).timestamp(), now
        if period == "lifetime":
            return 0.0, now
        return 0.0, now

    def _sum_session_records(
        self, session_kind: str, model: Optional[str]
    ) -> tuple[dict, float, float]:
        """Exact totals for the current server or model session.

        Uses per-request records with exact timestamps, so requests from
        an earlier session that share the same hourly bucket are never
        included. Returns (totals, session_start, now).
        """
        totals = _empty_totals()
        if not self._require():
            return totals, 0.0, time.time()
        with self._lock:
            if session_kind == "server":
                row = self._conn.execute(
                    "SELECT id, started_at FROM server_sessions "
                    "WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if not row:
                    return totals, 0.0, time.time()
                session_id, started = row
                if model:
                    rows = self._conn.execute(
                        "SELECT finished_at, input_tokens, cached_vram, cached_ram, cached_disk, "
                        "uncached, output_tokens, recomputed_prefill, prefill_seconds, "
                        "gen_seconds, outcome FROM session_records "
                        "WHERE server_session_id = ? AND finished_at >= ? AND model = ?",
                        (session_id, started, model),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT finished_at, input_tokens, cached_vram, cached_ram, cached_disk, "
                        "uncached, output_tokens, recomputed_prefill, prefill_seconds, "
                        "gen_seconds, outcome FROM session_records "
                        "WHERE server_session_id = ? AND finished_at >= ?",
                        (session_id, started),
                    ).fetchall()
            else:
                if model:
                    row = self._conn.execute(
                        "SELECT id, started_at FROM model_sessions WHERE model = ? "
                        "ORDER BY id DESC LIMIT 1",
                        (model,),
                    ).fetchone()
                else:
                    row = self._conn.execute(
                        "SELECT id, started_at FROM model_sessions ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                if not row:
                    return totals, 0.0, time.time()
                session_id, started = row
                rows = self._conn.execute(
                    "SELECT finished_at, input_tokens, cached_vram, cached_ram, cached_disk, "
                    "uncached, output_tokens, recomputed_prefill, prefill_seconds, "
                    "gen_seconds, outcome FROM session_records "
                    "WHERE model_session_id = ? AND finished_at >= ?",
                    (session_id, started),
                ).fetchall()
            intervals = []
            for row in rows:
                totals["input_tokens"] += row[1]
                totals["cached_vram"] += row[2]
                totals["cached_ram"] += row[3]
                totals["cached_disk"] += row[4]
                totals["uncached"] += row[5]
                totals["output_tokens"] += row[6]
                totals["recomputed_prefill"] += row[7]
                totals["prefill_seconds"] += row[8]
                totals["gen_seconds"] += row[9]
                if row[10] == "completed":
                    totals["requests"] += 1
                elif row[10] == "failed":
                    totals["failed"] += 1
                elif row[10] == "aborted":
                    totals["aborted"] += 1
                duration = row[8] + row[9]
                if duration > 0:
                    intervals.append((row[0] - duration, row[0]))
            # Machine busy time is the union of request intervals, so
            # parallel requests are not double-counted
            totals["busy_seconds"] = _interval_union(intervals)
        return totals, started, time.time()

    def query(
        self,
        period: str = "lifetime",
        model: Optional[str] = None,
        start: Optional[float] = None,
        end: Optional[float] = None,
    ) -> dict:
        """Totals for a period, plus derived weighted rates and hit rate."""
        if period in ("since_server_start", "since_model_load"):
            kind = "server" if period == "since_server_start" else "model"
            totals, lo, hi = self._sum_session_records(kind, model)
            # Prefer the persistent busy intervals; keep the union of
            # request durations computed from session records when no
            # intervals were tracked (e.g. requests recorded without
            # begin/end), so the busy figure never silently drops to 0
            interval_busy = self._busy_seconds_in_range(lo, hi, model)
            if interval_busy > 0 or totals["busy_seconds"] == 0:
                totals["busy_seconds"] = interval_busy
            totals["period_start"] = lo
            totals["period_end"] = hi
            return self._finalize_totals(totals)
        if start is not None and end is not None:
            lo, hi = start, end
        else:
            lo, hi = self.period_bounds(period)
        # Historical buckets without busy segments are handled per bucket
        # inside _sum_buckets via _effective_busy
        totals = self._sum_buckets(lo, hi, model)
        if totals["busy_seconds"] == 0 and totals["prefill_seconds"] + totals["gen_seconds"] > 0:
            # Historical buckets recorded before busy tracking: fall
            # back to the per-request sum, still marked as an estimate
            totals["busy_seconds"] = totals["prefill_seconds"] + totals["gen_seconds"]
        totals["period_start"] = lo
        totals["period_end"] = hi
        return self._finalize_totals(totals)

    @staticmethod
    def _finalize_totals(totals: dict) -> dict:
        totals["cached_total"] = (
            totals["cached_vram"] + totals["cached_ram"] + totals["cached_disk"]
        )
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
        totals["hit_rate"] = (
            totals["cached_total"] / totals["input_tokens"] if totals["input_tokens"] else None
        )
        totals["prefill_tps"] = (
            totals["uncached"] / totals["prefill_seconds"]
            if totals["prefill_seconds"] > 0
            else None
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
            # Exact per-request records for the current session, grouped
            # by the requested granularity
            if granularity is None:
                granularity = "hour"
            if not self._require():
                return []
            kind = "server" if period == "since_server_start" else "model"
            with self._lock:
                if kind == "server":
                    row = self._conn.execute(
                        "SELECT id, started_at FROM server_sessions "
                        "WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                    if not row:
                        return []
                    rows = self._conn.execute(
                        "SELECT finished_at, input_tokens, cached_vram, cached_ram, "
                        "cached_disk, uncached, output_tokens, recomputed_prefill, "
                        "prefill_seconds, gen_seconds, outcome FROM session_records "
                        "WHERE server_session_id = ? AND finished_at >= ?",
                        (row[0], row[1]),
                    ).fetchall()
                else:
                    if model:
                        row = self._conn.execute(
                            "SELECT id, started_at FROM model_sessions WHERE model = ? "
                            "ORDER BY id DESC LIMIT 1",
                            (model,),
                        ).fetchone()
                    else:
                        row = self._conn.execute(
                            "SELECT id, started_at FROM model_sessions ORDER BY id DESC LIMIT 1"
                        ).fetchone()
                    if not row:
                        return []
                    rows = self._conn.execute(
                        "SELECT finished_at, input_tokens, cached_vram, cached_ram, "
                        "cached_disk, uncached, output_tokens, recomputed_prefill, "
                        "prefill_seconds, gen_seconds, outcome FROM session_records "
                        "WHERE model_session_id = ? AND finished_at >= ?",
                        (row[0], row[1]),
                    ).fetchall()
            points: dict[int, dict] = {}
            for row in rows:
                key = _series_key(int(row[0]), granularity)
                point = points.setdefault(key, {"bucket_start": key, **_empty_totals()})
                point["input_tokens"] += row[1]
                point["cached_vram"] += row[2]
                point["cached_ram"] += row[3]
                point["cached_disk"] += row[4]
                point["uncached"] += row[5]
                point["output_tokens"] += row[6]
                point["recomputed_prefill"] += row[7]
                point["prefill_seconds"] += row[8]
                point["gen_seconds"] += row[9]
                if row[10] == "completed":
                    point["requests"] += 1
                elif row[10] == "failed":
                    point["failed"] += 1
                elif row[10] == "aborted":
                    point["aborted"] += 1
            result = []
            for key in sorted(points):
                point = points[key]
                point["cached_total"] = (
                    point["cached_vram"] + point["cached_ram"] + point["cached_disk"]
                )
                point["total_tokens"] = point["input_tokens"] + point["output_tokens"]
                # Busy time from the persistent busy intervals, clipped
                # to this interval, so chart costs match the totals.
                # Without tracked intervals, fall back to the per-request
                # sum for this interval only (never to a global zero).
                busy = self._busy_seconds_in_range(key, _series_end(key, granularity), model)
                point["busy_seconds"] = (
                    busy if busy > 0 else point["prefill_seconds"] + point["gen_seconds"]
                )
                result.append(point)
            return result
        if start is not None and end is not None:
            lo, hi = start, end
        else:
            lo, hi = self.period_bounds(period)
        if granularity is None:
            granularity = {"today": "hour", "week": "day", "month": "day", "year": "week"}.get(
                period, "day"
            )
        if not self._require():
            return []
        with self._lock:
            if model:
                rows = self._conn.execute(
                    f"SELECT bucket_start, {_BUCKET_COLUMNS} FROM buckets "
                    "WHERE bucket_start >= ? AND bucket_start < ? AND model = ? "
                    "ORDER BY bucket_start",
                    (_hour_bucket(lo), hi, model),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT bucket_start, {_BUCKET_COLUMNS} FROM buckets "
                    "WHERE bucket_start >= ? AND bucket_start < ? ORDER BY bucket_start",
                    (_hour_bucket(lo), hi),
                ).fetchall()
        points: dict[int, dict] = {}
        for row in rows:
            key = _series_key(row[0], granularity)
            point = points.setdefault(key, {"bucket_start": key, **_empty_totals()})
            _add_into(point, _effective_busy(row[1:]))
        result = []
        for key in sorted(points):
            point = points[key]
            point["cached_total"] = (
                point["cached_vram"] + point["cached_ram"] + point["cached_disk"]
            )
            point["total_tokens"] = point["input_tokens"] + point["output_tokens"]
            result.append(point)
        return result

    def models(self) -> list[dict]:
        """Per-model lifetime summary (kept for compatibility)."""
        return self.models_in_period("lifetime")

    def models_in_period(
        self,
        period: str = "lifetime",
        model: Optional[str] = None,
        start: Optional[float] = None,
        end: Optional[float] = None,
    ) -> list[dict]:
        """Per-model statistics restricted to the selected period.

        Token totals come from query(), so since_* periods use exact
        session records and bucket periods use hourly buckets. Load
        counts and loaded time use model_sessions clipped to the
        period bounds, so a session spanning a boundary contributes
        only its overlapping part. For since_model_load each model is
        measured from its own latest load.
        """
        if not self._require():
            return []
        now = time.time()
        if period == "since_server_start":
            lo, hi = self._current_server_session_bounds(now)
        elif period == "since_model_load":
            lo, hi = 0.0, now  # replaced per model below
        elif start is not None and end is not None:
            lo, hi = start, end
        else:
            lo, hi = self.period_bounds(period)
        names = [model] if model else self.models_for_period(period, start, end)
        out = []
        for name in sorted(set(names)):
            if period == "since_model_load":
                lo, hi = self._latest_model_session_bounds(name, now)
            totals = self.query(period, name, start, end)
            with self._lock:
                sessions = self._conn.execute(
                    "SELECT started_at, ended_at FROM model_sessions "
                    "WHERE model = ? AND started_at <= ? AND (ended_at IS NULL OR ended_at >= ?)",
                    (name, hi, lo),
                ).fetchall()
            loaded = sum(
                max(0.0, min(ended or now, hi) - max(started, lo)) for started, ended in sessions
            )
            out.append(
                {
                    "model": name,
                    "loads": len(sessions),
                    "loaded_seconds": loaded,
                    "inference_seconds": totals["prefill_seconds"] + totals["gen_seconds"],
                    "busy_seconds": totals.get("busy_seconds", 0.0),
                    "requests": totals["requests"],
                    "failed": totals["failed"],
                    "aborted": totals["aborted"],
                    "input_tokens": totals["input_tokens"],
                    "cached_total": totals["cached_total"],
                    "output_tokens": totals["output_tokens"],
                    "prefill_tps": totals["prefill_tps"],
                    "gen_tps": totals["gen_tps"],
                }
            )
        return out

    def _current_server_session_bounds(self, now: float) -> tuple[float, float]:
        if not self._require():
            return 0.0, now
        with self._lock:
            row = self._conn.execute(
                "SELECT started_at FROM server_sessions WHERE ended_at IS NULL "
                "ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return (float(row[0]) if row else 0.0), now

    def _latest_model_session_bounds(self, model: str, now: float) -> tuple[float, float]:
        if not self._require():
            return 0.0, now
        with self._lock:
            row = self._conn.execute(
                "SELECT started_at FROM model_sessions WHERE model = ? ORDER BY id DESC LIMIT 1",
                (model,),
            ).fetchone()
        return (float(row[0]) if row else 0.0), now

    def latest_model_session_model(self) -> Optional[str]:
        """Model of the most recent model load, or None if never loaded."""
        if not self._require():
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT model FROM model_sessions ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return row[0] if row else None

    def models_for_period(
        self,
        period: str = "lifetime",
        start: Optional[float] = None,
        end: Optional[float] = None,
    ) -> list[str]:
        """Distinct models with records in the period (for per-model costs)."""
        if not self._require():
            return []
        with self._lock:
            if period in ("since_server_start", "since_model_load"):
                return [
                    r[0]
                    for r in self._conn.execute(
                        "SELECT DISTINCT model FROM session_records"
                    ).fetchall()
                ]
            if start is not None and end is not None:
                lo, hi = start, end
            else:
                lo, hi = self.period_bounds(period)
            return [
                r[0]
                for r in self._conn.execute(
                    "SELECT DISTINCT model FROM buckets "
                    "WHERE bucket_start >= ? AND bucket_start < ?",
                    (_hour_bucket(lo), hi),
                ).fetchall()
            ]

    def first_record(self) -> Optional[float]:
        if not self._require():
            return None
        with self._lock:
            row = self._conn.execute("SELECT MIN(bucket_start) FROM buckets").fetchone()
            return float(row[0]) if row and row[0] is not None else None


def _series_key(epoch: int, granularity: str) -> int:
    # Local wall-clock fields via time.localtime, then time.mktime re-derives
    # the UTC offset for the target wall time (DST-safe; datetime.replace
    # would keep the source offset on fixed-offset local timezones)
    lt = time.localtime(epoch)
    if granularity == "hour":
        fields = (lt.tm_year, lt.tm_mon, lt.tm_mday, lt.tm_hour, 0, 0, 0, 0, -1)
    elif granularity == "week":
        monday = lt.tm_mday - lt.tm_wday  # tm_wday: Monday=0 .. Sunday=6
        fields = (lt.tm_year, lt.tm_mon, monday, 0, 0, 0, 0, 0, -1)
    elif granularity == "month":
        fields = (lt.tm_year, lt.tm_mon, 1, 0, 0, 0, 0, 0, -1)
    elif granularity == "quarter":
        fields = (lt.tm_year, ((lt.tm_mon - 1) // 3) * 3 + 1, 1, 0, 0, 0, 0, 0, -1)
    elif granularity == "year":
        fields = (lt.tm_year, 1, 1, 0, 0, 0, 0, 0, -1)
    else:
        fields = (lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1)
    return int(time.mktime(fields))


def _series_end(key: int, granularity: str) -> int:
    """Exclusive end of the interval starting at a series key."""
    lt = time.localtime(key)
    if granularity == "hour":
        fields = (lt.tm_year, lt.tm_mon, lt.tm_mday, lt.tm_hour + 1, 0, 0, 0, 0, -1)
    elif granularity == "week":
        fields = (lt.tm_year, lt.tm_mon, lt.tm_mday + 7, 0, 0, 0, 0, 0, -1)
    elif granularity == "month":
        fields = (lt.tm_year, lt.tm_mon + 1, 1, 0, 0, 0, 0, 0, -1)
    elif granularity == "quarter":
        fields = (lt.tm_year, lt.tm_mon + 3, 1, 0, 0, 0, 0, 0, -1)
    elif granularity == "year":
        fields = (lt.tm_year + 1, 1, 1, 0, 0, 0, 0, 0, -1)
    else:
        fields = (lt.tm_year, lt.tm_mon, lt.tm_mday + 1, 0, 0, 0, 0, 0, -1)
    return int(time.mktime(fields))


def _complete_price_set(values) -> Optional[tuple[float, float, float]]:
    """Return the (input, cached, output) triple only if all three are set."""
    if all(v is not None for v in values):
        return tuple(float(v) for v in values)
    return None


def _api_prices(settings, model: Optional[str]) -> Optional[tuple[float, float, float]]:
    """Complete (input, cached, output) prices per million for a model.

    A per-model override wins when it is complete; otherwise the global
    prices apply when they are complete. Partial price sets yield None,
    so no misleading partial estimate is produced.
    """
    overrides = getattr(settings, "api_prices", None) or {}
    entry = overrides.get(model) if model else None
    if entry is not None:
        complete = _complete_price_set(
            (
                getattr(entry, "input_per_million", None),
                getattr(entry, "cached_per_million", None),
                getattr(entry, "output_per_million", None),
            )
        )
        if complete is not None:
            return complete
    return _complete_price_set(
        (
            getattr(settings, "api_price_input_per_million", None),
            getattr(settings, "api_price_cached_per_million", None),
            getattr(settings, "api_price_output_per_million", None),
        )
    )


def estimate_costs(totals: dict, settings, model: Optional[str] = None) -> dict:
    """Estimated electricity and hypothetical API costs. Estimates only.

    Electricity uses the overlap-free busy time (union of active request
    intervals, per-bucket fallback to the prefill + generation sum for
    historical buckets) at the configured average draw; it is None
    unless both power_watts and electricity_price_per_kwh are
    configured. API cost prices uncached
    input, cached input and output separately, per million tokens, using
    the per-model override when one is configured for ``model``; it is
    None unless a complete price set applies.
    """
    # Session queries supply the de-duplicated union of request
    # intervals; bucket queries only know the per-request sum
    busy_seconds = totals.get(
        "busy_seconds",
        totals.get("prefill_seconds", 0.0) + totals.get("gen_seconds", 0.0),
    )
    if settings.power_watts is not None and settings.electricity_price_per_kwh is not None:
        kwh = busy_seconds / 3600.0 * settings.power_watts / 1000.0
        electricity = kwh * settings.electricity_price_per_kwh
    else:
        kwh = None
        electricity = None
    cached_total = (
        totals.get("cached_vram", 0) + totals.get("cached_ram", 0) + totals.get("cached_disk", 0)
    )
    prices = _api_prices(settings, model)
    if prices is not None:
        p_input, p_cached, p_output = prices
        api = (
            totals.get("uncached", 0) * p_input
            + cached_total * p_cached
            + totals.get("output_tokens", 0) * p_output
        ) / 1_000_000.0
    else:
        api = None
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
