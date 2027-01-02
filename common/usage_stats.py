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
        # RAM write buffer: request records are captured in memory and
        # flushed to SQLite in one transaction, so the dashboard always
        # sees live data without paying one commit per request.
        # Busy-interval writes are executed immediately (same
        # connection, so reads see them live) but not committed;
        # _pending_ops remembers them so a failed flush can replay
        # them after rollback. Only the flush commits.
        self._pending: list[dict] = []
        self._pending_ops: list[tuple[str, tuple]] = []
        # Whether every entry in _pending_ops is already executed in
        # the current transaction (False after a failed flush rolled
        # them back; the next write or flush re-executes them)
        self._ops_applied = True
        self._flush_interval = 5.0
        self._flush_max_records = 1000
        self._flush_thread: Optional[threading.Thread] = None
        self._flush_stop = threading.Event()
        self._flush_generation = 0
        self._flush_error_warned = False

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
        self._flush_stop.set()
        with self._lock:
            # Persist everything still buffered before shutting down
            self._flush_locked()
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:  # noqa: BLE001
                    pass
                self._conn = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def configure(
        self,
        enabled: bool,
        db_path: str | Path,
        flush_interval_seconds: float = 5.0,
        flush_max_records: int = 1000,
    ) -> None:
        """Apply the statistics section of config.yml. Safe to call repeatedly."""
        with self._lock:
            if self._enabled and not enabled:
                self.close()
            self._enabled = bool(enabled)
            # None means "not configured": fall back to the defaults,
            # not to immediate persistence / disabled count trigger
            self._flush_interval = (
                5.0 if flush_interval_seconds is None else max(0.0, float(flush_interval_seconds))
            )
            self._flush_max_records = (
                1000 if flush_max_records is None else max(0, int(flush_max_records))
            )
            if self.db_path != Path(db_path):
                self.close()
                # Buffers still unpersisted after close() belong to
                # the old database; never replay them into the new one
                self._pending = []
                self._pending_ops = []
                self._ops_applied = True
                self.db_path = Path(db_path)
            if self._enabled and self._conn is None:
                self.open()
            if self._enabled and self._flush_interval > 0:
                # Retire any previous flush thread via the generation
                # counter instead of joining it (it needs this lock)
                self._flush_generation += 1
                self._flush_stop.set()
                self._flush_thread = None
                self._ensure_flush_thread()

    def _require(self) -> bool:
        if not self._enabled:
            return False
        if self._conn is None:
            return self.open()
        return True

    # -- write buffer ------------------------------------------------------

    def _ensure_flush_thread(self) -> None:
        if self._flush_thread is not None and self._flush_thread.is_alive():
            return
        self._flush_stop.clear()
        generation = self._flush_generation

        def loop() -> None:
            while (
                not self._flush_stop.wait(self._flush_interval)
                and self._flush_generation == generation
            ):
                try:
                    with self._lock:
                        if self._conn is not None:
                            self._flush_locked()
                except Exception:  # noqa: BLE001 - flushing must not crash
                    pass

        self._flush_thread = threading.Thread(target=loop, name="usage-stats-flush", daemon=True)
        self._flush_thread.start()

    def flush(self) -> None:
        """Persist all buffered records in one transaction.

        Safe to call from any thread; a no-op when the buffer is
        empty. On failure the records stay buffered and are retried
        on the next interval or record-limit trigger.
        """
        if not self._require():
            return
        with self._lock:
            self._flush_locked()

    def _replay_pending_ops_locked(self, ops: list[tuple[str, tuple]]) -> None:
        """Re-execute deferred writes rolled back by a failed flush.

        Runs under ``self._lock``. On failure the partial replay is
        rolled back and ``_ops_applied`` stays False, so the next
        attempt replays the whole list exactly once. A replayed
        busy-interval INSERT refreshes ``_busy_interval_id`` from
        its new row id instead of trusting the rolled-back one.
        """
        try:
            for old_sql, old_params in ops:
                cursor = self._conn.execute(old_sql, old_params)
                if old_sql.lstrip().upper().startswith("INSERT INTO BUSY_INTERVALS"):
                    self._busy_interval_id = cursor.lastrowid
            self._ops_applied = True
        except Exception:
            try:
                self._conn.rollback()
            except Exception:  # noqa: BLE001
                pass
            raise

    def _write_op_locked(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """Execute a deferred busy-interval write.

        In buffered mode the write is executed immediately (the same
        connection sees it, so the dashboard stays live) but not
        committed; it is remembered in ``_pending_ops`` so a failed
        flush can replay it after rollback. In immediate mode the
        caller commits right away, as before.
        """
        if self._flush_interval > 0 and not self._ops_applied:
            # Previous ops were rolled back by a failed flush; replay
            # them before appending, so the list stays fully applied
            self._replay_pending_ops_locked(self._pending_ops)
        cursor = self._conn.execute(sql, params)
        if self._flush_interval > 0:
            self._pending_ops.append((sql, params))
        return cursor

    def _maybe_commit(self) -> None:
        """Commit immediately only in immediate-persistence mode."""
        if self._flush_interval <= 0 and self._conn is not None:
            self._conn.commit()

    def _replay_if_needed_locked(self) -> None:
        """Replay deferred writes rolled back by a failed flush, if any.

        Call before reading persisted state (e.g. checkpointed_until)
        or before lifecycle writes, so a stale read cannot double-count
        a segment the replay just re-applied and a failing replay
        cannot roll back writes that have not been executed yet.
        A failed replay rolls itself back and leaves ``_ops_applied``
        False, so the caller proceeds and the ops stay pending.
        """
        if self._flush_interval > 0 and not self._ops_applied:
            try:
                self._replay_pending_ops_locked(self._pending_ops)
            except Exception:  # noqa: BLE001 - ops stay pending, retry later
                pass

    def _commit_locked(self) -> None:
        """Commit lifecycle changes and mark deferred writes persisted.

        In buffered mode, executed ``_pending_ops`` are now durable;
        clearing the list prevents a later failed flush from
        replaying them. Callers replay pending ops first
        (``_replay_if_needed_locked``), so a still-unapplied list
        here only means the replay failed: commit the lifecycle
        writes anyway and keep the ops pending for a later retry.
        """
        self._conn.commit()
        if self._flush_interval > 0 and self._ops_applied:
            self._pending_ops = []

    def _flush_locked(self) -> None:
        if (not self._pending and not self._pending_ops) or self._conn is None:
            return
        records, self._pending = self._pending, []
        ops, self._pending_ops = self._pending_ops, []
        try:
            if not self._ops_applied:
                # Ops were rolled back by an earlier failed flush (or
                # the connection was reopened); execute them now. The
                # exception handler restores `ops` if this fails.
                self._pending_ops = []
                self._replay_pending_ops_locked(ops)
            for record in records:
                self._write_record_locked(record)
            # One commit persists records and deferred writes alike
            self._conn.commit()
        except Exception as exc:  # noqa: BLE001 - keep data, retry later
            # Roll back the partial batch and keep every item, so
            # nothing is lost or double-counted on the next attempt
            try:
                self._conn.rollback()
            except Exception:  # noqa: BLE001
                pass
            self._ops_applied = False
            self._pending_ops = ops + self._pending_ops
            self._pending = records + self._pending
            if not self._flush_error_warned:
                self._flush_error_warned = True
                logger.warning(
                    f"Usage statistics flush failed, keeping {len(records)} "
                    f"record(s) and {len(ops)} deferred write(s) buffered "
                    f"for retry: {exc}"
                )
            # Bound memory growth under persistent write failure:
            # drop the oldest items rather than exhaust RAM
            while len(self._pending) + len(self._pending_ops) > 100_000:
                if self._pending:
                    self._pending.pop(0)
                else:
                    self._pending_ops.pop(0)
            if len(self._pending) + len(self._pending_ops) < len(records) + len(ops):
                logger.warning(
                    "Usage statistics buffer overflow: dropped oldest item(s) to bound memory"
                )

    def _write_record_locked(self, record: dict) -> None:
        bucket = _hour_bucket(record["finished_at"])
        self._conn.execute(
            f"INSERT INTO buckets (bucket_start, model, {_BUCKET_COLUMNS}) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(bucket_start, model) DO UPDATE SET "
            + ", ".join(f"{c} = {c} + excluded.{c}" for c in _BUCKET_COLUMNS.split(", ")),
            (
                bucket,
                record["model"],
                1 if record["outcome"] == "completed" else 0,
                1 if record["outcome"] == "failed" else 0,
                1 if record["outcome"] == "aborted" else 0,
                record["input_tokens"],
                record["cached_vram"],
                record["cached_ram"],
                record["cached_disk"],
                record["uncached"],
                record["output_tokens"],
                record["recomputed_prefill"],
                record["prefill_seconds"],
                record["gen_seconds"],
                0.0,  # busy_seconds is tracked separately
            ),
        )
        if record["server_session_id"] is not None:
            self._conn.execute(
                "INSERT INTO session_records (server_session_id, model_session_id, "
                "model, finished_at, outcome, input_tokens, cached_vram, cached_ram, "
                "cached_disk, uncached, output_tokens, recomputed_prefill, "
                "prefill_seconds, gen_seconds) VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record["server_session_id"],
                    record["model_session_id"],
                    record["model"],
                    record["finished_at"],
                    record["outcome"],
                    record["input_tokens"],
                    record["cached_vram"],
                    record["cached_ram"],
                    record["cached_disk"],
                    record["uncached"],
                    record["output_tokens"],
                    record["recomputed_prefill"],
                    record["prefill_seconds"],
                    record["gen_seconds"],
                ),
            )

    def _pending_for(self, start: float, end: float, model: Optional[str]) -> list[dict]:
        # Match the bucket queries exactly: a record belongs to the
        # period when its hour bucket lies in [start, end). Using the
        # exact finished_at here would make pre-flush queries exclude
        # records that the same query includes once they are flushed
        # into hourly buckets.
        return [
            record
            for record in self._pending
            if start <= _hour_bucket(record["finished_at"]) < end
            and (model is None or record["model"] == model)
        ]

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
        cursor = self._write_op_locked(
            "INSERT INTO busy_intervals (model, started_at, checkpointed_until) VALUES (?, ?, ?)",
            (self._current_model, now, now),
        )
        self._busy_interval_id = cursor.lastrowid
        # No commit here: the row is persisted by the next flush or
        # lifecycle commit. Committing on open would add one commit
        # per busy burst for no crash-safety benefit (recovery closes
        # an open interval at its last checkpoint either way).

    def _add_busy_segment(self, start: float, end: float, model: Optional[str]) -> None:
        """Add [start, end] to busy_seconds, split at hour boundaries."""
        cursor = start
        while cursor < end:
            nxt = min(end, (int(cursor // 3600) + 1) * 3600)
            self._write_op_locked(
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
        # Replay rolled-back ops before reading checkpointed_until,
        # so the segment just re-applied is not counted twice
        self._replay_if_needed_locked()
        row = self._conn.execute(
            "SELECT model, checkpointed_until FROM busy_intervals WHERE id = ?",
            (self._busy_interval_id,),
        ).fetchone()
        if row and now > row[1]:
            self._add_busy_segment(row[1], now, row[0])
            self._write_op_locked(
                "UPDATE busy_intervals SET checkpointed_until = ? WHERE id = ?",
                (now, self._busy_interval_id),
            )
            self._maybe_commit()

    def _close_busy_interval(self, now: float) -> None:
        if self._busy_interval_id is None:
            return
        # Checkpoint and close in one transaction: the checkpoint
        # reads the latest checkpointed_until on this connection, so
        # deferring its commit cannot double-count the final segment
        self._checkpoint_open_interval(now)
        self._write_op_locked(
            "UPDATE busy_intervals SET ended_at = ? WHERE id = ?",
            (now, self._busy_interval_id),
        )
        self._maybe_commit()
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
            clipped = [
                (max(started, lo), min(ended or now, hi))
                for started, ended in rows
                if min(ended or now, hi) > max(started, lo)
            ]
            return _interval_union(clipped)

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
            # Replay rolled-back ops before any lifecycle write, so a
            # failing replay cannot roll back this session insert
            self._replay_if_needed_locked()
            now = time.time()
            # Recover from a previous process: close any interval left
            # open by a crash at its last checkpoint, discarding at most
            # one checkpoint interval of unrecorded time
            for row in self._conn.execute(
                "SELECT id, model, checkpointed_until FROM busy_intervals "
                "WHERE ended_at IS NULL ORDER BY id"
            ).fetchall():
                self._busy_interval_id = row[0]
                self._checkpoint_open_interval(row[2])
                self._conn.execute(
                    "UPDATE busy_intervals SET ended_at = ? WHERE id = ?",
                    (row[2], row[0]),
                )
                self._busy_interval_id = None
            # Close model sessions left open by a crash, so no
            # session stays open forever after a restart
            self._conn.execute(
                "UPDATE model_sessions SET ended_at = ? WHERE ended_at IS NULL", (now,)
            )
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
            self._commit_locked()

    def record_model_load(self, model: str) -> None:
        if not self._require() or not model:
            return
        with self._lock:
            self._replay_if_needed_locked()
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
            self._commit_locked()

    def record_model_unload(self) -> None:
        if not self._require():
            return
        with self._lock:
            self._replay_if_needed_locked()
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
                self._commit_locked()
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
            record = {
                "model": model or "unknown",
                "finished_at": when if when is not None else time.time(),
                "outcome": outcome,
                "input_tokens": int(input_tokens),
                "cached_vram": int(cached_vram),
                "cached_ram": int(cached_ram),
                "cached_disk": int(cached_disk),
                "uncached": max(0, int(input_tokens) - cached_total),
                "output_tokens": int(output_tokens),
                "recomputed_prefill": int(recomputed_prefill or 0),
                "prefill_seconds": float(prefill_seconds or 0.0),
                "gen_seconds": float(gen_seconds or 0.0),
                # Session ids are captured under the lock, so a
                # concurrent model switch cannot attribute this
                # record to the new session
                "server_session_id": self._server_session_id,
                "model_session_id": self._model_session_id,
            }
            if self._flush_interval <= 0:
                try:
                    self._write_record_locked(record)
                    self._conn.commit()
                except Exception:
                    # Leave no partial write behind; the caller logs
                    # and generation continues without statistics
                    try:
                        self._conn.rollback()
                    except Exception:  # noqa: BLE001
                        pass
                    raise
                return
            self._pending.append(record)
            if self._flush_max_records and (
                len(self._pending) + len(self._pending_ops) >= self._flush_max_records
            ):
                self._flush_locked()
            elif len(self._pending) + len(self._pending_ops) >= 100_000:
                # Hard RAM bound even with flush_max_records=0 and
                # long intervals: flush early rather than grow
                # without limit
                self._flush_locked()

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
            # Merge not-yet-flushed records so the dashboard is live
            # before the next flush; bucket rows are only written at
            # flush time, so nothing is counted twice
            for record in self._pending_for(_hour_bucket(start), end, model):
                totals["requests"] += 1 if record["outcome"] == "completed" else 0
                totals["failed"] += 1 if record["outcome"] == "failed" else 0
                totals["aborted"] += 1 if record["outcome"] == "aborted" else 0
                totals["input_tokens"] += record["input_tokens"]
                totals["cached_vram"] += record["cached_vram"]
                totals["cached_ram"] += record["cached_ram"]
                totals["cached_disk"] += record["cached_disk"]
                totals["uncached"] += record["uncached"]
                totals["output_tokens"] += record["output_tokens"]
                totals["recomputed_prefill"] += record["recomputed_prefill"]
                totals["prefill_seconds"] += record["prefill_seconds"]
                totals["gen_seconds"] += record["gen_seconds"]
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
            # Merge not-yet-flushed records belonging to this session;
            # flushed records are already in the query above
            for record in self._pending:
                if session_kind == "server":
                    if record["server_session_id"] != session_id:
                        continue
                elif record["model_session_id"] != session_id:
                    continue
                if record["finished_at"] < started:
                    continue
                if model and record["model"] != model:
                    continue
                totals["input_tokens"] += record["input_tokens"]
                totals["cached_vram"] += record["cached_vram"]
                totals["cached_ram"] += record["cached_ram"]
                totals["cached_disk"] += record["cached_disk"]
                totals["uncached"] += record["uncached"]
                totals["output_tokens"] += record["output_tokens"]
                totals["recomputed_prefill"] += record["recomputed_prefill"]
                totals["prefill_seconds"] += record["prefill_seconds"]
                totals["gen_seconds"] += record["gen_seconds"]
                if record["outcome"] == "completed":
                    totals["requests"] += 1
                elif record["outcome"] == "failed":
                    totals["failed"] += 1
                elif record["outcome"] == "aborted":
                    totals["aborted"] += 1
                duration = record["prefill_seconds"] + record["gen_seconds"]
                if duration > 0:
                    intervals.append((record["finished_at"] - duration, record["finished_at"]))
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
                    row_session_id, row_started = row[0], row[1]
                    if model:
                        rows = self._conn.execute(
                            "SELECT finished_at, input_tokens, cached_vram, cached_ram, "
                            "cached_disk, uncached, output_tokens, recomputed_prefill, "
                            "prefill_seconds, gen_seconds, outcome FROM session_records "
                            "WHERE server_session_id = ? AND finished_at >= ? AND model = ?",
                            (row[0], row[1], model),
                        ).fetchall()
                    else:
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
                    row_session_id, row_started = row[0], row[1]
                    rows = self._conn.execute(
                        "SELECT finished_at, input_tokens, cached_vram, cached_ram, "
                        "cached_disk, uncached, output_tokens, recomputed_prefill, "
                        "prefill_seconds, gen_seconds, outcome FROM session_records "
                        "WHERE model_session_id = ? AND finished_at >= ?",
                        (row[0], row[1]),
                    ).fetchall()
                # Snapshot the buffer under the same lock as the DB
                # read, so a concurrent flush cannot move a record
                # from the buffer into the DB between the two reads
                # and lose it (or count it twice) in this series
                pending = list(self._pending)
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
            # Merge not-yet-flushed records of this session
            for record in pending:
                if kind == "server":
                    if record["server_session_id"] != row_session_id:
                        continue
                elif record["model_session_id"] != row_session_id:
                    continue
                if record["finished_at"] < row_started:
                    continue
                if model and record["model"] != model:
                    continue
                key = _series_key(int(record["finished_at"]), granularity)
                point = points.setdefault(key, {"bucket_start": key, **_empty_totals()})
                point["input_tokens"] += record["input_tokens"]
                point["cached_vram"] += record["cached_vram"]
                point["cached_ram"] += record["cached_ram"]
                point["cached_disk"] += record["cached_disk"]
                point["uncached"] += record["uncached"]
                point["output_tokens"] += record["output_tokens"]
                point["recomputed_prefill"] += record["recomputed_prefill"]
                point["prefill_seconds"] += record["prefill_seconds"]
                point["gen_seconds"] += record["gen_seconds"]
                if record["outcome"] == "completed":
                    point["requests"] += 1
                elif record["outcome"] == "failed":
                    point["failed"] += 1
                elif record["outcome"] == "aborted":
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
            # Snapshot the buffer under the same lock as the DB read,
            # so a concurrent flush cannot move a record between the
            # two reads and lose it from this series
            pending = self._pending_for(_hour_bucket(lo), hi, model)
        points: dict[int, dict] = {}
        for row in rows:
            key = _series_key(row[0], granularity)
            point = points.setdefault(key, {"bucket_start": key, **_empty_totals()})
            _add_into(point, _effective_busy(row[1:]))
        # Merge not-yet-flushed records into their intervals
        for record in pending:
            key = _series_key(int(record["finished_at"]), granularity)
            point = points.setdefault(key, {"bucket_start": key, **_empty_totals()})
            point["requests"] += 1 if record["outcome"] == "completed" else 0
            point["failed"] += 1 if record["outcome"] == "failed" else 0
            point["aborted"] += 1 if record["outcome"] == "aborted" else 0
            point["input_tokens"] += record["input_tokens"]
            point["cached_vram"] += record["cached_vram"]
            point["cached_ram"] += record["cached_ram"]
            point["cached_disk"] += record["cached_disk"]
            point["uncached"] += record["uncached"]
            point["output_tokens"] += record["output_tokens"]
            point["recomputed_prefill"] += record["recomputed_prefill"]
            point["prefill_seconds"] += record["prefill_seconds"]
            point["gen_seconds"] += record["gen_seconds"]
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
                names = {
                    r[0]
                    for r in self._conn.execute(
                        "SELECT DISTINCT model FROM session_records"
                    ).fetchall()
                }
                # Include not-yet-flushed records of the current sessions
                for record in self._pending:
                    if (
                        record["server_session_id"] is not None
                        or record["model_session_id"] is not None
                    ):
                        names.add(record["model"])
                return sorted(names)
            if start is not None and end is not None:
                lo, hi = start, end
            else:
                lo, hi = self.period_bounds(period)
            names = {
                r[0]
                for r in self._conn.execute(
                    "SELECT DISTINCT model FROM buckets "
                    "WHERE bucket_start >= ? AND bucket_start < ?",
                    (_hour_bucket(lo), hi),
                ).fetchall()
            }
            names.update(
                record["model"] for record in self._pending_for(_hour_bucket(lo), hi, None)
            )
            return sorted(names)

    def first_record(self) -> Optional[float]:
        if not self._require():
            return None
        with self._lock:
            row = self._conn.execute("SELECT MIN(bucket_start) FROM buckets").fetchone()
            first = float(row[0]) if row and row[0] is not None else None
            if self._pending:
                pending_first = min(record["finished_at"] for record in self._pending)
                first = pending_first if first is None else min(first, pending_first)
            return first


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
        usage_stats.configure(
            stats_cfg.enabled,
            stats_cfg.db_path or _default_db_path(),
            stats_cfg.flush_interval_seconds
            if stats_cfg.flush_interval_seconds is not None
            else 5.0,
            stats_cfg.flush_max_records if stats_cfg.flush_max_records is not None else 1000,
        )
    except Exception as exc:  # noqa: BLE001 - statistics must never block startup
        logger.warning(f"Usage statistics configuration failed: {exc}")
