"""SQLite store for captured queries, user feedback and curated eval cases (specs/rag-feedback-loop).

Writes made on a request's behalf before its ``query_id`` is returned (``insert_query``) are
synchronous, so a ``query_id`` is only ever handed out for a row that exists. Finalization
writes go through one dedicated writer thread with a bounded FIFO queue, outside AnyIO's
shared worker pool, so blocked model work cannot starve them (spec R2.6). They are best
effort: a full queue, a failed write or a shutdown leaves the row as inserted, and every such
loss is reported through ``on_write_error``.

Each call opens its own connection; ``timeout`` is SQLite's busy timeout and bounds lock waits
only, not the total duration of a write.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import stat
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

from src.config.settings import FeedbackSettings, get_settings

logger = logging.getLogger(__name__)

# 3: judgments table (issue #153), added by CREATE TABLE IF NOT EXISTS.
SCHEMA_VERSION = 3
# Written before every connection turned on secure_delete: earlier copies of rows can remain in
# free space, so the first open at SCHEMA_VERSION vacuums the file once.
_UNSCRUBBED_SCHEMA_VERSION = 1
DIR_MODE = 0o700
FILE_MODE = 0o600

# Key in a query's `provenance`: the document the search was limited to, or null.
PROVENANCE_DOCUMENT_ID = "document_id"
ENDPOINT_CHAT = "chat"
ENDPOINT_CHAT_STREAM = "chat_stream"

OUTCOME_ANSWERED = "answered"
OUTCOME_NO_SOURCE = "no_source"
OUTCOME_ERROR = "error"
OUTCOME_INCOMPLETE = "incomplete"

CASE_ACTIVE = "active"
CASE_NEEDS_REVIEW = "needs_review"
CASE_RETIRED = "retired"
CASE_STATUSES = (CASE_ACTIVE, CASE_NEEDS_REVIEW, CASE_RETIRED)

CURATION_NEW = "new"
CURATION_PROMOTED = "promoted"
CURATION_REJECTED = "rejected"
CURATION_STATUSES = (CURATION_NEW, CURATION_PROMOTED, CURATION_REJECTED)

# The write path schedules a retention purge at most this often.
PURGE_INTERVAL_SECONDS = 3600.0
# Repeated warnings of one kind are logged at most this often.
_WARN_INTERVAL_SECONDS = 60.0
# How often the writer wakes to check for shutdown while its queue is empty.
_WRITER_POLL_SECONDS = 0.1

_JSON_COLUMNS = ("history", "sources", "pipeline", "provenance")
_CASE_JSON_COLUMNS = ("contexts", "provenance")
_CASE_COLUMNS = (
    "case_id",
    "query_id",
    "collection_name",
    "question",
    "original_question",
    "history_used",
    "type",
    "contexts",
    "ground_truth",
    "rating_at_review",
    "provenance",
    "status",
    "reviewed_at",
    "note",
    "pending_rating",
    "pending_comment",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    query_id        TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    finalized_at    TEXT,
    endpoint        TEXT NOT NULL,
    collection_name TEXT,
    template_type   TEXT,
    top_k           INTEGER,
    min_score       REAL,
    question        TEXT NOT NULL,
    history_used    INTEGER NOT NULL,
    history         TEXT,
    answer          TEXT,
    outcome         TEXT NOT NULL,
    error_code      TEXT,
    latency_ms      INTEGER,
    sources         TEXT NOT NULL,
    pipeline        TEXT NOT NULL,
    provenance      TEXT NOT NULL,
    curation_status TEXT NOT NULL DEFAULT 'new',
    curation_note   TEXT
);
CREATE INDEX IF NOT EXISTS queries_created_at ON queries (created_at);
CREATE TABLE IF NOT EXISTS feedback (
    query_id   TEXT PRIMARY KEY REFERENCES queries (query_id) ON DELETE CASCADE,
    rating     TEXT NOT NULL,
    comment    TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_cases (
    case_id           TEXT PRIMARY KEY,
    query_id          TEXT NOT NULL,
    collection_name   TEXT,
    question          TEXT NOT NULL,
    original_question TEXT NOT NULL,
    history_used      INTEGER NOT NULL,
    type              TEXT NOT NULL,
    contexts          TEXT NOT NULL,
    ground_truth      TEXT,
    rating_at_review  TEXT,
    provenance        TEXT NOT NULL,
    status            TEXT NOT NULL,
    reviewed_at       TEXT NOT NULL,
    note              TEXT,
    pending_rating    TEXT,
    pending_comment   TEXT
);
CREATE TABLE IF NOT EXISTS judgments (
    query_id         TEXT PRIMARY KEY REFERENCES queries (query_id) ON DELETE CASCADE,
    faithfulness     REAL NOT NULL,
    answer_relevancy REAL NOT NULL,
    judge_backend    TEXT,
    judge_model      TEXT,
    prompt_version   TEXT,
    judged_at        TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS eval_cases_one_open_case_per_query
    ON eval_cases (query_id) WHERE status != 'retired';
"""

_QUERY_COLUMNS = (
    "query_id",
    "created_at",
    "finalized_at",
    "endpoint",
    "collection_name",
    "template_type",
    "top_k",
    "min_score",
    "question",
    "history_used",
    "history",
    "answer",
    "outcome",
    "error_code",
    "latency_ms",
    "sources",
    "pipeline",
    "provenance",
)

# Columns a finalization may set (the claimed outcome and what was known at that point).
FINALIZE_COLUMNS = frozenset({"finalized_at", "answer", "outcome", "error_code", "latency_ms", "sources", "pipeline"})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DeleteResult(NamedTuple):
    deleted: int
    # False: another connection blocked the WAL checkpoint, so deleted content may remain in
    # the database files until a later full checkpoint.
    checkpointed: bool


class _Warner:
    """Rate-limited warnings, one stream per key."""

    def __init__(self, interval: float):
        self._interval = interval
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()

    def warn(self, key: str, message: str, *args: Any) -> None:
        now = time.monotonic()
        with self._lock:
            if now - self._last.get(key, float("-inf")) < self._interval:
                return
            self._last[key] = now
        logger.warning(message, *args)


class _Writer:
    """One daemon thread draining a bounded FIFO queue of write callables."""

    def __init__(self, queue_size: int, on_error: Callable[[str, BaseException | None], None]):
        self._queue: queue.Queue[Callable[[], object]] = queue.Queue(maxsize=queue_size)
        self._on_error = on_error
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, name="feedback-writer", daemon=True)
        self._thread.start()

    def submit(self, write: Callable[[], object]) -> bool:
        if self._closed.is_set():
            self._on_error("writer_closed", None)
            return False
        try:
            self._queue.put_nowait(write)
        except queue.Full:
            self._on_error("queue_full", None)
            return False
        return True

    def _run(self) -> None:
        while not self._closed.is_set():
            try:
                write = self._queue.get(timeout=_WRITER_POLL_SECONDS)
            except queue.Empty:
                continue
            # A write stays unfinished from put() to task_done(), so wait_idle() and close()
            # account for it even between get() and the start of the write.
            try:
                if self._closed.is_set():
                    self._on_error("dropped_at_shutdown", None)
                    continue
                write()
            except Exception as e:
                self._on_error("write_failed", e)
            finally:
                self._queue.task_done()

    def wait_idle(self, timeout: float) -> bool:
        """Block until every submitted write has run or been dropped; False on timeout."""
        deadline = time.monotonic() + timeout
        done = self._queue.all_tasks_done
        with done:
            while self._queue.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                done.wait(min(remaining, _WRITER_POLL_SECONDS))
        return True

    def close(self, grace: float) -> int:
        """Drain for up to ``grace`` seconds, then stop; returns the writes dropped unstarted.

        A write still running when the grace expires is not interrupted: it completes (or
        fails, and is reported) on the daemon thread.
        """
        self.wait_idle(grace)
        self._closed.set()
        dropped = 0
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
            self._queue.task_done()
            dropped += 1
            self._on_error("dropped_at_shutdown", None)
        return dropped


class FeedbackStore:
    def __init__(
        self,
        db_path: Path,
        *,
        timeout: float,
        queue_size: int,
        retention_days: int,
        on_write_error: Callable[[], None] = lambda: None,
    ):
        self._path = Path(db_path)
        self._timeout = timeout
        self._retention_days = retention_days
        self._on_write_error = on_write_error
        self._warner = _Warner(_WARN_INTERVAL_SECONDS)
        self._purge_lock = threading.Lock()
        self._last_purge = time.monotonic()
        self._prepare_file()
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            conn.executescript(_SCHEMA)
            if version != _UNSCRUBBED_SCHEMA_VERSION or self._scrub(conn):
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            conn.commit()
        finally:
            conn.close()
        self._writer = _Writer(queue_size, self.report_write_error)

    @property
    def path(self) -> Path:
        return self._path

    # ------------------------------------------------------------------ setup

    def _prepare_file(self) -> None:
        parent = self._path.parent
        if not parent.exists():
            parent.mkdir(parents=True, mode=DIR_MODE)
            os.chmod(parent, DIR_MODE)  # mkdir's mode is masked by the umask
        elif parent.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            logger.warning("feedback store directory %s is accessible to other users", parent)
        fd = os.open(self._path, os.O_CREAT | os.O_RDWR, FILE_MODE)
        os.close(fd)
        os.chmod(self._path, FILE_MODE)

    def _scrub(self, conn: sqlite3.Connection) -> bool:
        """Rebuild a file written without secure_delete, so no earlier row copies remain."""
        try:
            # VACUUM builds the new copy in a temporary database: keep it in memory, not as a
            # plaintext file in the system temp directory.
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.execute("VACUUM")
        except sqlite3.OperationalError as e:
            logger.warning("feedback store: could not vacuum %s (%s); will retry on the next open", self._path, e)
            return False
        if not self.checkpoint():
            logger.warning(
                "feedback store: another connection blocked the checkpoint after vacuuming %s; earlier "
                "copies of rows may remain in the write-ahead log until the next checkpoint",
                self._path,
            )
        return True

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, timeout=self._timeout)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            # Every write overwrites the space it frees: a deleted row, and the earlier copy of a
            # row that an update moved (finalization grows the row). Costs extra writes.
            conn.execute("PRAGMA secure_delete=ON")
        except sqlite3.Error:
            conn.close()
            raise
        return conn

    def _run(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        conn = self._connect()
        try:
            with conn:
                return fn(conn)
        finally:
            conn.close()

    def report_write_error(self, reason: str, error: BaseException | None) -> None:
        self._on_write_error()
        if error is None:
            self._warner.warn(reason, "feedback store write lost (%s)", reason)
        else:
            self._warner.warn(reason, "feedback store write failed (%s): %s", reason, error)

    # ------------------------------------------------------------------ queries

    def insert_query(self, record: dict[str, Any]) -> None:
        """Insert one query row synchronously; raises on failure."""
        row = {column: record.get(column) for column in _QUERY_COLUMNS}
        for column in _JSON_COLUMNS:
            if row[column] is not None:
                row[column] = json.dumps(row[column])
        row["history_used"] = int(bool(row["history_used"]))
        placeholders = ", ".join(f":{column}" for column in _QUERY_COLUMNS)
        # Column names come from _QUERY_COLUMNS (code constants); every value is a bound parameter.
        sql = f"INSERT INTO queries ({', '.join(_QUERY_COLUMNS)}) VALUES ({placeholders})"  # nosec B608
        self._run(lambda conn: conn.execute(sql, row))
        self._maybe_schedule_purge()

    def enqueue_finalize(self, query_id: str, fields: dict[str, Any]) -> bool:
        """Queue the single finalization UPDATE of a pending row; False if it was dropped."""
        unknown = set(fields) - FINALIZE_COLUMNS
        if unknown:
            raise ValueError(f"not finalization columns: {sorted(unknown)}")
        values = {k: (json.dumps(v) if k in _JSON_COLUMNS and v is not None else v) for k, v in fields.items()}
        assignments = ", ".join(f"{column} = :{column}" for column in sorted(values))
        # Column names are checked against FINALIZE_COLUMNS above; every value is a bound parameter.
        sql = f"UPDATE queries SET {assignments} WHERE query_id = :query_id AND finalized_at IS NULL"  # nosec B608
        params = {**values, "query_id": query_id}
        return self._writer.submit(lambda: self._run(lambda conn: conn.execute(sql, params)))

    def get_query(self, query_id: str) -> Optional[dict[str, Any]]:
        def read(conn: sqlite3.Connection) -> Optional[dict[str, Any]]:
            row = conn.execute("SELECT * FROM queries WHERE query_id = ?", (query_id,)).fetchone()
            if row is None:
                return None
            data = dict(row)
            for column in _JSON_COLUMNS:
                if data[column] is not None:
                    data[column] = json.loads(data[column])
            data["history_used"] = bool(data["history_used"])
            fb = conn.execute("SELECT rating, comment, updated_at FROM feedback WHERE query_id = ?", (query_id,))
            feedback = fb.fetchone()
            data["feedback"] = dict(feedback) if feedback else None
            return data

        return self._run(read)

    # ------------------------------------------------------------------ feedback

    def set_feedback(self, query_id: str, rating: str, comment: Optional[str]) -> bool:
        """Store (or replace) the rating of a query; False when the query does not exist.

        Keeps the query's open eval case in step (spec R4.2): its frozen content is never
        touched, only ``status`` and the ``pending_*`` fields.
        """

        def write(conn: sqlite3.Connection) -> bool:
            if conn.execute("SELECT 1 FROM queries WHERE query_id = ?", (query_id,)).fetchone() is None:
                return False
            previous = conn.execute("SELECT rating FROM feedback WHERE query_id = ?", (query_id,)).fetchone()
            now = utc_now()
            conn.execute(
                "INSERT INTO feedback (query_id, rating, comment, created_at, updated_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (query_id) DO UPDATE SET rating = excluded.rating, comment = excluded.comment, "
                "updated_at = excluded.updated_at",
                (query_id, rating, comment, now, now),
            )
            case = conn.execute(
                "SELECT case_id, rating_at_review FROM eval_cases WHERE query_id = ? AND status != ?",
                (query_id, CASE_RETIRED),
            ).fetchone()
            if case is None:
                return True
            if rating != case["rating_at_review"]:
                conn.execute(
                    "UPDATE eval_cases SET status = ?, pending_rating = ?, pending_comment = ? WHERE case_id = ?",
                    (CASE_NEEDS_REVIEW, rating, comment, case["case_id"]),
                )
            elif previous is not None and previous["rating"] != rating:
                conn.execute(
                    "UPDATE eval_cases SET status = ?, pending_rating = NULL, pending_comment = NULL WHERE case_id = ?",
                    (CASE_ACTIVE, case["case_id"]),
                )
            else:
                conn.execute(
                    "UPDATE eval_cases SET pending_comment = ? WHERE case_id = ?",
                    (comment, case["case_id"]),
                )
            return True

        return self._run(write)

    # ------------------------------------------------------------------ curation (eval.curate)

    @staticmethod
    def _query_filters(
        since: Optional[str], collection: Optional[str], alias: str = "q"
    ) -> tuple[list[str], list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if since is not None:
            clauses.append(f"{alias}.created_at >= ?")
            params.append(since)
        if collection is not None:
            clauses.append(f"{alias}.collection_name = ?")
            params.append(collection)
        return clauses, params

    def list_queries(
        self,
        *,
        rating: Optional[str] = None,
        outcome: Optional[str] = None,
        collection: Optional[str] = None,
        status: Optional[str] = None,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Newest first: query id, time, collection, outcome, rating, curation status, question."""
        clauses, params = self._query_filters(None, collection)
        if rating is not None:
            clauses.append("f.rating = ?")
            params.append(rating)
        if outcome is not None:
            clauses.append("q.outcome = ?")
            params.append(outcome)
        if status is not None:
            clauses.append("q.curation_status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT q.query_id, q.created_at, q.collection_name, q.outcome, f.rating, q.curation_status, "
            "q.question FROM queries q LEFT JOIN feedback f USING (query_id) "
            f"{where} ORDER BY q.created_at DESC LIMIT ?"  # nosec B608 - fixed clauses, bound values
        )
        params.append(limit)
        return self._run(lambda conn: [dict(r) for r in conn.execute(sql, params)])

    def stats(self, *, since: Optional[str] = None, collection: Optional[str] = None) -> dict[str, Any]:
        """Counts behind ``curate stats``: outcomes, ratings, pipeline signals and cases."""
        clauses, params = self._query_filters(since, collection)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        def read(conn: sqlite3.Connection) -> dict[str, Any]:
            outcomes = dict(
                conn.execute(
                    f"SELECT q.outcome, COUNT(*) FROM queries q {where} GROUP BY q.outcome",  # nosec B608
                    params,
                ).fetchall()
            )
            ratings = dict(
                conn.execute(
                    "SELECT f.rating, COUNT(*) FROM queries q JOIN feedback f USING (query_id) "
                    f"{where} GROUP BY f.rating",  # nosec B608 - fixed clauses, bound values
                    params,
                ).fetchall()
            )
            signals = conn.execute(
                "SELECT "
                "COALESCE(SUM(json_extract(q.pipeline, '$.corrective_triggered') = 1), 0), "
                "COALESCE(SUM(json_extract(q.pipeline, '$.verified') = 0), 0), "
                "COALESCE(SUM(json_extract(q.pipeline, '$.verified') IS NOT NULL), 0) "
                f"FROM queries q {where}",  # nosec B608 - fixed clauses, bound values
                params,
            ).fetchone()
            judged = conn.execute(
                "SELECT COUNT(*), AVG(j.faithfulness), AVG(j.answer_relevancy) "
                f"FROM queries q JOIN judgments j USING (query_id) {where}",  # nosec B608 - fixed clauses
                params,
            ).fetchone()
            case_where = "WHERE collection_name = ?" if collection is not None else ""
            cases = dict(
                conn.execute(
                    f"SELECT status, COUNT(*) FROM eval_cases {case_where} GROUP BY status",  # nosec B608
                    [collection] if collection is not None else [],
                ).fetchall()
            )
            return {
                "outcomes": outcomes,
                "ratings": ratings,
                "corrective_triggered": signals[0],
                "verification_failed": signals[1],
                "verification_ran": signals[2],
                "judged": judged[0],
                "faithfulness_mean": judged[1],
                "answer_relevancy_mean": judged[2],
                "cases": cases,
            }

        return self._run(read)

    # ------------------------------------------------------------------ judgments (issue #153)

    def queries_to_judge(
        self, *, since: Optional[str], collection: Optional[str], rejudge: bool, limit: int
    ) -> list[dict[str, Any]]:
        """Answered queries with a stored answer, newest first; already judged ones only with ``rejudge``."""
        clauses, params = self._query_filters(since, collection)
        clauses += ["q.outcome = ?", "q.answer IS NOT NULL"]
        params.append(OUTCOME_ANSWERED)
        if not rejudge:
            clauses.append("NOT EXISTS (SELECT 1 FROM judgments j WHERE j.query_id = q.query_id)")
        sql = (
            "SELECT q.query_id, q.question, q.answer, q.sources FROM queries q "
            f"WHERE {' AND '.join(clauses)} ORDER BY q.created_at DESC LIMIT ?"  # nosec B608 - fixed clauses
        )
        params.append(limit)

        def read(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            rows = []
            for r in conn.execute(sql, params):
                row = dict(r)
                row["sources"] = json.loads(row["sources"])
                rows.append(row)
            return rows

        return self._run(read)

    def count_answered_without_answer(self, *, since: Optional[str], collection: Optional[str]) -> int:
        """Answered queries whose answer was not stored (``feedback.store_answer: false``): not judgeable."""
        clauses, params = self._query_filters(since, collection)
        clauses += ["q.outcome = ?", "q.answer IS NULL"]
        params.append(OUTCOME_ANSWERED)
        sql = f"SELECT COUNT(*) FROM queries q WHERE {' AND '.join(clauses)}"  # nosec B608 - fixed clauses
        return self._run(lambda conn: conn.execute(sql, params).fetchone()[0])

    def save_judgment(self, query_id: str, judgment: dict[str, Any]) -> None:
        """Store (or replace) a query's judgment; removed with the query (purge, retention)."""
        row = {
            "query_id": query_id,
            "faithfulness": judgment["faithfulness"],
            "answer_relevancy": judgment["answer_relevancy"],
            "judge_backend": judgment.get("judge_backend"),
            "judge_model": judgment.get("judge_model"),
            "prompt_version": judgment.get("prompt_version"),
            "judged_at": utc_now(),
        }
        columns = ", ".join(row)
        placeholders = ", ".join(f":{c}" for c in row)
        updates = ", ".join(f"{c} = excluded.{c}" for c in row if c != "query_id")
        sql = (
            f"INSERT INTO judgments ({columns}) VALUES ({placeholders}) "  # nosec B608 - fixed column names
            f"ON CONFLICT (query_id) DO UPDATE SET {updates}"
        )
        self._run(lambda conn: conn.execute(sql, row))

    def get_judgment(self, query_id: str) -> Optional[dict[str, Any]]:
        def read(conn: sqlite3.Connection) -> Optional[dict[str, Any]]:
            row = conn.execute("SELECT * FROM judgments WHERE query_id = ?", (query_id,)).fetchone()
            return dict(row) if row else None

        return self._run(read)

    def set_curation_status(self, query_id: str, status: str, note: Optional[str]) -> None:
        self._run(
            lambda conn: conn.execute(
                "UPDATE queries SET curation_status = ?, curation_note = ? WHERE query_id = ?",
                (status, note, query_id),
            )
        )

    @staticmethod
    def _case_from_row(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        for column in _CASE_JSON_COLUMNS:
            data[column] = json.loads(data[column])
        data["history_used"] = bool(data["history_used"])
        return data

    def get_case(self, case_id: str) -> Optional[dict[str, Any]]:
        def read(conn: sqlite3.Connection) -> Optional[dict[str, Any]]:
            row = conn.execute("SELECT * FROM eval_cases WHERE case_id = ?", (case_id,)).fetchone()
            return self._case_from_row(row) if row is not None else None

        return self._run(read)

    def open_case_for(self, query_id: str) -> Optional[dict[str, Any]]:
        """The query's non-retired case, if any."""

        def read(conn: sqlite3.Connection) -> Optional[dict[str, Any]]:
            row = conn.execute(
                "SELECT * FROM eval_cases WHERE query_id = ? AND status != ?", (query_id, CASE_RETIRED)
            ).fetchone()
            return self._case_from_row(row) if row is not None else None

        return self._run(read)

    def list_cases(
        self, *, status: Optional[str] = None, collection: Optional[str] = None, limit: Optional[int] = None
    ) -> list[dict[str, Any]]:
        """Cases ordered by review time, oldest first; at most ``limit`` when given."""
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if collection is not None:
            clauses.append("collection_name = ?")
            params.append(collection)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM eval_cases {where} ORDER BY reviewed_at, case_id"  # nosec B608 - fixed clauses
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return self._run(lambda conn: [self._case_from_row(r) for r in conn.execute(sql, params)])

    def promote(self, case: dict[str, Any]) -> None:
        """Insert a frozen case and mark its query promoted, in one transaction."""
        row = {column: case.get(column) for column in _CASE_COLUMNS}
        for column in _CASE_JSON_COLUMNS:
            row[column] = json.dumps(row[column])
        row["history_used"] = int(bool(row["history_used"]))
        placeholders = ", ".join(f":{column}" for column in _CASE_COLUMNS)
        # Column names come from _CASE_COLUMNS (code constants); every value is a bound parameter.
        sql = f"INSERT INTO eval_cases ({', '.join(_CASE_COLUMNS)}) VALUES ({placeholders})"  # nosec B608

        def write(conn: sqlite3.Connection) -> None:
            conn.execute(sql, row)
            conn.execute(
                "UPDATE queries SET curation_status = ? WHERE query_id = ?", (CURATION_PROMOTED, row["query_id"])
            )

        self._run(write)

    def update_case(self, case_id: str, fields: dict[str, Any], *, expect: Optional[dict[str, Any]] = None) -> bool:
        """Update a case; with ``expect``, only while those columns still hold those values.

        Returns whether a row changed. ``expect`` guards a read-then-write against a rating that
        arrives in between (``set_feedback`` moves the case to ``needs_review``).
        """
        expect = expect or {}
        named = set(fields) | set(expect)
        unknown = named - set(_CASE_COLUMNS) - {"case_id"}
        if unknown or "case_id" in named:
            raise ValueError(f"not updatable case columns: {sorted(unknown | ({'case_id'} & named))}")
        values = {k: (json.dumps(v) if k in _CASE_JSON_COLUMNS else v) for k, v in fields.items()}
        if "history_used" in values:
            values["history_used"] = int(bool(values["history_used"]))
        assignments = ", ".join(f"{column} = :{column}" for column in sorted(values))
        guards = "".join(f" AND {column} IS :expect_{column}" for column in sorted(expect))
        params = {**values, **{f"expect_{k}": v for k, v in expect.items()}, "case_id": case_id}
        # Column names are checked against _CASE_COLUMNS above; every value is a bound parameter.
        sql = f"UPDATE eval_cases SET {assignments} WHERE case_id = :case_id{guards}"  # nosec B608
        return self._run(lambda conn: conn.execute(sql, params).rowcount) > 0

    def checkpoint(self) -> bool:
        """Copy the write-ahead log into the database and truncate it; True when fully done.

        A connection with an open read (the engine, with capture on) blocks a full checkpoint.
        SQLite waits for it through the busy handler, up to this store's ``timeout``, and then
        reports the checkpoint as not done (``busy``), which this returns as False.
        """
        conn = self._connect()
        try:
            busy, log_frames, checkpointed = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        finally:
            conn.close()
        return busy == 0 and log_frames == checkpointed

    def _secure_delete(self, delete: Callable[[sqlite3.Connection], int]) -> DeleteResult:
        """Run ``delete`` in one transaction, then checkpoint.

        Every connection has ``secure_delete`` on, so SQLite overwrites the deleted content
        instead of leaving it in free space. The checkpoint then copies the write-ahead log into
        the database and truncates it, so no earlier page version survives in the WAL either.
        That needs no other connection to be reading: ``checkpointed`` says whether it
        completed. It runs even when nothing was deleted, so a pass after a blocked one (or
        after a restart) finishes the earlier delete.
        """
        conn = self._connect()
        try:
            with conn:
                deleted = delete(conn)
        finally:
            conn.close()
        return DeleteResult(deleted=deleted, checkpointed=self.checkpoint())

    def delete_cases(self, case_ids: list[str]) -> DeleteResult:
        """Permanently delete cases (see ``_secure_delete``).

        A source query left with no open case goes back to ``new`` so it can be promoted again.
        The source query itself keeps its text: ``purge_query`` removes it.
        """
        if not case_ids:
            return DeleteResult(deleted=0, checkpointed=True)

        def delete(conn: sqlite3.Connection) -> int:
            deleted = 0
            for case_id in case_ids:
                row = conn.execute("SELECT query_id FROM eval_cases WHERE case_id = ?", (case_id,)).fetchone()
                if row is None:
                    continue
                deleted += conn.execute("DELETE FROM eval_cases WHERE case_id = ?", (case_id,)).rowcount
                conn.execute(
                    "UPDATE queries SET curation_status = ? WHERE query_id = ? AND curation_status = ? "
                    "AND NOT EXISTS (SELECT 1 FROM eval_cases WHERE query_id = ? AND status != ?)",
                    (CURATION_NEW, row["query_id"], CURATION_PROMOTED, row["query_id"], CASE_RETIRED),
                )
            return deleted

        return self._secure_delete(delete)

    def purge_query(self, query_id: str) -> DeleteResult:
        """Permanently delete one captured query and its feedback (see ``_secure_delete``).

        Eval cases promoted from it are separate copies and are kept (``delete_cases`` removes them).
        """
        return self._secure_delete(
            lambda conn: conn.execute("DELETE FROM queries WHERE query_id = ?", (query_id,)).rowcount
        )

    # ------------------------------------------------------------------ retention

    def purge_older_than(self, days: int) -> DeleteResult:
        """Securely delete query and feedback rows older than ``days``; eval cases are kept."""
        if days <= 0:
            return DeleteResult(deleted=0, checkpointed=True)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()

        def purge(conn: sqlite3.Connection) -> int:
            conn.execute(
                "DELETE FROM feedback WHERE query_id IN (SELECT query_id FROM queries WHERE created_at < ?)",
                (cutoff,),
            )
            return conn.execute("DELETE FROM queries WHERE created_at < ?", (cutoff,)).rowcount

        result = self._secure_delete(purge)
        if result.deleted:
            logger.info("feedback store: purged %d query rows older than %d days", result.deleted, days)
        if not result.checkpointed:
            logger.warning(
                "feedback store: another connection blocked the checkpoint after retention; deleted "
                "text may remain in the database files until the next retention pass"
            )
        return result

    def _maybe_schedule_purge(self) -> None:
        if self._retention_days <= 0:
            return
        now = time.monotonic()
        with self._purge_lock:
            if now - self._last_purge < PURGE_INTERVAL_SECONDS:
                return
            self._last_purge = now
        self._writer.submit(lambda: self.purge_older_than(self._retention_days))

    # ------------------------------------------------------------------ lifecycle

    def wait_idle(self, timeout: float) -> bool:
        """Wait until every queued write has run (tests and shutdown)."""
        return self._writer.wait_idle(timeout)

    def close(self, grace: float) -> int:
        """Stop the writer after up to ``grace`` seconds of draining; returns writes dropped."""
        return self._writer.close(grace)


_store: Optional[FeedbackStore] = None
_store_lock = threading.Lock()
_unavailable_warner = _Warner(_WARN_INTERVAL_SECONDS)


def report_store_unavailable(error: BaseException) -> None:
    """Count and (rate-limited) log a store that could not be opened; capture is skipped."""
    from src.utils.metrics import get_metrics_collector

    get_metrics_collector().record_feedback_write_error()
    _unavailable_warner.warn("unavailable", "feedback store unavailable, query not captured: %s", error)


def build_feedback_store(settings: FeedbackSettings) -> FeedbackStore:
    from src.utils.metrics import get_metrics_collector

    return FeedbackStore(
        Path(settings.db_path),
        timeout=settings.db_timeout_seconds,
        queue_size=settings.writer_queue_size,
        retention_days=settings.retention_days,
        on_write_error=get_metrics_collector().record_feedback_write_error,
    )


def get_feedback_store() -> Optional[FeedbackStore]:
    """The process-wide store, or ``None`` when ``feedback.enabled`` is false (no file is created).

    Raises when the store cannot be opened (e.g. an unwritable ``db_path``); the next call retries.
    """
    global _store
    settings = get_settings().feedback
    if not settings.enabled:
        return None
    with _store_lock:
        if _store is None:
            _store = build_feedback_store(settings)
        return _store


def reset_feedback_store(grace: Optional[float] = None) -> None:
    """Close and forget the process-wide store (shutdown and tests)."""
    global _store
    with _store_lock:
        store, _store = _store, None
    if store is not None:
        if grace is None:
            grace = get_settings().feedback.writer_shutdown_grace_seconds
        store.close(grace)
