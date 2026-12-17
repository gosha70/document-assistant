"""FeedbackStore against real SQLite files (specs/rag-feedback-loop R1, R2.6, R4.2, R5)."""

import sqlite3
import stat
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from src.utils import feedback_store as fs
from src.utils.feedback_store import (
    CASE_ACTIVE,
    CASE_NEEDS_REVIEW,
    CASE_RETIRED,
    OUTCOME_ANSWERED,
    OUTCOME_INCOMPLETE,
    FeedbackStore,
    get_feedback_store,
)

WAIT = 5.0


class Errors:
    def __init__(self):
        self.count = 0

    def __call__(self):
        self.count += 1


@pytest.fixture
def errors():
    return Errors()


@pytest.fixture
def make_store(tmp_path, errors):
    stores = []

    def make(queue_size=100, retention_days=30, path=None):
        store = FeedbackStore(
            path or tmp_path / "db" / "feedback.sqlite3",
            timeout=1.0,
            queue_size=queue_size,
            retention_days=retention_days,
            on_write_error=errors,
        )
        stores.append(store)
        return store

    yield make
    for store in stores:
        store.close(grace=WAIT)


def query(query_id="q1", created_at=None, **overrides):
    record = {
        "query_id": query_id,
        "created_at": created_at or fs.utc_now(),
        "finalized_at": None,
        "endpoint": fs.ENDPOINT_CHAT_STREAM,
        "collection_name": "docs",
        "template_type": "generic",
        "top_k": None,
        "min_score": None,
        "question": "what is alpha?",
        "history_used": False,
        "history": None,
        "answer": None,
        "outcome": OUTCOME_INCOMPLETE,
        "error_code": None,
        "latency_ms": None,
        "sources": [],
        "pipeline": {},
        "provenance": {"llm": {"backend": "openai"}},
    }
    record.update(overrides)
    return record


def add_case(store, query_id="q1", rating_at_review="up", status=CASE_ACTIVE, case_id="c1"):
    conn = sqlite3.connect(store.path)
    with conn:
        conn.execute(
            "INSERT INTO eval_cases (case_id, query_id, collection_name, question, original_question, history_used, "
            "type, contexts, rating_at_review, provenance, status, reviewed_at) "
            "VALUES (?, ?, 'docs', 'q', 'q', 0, 'factual', '[\"ctx\"]', ?, '{}', ?, ?)",
            (case_id, query_id, rating_at_review, status, fs.utc_now()),
        )
    conn.close()


def case(store, case_id="c1"):
    conn = sqlite3.connect(store.path)
    conn.row_factory = sqlite3.Row
    row = dict(conn.execute("SELECT * FROM eval_cases WHERE case_id = ?", (case_id,)).fetchone())
    conn.close()
    return row


class Gate:
    """A write that blocks the writer thread until released."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self):
        self.started.set()
        self.release.wait(WAIT)


# ----------------------------------------------------------------------
# R1.2 / R1.3 files and permissions
# ----------------------------------------------------------------------


def test_creates_private_directory_and_file(make_store, tmp_path):
    store = make_store()
    assert stat.S_IMODE((tmp_path / "db").stat().st_mode) == fs.DIR_MODE
    assert stat.S_IMODE(store.path.stat().st_mode) == fs.FILE_MODE
    conn = sqlite3.connect(store.path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == fs.SCHEMA_VERSION
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.close()


def test_existing_shared_directory_is_kept_with_a_warning(make_store, tmp_path, caplog):
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    make_store(path=shared / "feedback.sqlite3")
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755
    assert "accessible to other users" in caplog.text


def test_disabled_store_is_none_and_creates_no_file(tmp_path):
    assert get_feedback_store() is None  # defaults.yaml: feedback.enabled is false
    assert not (tmp_path / "data").exists()


def test_enabled_store_is_a_singleton_under_the_configured_path(feedback_enabled):
    store = get_feedback_store()
    assert store is get_feedback_store()
    assert str(store.path) == feedback_enabled.db_path


# ----------------------------------------------------------------------
# queries: insert and finalize once
# ----------------------------------------------------------------------


def test_insert_and_read_back_json_columns(make_store):
    store = make_store()
    store.insert_query(query(history_used=True, history=[{"role": "user", "content": "hi"}]))
    row = store.get_query("q1")
    assert row["history"] == [{"role": "user", "content": "hi"}]
    assert row["provenance"] == {"llm": {"backend": "openai"}}
    assert row["history_used"] is True
    assert row["feedback"] is None
    assert store.get_query("missing") is None


def test_insert_failure_raises(make_store):
    store = make_store()
    store.insert_query(query())
    with pytest.raises(sqlite3.IntegrityError):
        store.insert_query(query())


def test_finalize_updates_only_a_pending_row_once(make_store):
    store = make_store()
    store.insert_query(query())
    assert store.enqueue_finalize("q1", {"finalized_at": fs.utc_now(), "outcome": OUTCOME_ANSWERED, "answer": "a"})
    assert store.enqueue_finalize("q1", {"finalized_at": fs.utc_now(), "outcome": "error", "answer": "late"})
    assert store.wait_idle(WAIT)
    row = store.get_query("q1")
    assert (row["outcome"], row["answer"]) == (OUTCOME_ANSWERED, "a")


def test_finalize_rejects_columns_outside_the_finalization_set(make_store):
    with pytest.raises(ValueError):
        make_store().enqueue_finalize("q1", {"question": "rewritten"})


# ----------------------------------------------------------------------
# R2.6 writer: overflow, failure, delay, shutdown
# ----------------------------------------------------------------------


def test_full_queue_drops_the_write_and_counts_it(make_store, errors):
    store = make_store(queue_size=1)
    store.insert_query(query())
    gate = Gate()
    assert store._writer.submit(gate)
    assert gate.started.wait(WAIT)
    assert store._writer.submit(lambda: None)  # fills the only slot
    assert not store.enqueue_finalize("q1", {"finalized_at": fs.utc_now(), "outcome": OUTCOME_ANSWERED})
    assert errors.count == 1
    gate.release.set()
    assert store.wait_idle(WAIT)
    row = store.get_query("q1")
    assert (row["outcome"], row["finalized_at"]) == (OUTCOME_INCOMPLETE, None)


def test_failed_write_leaves_the_row_incomplete_and_counts_it(make_store, errors, monkeypatch):
    store = make_store()
    store.insert_query(query())
    real_connect = store._connect

    def failing_connect():
        if threading.current_thread().name == "feedback-writer":
            raise sqlite3.OperationalError("disk I/O error")
        return real_connect()

    monkeypatch.setattr(store, "_connect", failing_connect)
    assert store.enqueue_finalize("q1", {"finalized_at": fs.utc_now(), "outcome": OUTCOME_ANSWERED})
    assert store.wait_idle(WAIT)
    assert errors.count == 1
    row = store.get_query("q1")
    assert (row["outcome"], row["finalized_at"]) == (OUTCOME_INCOMPLETE, None)


def test_delayed_write_lands_after_the_delay(make_store):
    store = make_store()
    store.insert_query(query())
    gate = Gate()
    store._writer.submit(gate)
    assert gate.started.wait(WAIT)
    store.enqueue_finalize("q1", {"finalized_at": fs.utc_now(), "outcome": OUTCOME_ANSWERED})
    assert store.get_query("q1")["outcome"] == OUTCOME_INCOMPLETE
    gate.release.set()
    assert store.wait_idle(WAIT)
    assert store.get_query("q1")["outcome"] == OUTCOME_ANSWERED


def test_close_drops_queued_writes_and_lets_the_in_flight_write_finish(make_store, errors):
    store = make_store()
    store.insert_query(query())
    gate = Gate()
    finished = threading.Event()

    def in_flight():
        gate()
        store._run(lambda conn: conn.execute("UPDATE queries SET answer = 'in-flight' WHERE query_id = 'q1'"))
        finished.set()

    store._writer.submit(in_flight)
    assert gate.started.wait(WAIT)
    store.enqueue_finalize("q1", {"finalized_at": fs.utc_now(), "outcome": OUTCOME_ANSWERED})

    started = time.monotonic()
    assert store.close(grace=0.2) == 1  # the queued finalize; the in-flight write is still running
    assert time.monotonic() - started < WAIT
    assert errors.count == 1

    gate.release.set()
    assert finished.wait(WAIT)
    row = store.get_query("q1")
    assert (row["answer"], row["outcome"], row["finalized_at"]) == ("in-flight", OUTCOME_INCOMPLETE, None)

    assert not store.enqueue_finalize("q1", {"outcome": OUTCOME_ANSWERED})  # closed
    assert errors.count == 2


def test_close_with_an_idle_writer_drops_nothing(make_store, errors):
    store = make_store()
    store.insert_query(query())
    store.enqueue_finalize("q1", {"finalized_at": fs.utc_now(), "outcome": OUTCOME_ANSWERED})
    assert store.close(grace=WAIT) == 0
    assert errors.count == 0
    assert store.get_query("q1")["outcome"] == OUTCOME_ANSWERED


def test_threaded_inserts_all_land(make_store):
    store = make_store()

    def insert_many(worker):
        for i in range(25):
            store.insert_query(query(f"{worker}-{i}"))

    threads = [threading.Thread(target=insert_many, args=(w,)) for w in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    count = store._run(lambda conn: conn.execute("SELECT COUNT(*) FROM queries").fetchone()[0])
    assert count == 200


# ----------------------------------------------------------------------
# R5 retention
# ----------------------------------------------------------------------


def old(days):
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def test_purge_deletes_old_queries_and_feedback_but_keeps_cases(make_store):
    store = make_store()
    store.insert_query(query("old", created_at=old(40)))
    store.insert_query(query("new"))
    store.set_feedback("old", "up", None)
    add_case(store, query_id="old")
    assert store.purge_older_than(30) == fs.DeleteResult(deleted=1, checkpointed=True)
    assert store.get_query("old") is None
    assert store.get_query("new") is not None
    assert store._run(lambda conn: conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]) == 0
    assert case(store)["status"] == CASE_ACTIVE


def test_zero_retention_never_purges(make_store):
    store = make_store(retention_days=0)
    store.insert_query(query("old", created_at=old(4000)))
    assert store.purge_older_than(0) == fs.DeleteResult(deleted=0, checkpointed=True)
    store._last_purge = time.monotonic() - fs.PURGE_INTERVAL_SECONDS - 1
    store.insert_query(query("new"))
    assert store.wait_idle(WAIT)
    assert store.get_query("old") is not None


def test_write_path_schedules_a_purge_at_most_once_per_interval(make_store, monkeypatch):
    store = make_store()
    store.insert_query(query("old", created_at=old(40)))
    calls = []
    real = store.purge_older_than
    monkeypatch.setattr(store, "purge_older_than", lambda days: calls.append(days) or real(days))
    store._last_purge = time.monotonic() - fs.PURGE_INTERVAL_SECONDS - 1
    store.insert_query(query("a"))
    store.insert_query(query("b"))
    assert store.wait_idle(WAIT)
    assert calls == [30]
    assert store.get_query("old") is None


def on_disk(store, marker) -> bool:
    return any(marker.encode() in p.read_bytes() for p in store.path.parent.glob(store.path.name + "*"))


def test_retention_leaves_no_copy_of_the_purged_text_in_the_files(make_store):
    marker = "UNIQUE-MARKER-retention-91d0"
    store = make_store()
    store.insert_query(query("old", created_at=old(40), question=marker))
    store.set_feedback("old", "down", marker + "-comment")
    assert on_disk(store, marker)
    assert store.purge_older_than(30) == fs.DeleteResult(deleted=1, checkpointed=True)
    assert not on_disk(store, marker)


def test_retention_blocked_by_a_reader_warns_and_the_next_pass_finishes_it(make_store, caplog):
    marker = "UNIQUE-MARKER-retention-reader-5a2c"
    store = make_store()
    store._timeout = 0.2  # keep the busy wait short
    store.insert_query(query("old", created_at=old(40), question=marker))
    reader = sqlite3.connect(store.path)  # e.g. curate reading while the engine purges
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM queries").fetchone()
    try:
        with caplog.at_level("WARNING", logger=fs.logger.name):
            assert store.purge_older_than(30) == fs.DeleteResult(deleted=1, checkpointed=False)
        assert "blocked the checkpoint" in caplog.text
        assert store.get_query("old") is None
        assert on_disk(store, marker)
    finally:
        reader.rollback()
        reader.close()
    # Nothing left to delete, but the pass still checkpoints and finishes the earlier one.
    assert store.purge_older_than(30) == fs.DeleteResult(deleted=0, checkpointed=True)
    assert not on_disk(store, marker)


def test_a_blocked_retention_checkpoint_is_finished_after_a_restart(make_store, tmp_path):
    """Review of PR #161: the recovery must not live only in the store object's memory."""
    marker = "UNIQUE-MARKER-retention-restart-77b3"
    path = tmp_path / "db" / "feedback.sqlite3"
    store = make_store(path=path)
    store._timeout = 0.2
    store.insert_query(query("old", created_at=old(40), question=marker))
    reader = sqlite3.connect(path)
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM queries").fetchone()
    assert store.purge_older_than(30) == fs.DeleteResult(deleted=1, checkpointed=False)
    store.close(grace=WAIT)
    reader.rollback()  # the reader's transaction ends, its connection stays open

    restarted = make_store(path=path)  # e.g. the engine restarting runs retention at startup
    assert restarted.purge_older_than(30) == fs.DeleteResult(deleted=0, checkpointed=True)
    assert not on_disk(restarted, marker)
    reader.close()


def finalize_grown(store, query_id):
    """Finalization fills the answer: the row grows and SQLite moves it, freeing the old copy."""
    store.enqueue_finalize(
        query_id, {"answer": "x" * 700, "outcome": OUTCOME_ANSWERED, "finalized_at": fs.utc_now()}
    )
    assert store.wait_idle(WAIT)


@pytest.mark.parametrize("remove", ["purge_query", "retention"])
def test_no_earlier_copy_of_a_finalized_row_survives_its_removal(make_store, remove):
    """Review of PR #161: pending -> finalized -> purged, between live neighbouring rows."""
    marker = f"UNIQUE-MARKER-moved-row-{remove}"
    store = make_store()
    store.insert_query(query("before"))
    store.insert_query(query("target", created_at=old(40), question=marker))
    store.insert_query(query("after"))
    finalize_grown(store, "target")
    if remove == "purge_query":
        assert store.purge_query("target") == fs.DeleteResult(deleted=1, checkpointed=True)
    else:
        assert store.purge_older_than(30) == fs.DeleteResult(deleted=1, checkpointed=True)
    assert store.get_query("before") is not None and store.get_query("after") is not None
    assert not on_disk(store, marker)


def legacy_store_with_a_stale_copy(path, marker):
    """A version-1 file: rows written without secure_delete, one already purged."""
    store = FeedbackStore(path, timeout=0.2, queue_size=10, retention_days=0)
    plain = sqlite3.connect
    store._connect = lambda: _plain_connection(plain, path)
    store.insert_query(query("before"))
    store.insert_query(query("target", question=marker))
    store.insert_query(query("after"))
    finalize_grown(store, "target")
    store.purge_query("target")
    store.close(grace=WAIT)
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version={fs._UNSCRUBBED_SCHEMA_VERSION}")
    conn.commit()
    conn.close()


def _plain_connection(connect, path):
    conn = connect(path, timeout=0.2)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    # Explicit: some SQLite builds (e.g. Debian/Ubuntu's) default secure_delete to on.
    conn.execute("PRAGMA secure_delete=OFF")
    return conn


def user_version(path) -> int:
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA user_version").fetchone()[0]
    finally:
        conn.close()


def test_opening_a_version_1_store_removes_earlier_row_copies_once(make_store, tmp_path):
    marker = "UNIQUE-MARKER-legacy-scrub-0c5d"
    path = tmp_path / "db" / "feedback.sqlite3"
    path.parent.mkdir(mode=0o700)
    legacy_store_with_a_stale_copy(path, marker)
    assert any(marker.encode() in p.read_bytes() for p in path.parent.glob(path.name + "*"))

    store = make_store(path=path)
    assert user_version(path) == fs.SCHEMA_VERSION
    assert not on_disk(store, marker)
    assert store.get_query("before") is not None and store.get_query("after") is not None


def test_a_blocked_scrub_is_retried_on_the_next_open(make_store, tmp_path, caplog):
    marker = "UNIQUE-MARKER-legacy-retry-6e1a"
    path = tmp_path / "db" / "feedback.sqlite3"
    path.parent.mkdir(mode=0o700)
    legacy_store_with_a_stale_copy(path, marker)
    writer = sqlite3.connect(path)
    writer.execute("BEGIN IMMEDIATE")  # another process holds the write lock
    try:
        with caplog.at_level("WARNING", logger=fs.logger.name):
            store = FeedbackStore(path, timeout=0.2, queue_size=10, retention_days=0)
            store.close(grace=WAIT)
        assert "could not vacuum" in caplog.text
        assert user_version(path) == fs._UNSCRUBBED_SCHEMA_VERSION
    finally:
        writer.rollback()
        writer.close()
    store = make_store(path=path)
    assert user_version(path) == fs.SCHEMA_VERSION
    assert not on_disk(store, marker)


def test_purge_query_removes_the_query_and_its_feedback_but_keeps_cases(make_store):
    marker = "UNIQUE-MARKER-purge-query-3e77"
    store = make_store()
    store.insert_query(query("q1", question=marker))
    store.insert_query(query("q2"))
    store.set_feedback("q1", "up", None)
    add_case(store, query_id="q1")
    assert store.purge_query("q1") == fs.DeleteResult(deleted=1, checkpointed=True)
    assert store.get_query("q1") is None
    assert store.get_query("q2") is not None
    assert store._run(lambda conn: conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]) == 0
    assert case(store)["status"] == CASE_ACTIVE
    assert not on_disk(store, marker)
    assert store.purge_query("nope") == fs.DeleteResult(deleted=0, checkpointed=True)


# ----------------------------------------------------------------------
# R4.2 feedback and open cases
# ----------------------------------------------------------------------


def test_feedback_on_unknown_query_is_false(make_store):
    assert make_store().set_feedback("missing", "up", None) is False


def test_feedback_is_replaced(make_store):
    store = make_store()
    store.insert_query(query())
    store.set_feedback("q1", "up", "good")
    store.set_feedback("q1", "down", "actually wrong")
    assert store.get_query("q1")["feedback"]["rating"] == "down"
    assert store.get_query("q1")["feedback"]["comment"] == "actually wrong"


def test_up_down_up_returns_the_case_to_its_reviewed_state(make_store):
    store = make_store()
    store.insert_query(query())
    store.set_feedback("q1", "up", None)
    add_case(store, rating_at_review="up")

    store.set_feedback("q1", "down", "wrong source")
    c = case(store)
    assert (c["status"], c["pending_rating"], c["pending_comment"]) == (CASE_NEEDS_REVIEW, "down", "wrong source")

    store.set_feedback("q1", "down", "really wrong")  # still differs: pending follows the latest
    assert (case(store)["status"], case(store)["pending_comment"]) == (CASE_NEEDS_REVIEW, "really wrong")

    store.set_feedback("q1", "up", None)
    c = case(store)
    assert (c["status"], c["pending_rating"], c["pending_comment"]) == (CASE_ACTIVE, None, None)
    assert (c["question"], c["contexts"], c["rating_at_review"]) == ("q", '["ctx"]', "up")


def test_comment_only_change_updates_pending_comment_and_keeps_status(make_store):
    store = make_store()
    store.insert_query(query())
    store.set_feedback("q1", "up", None)
    add_case(store, rating_at_review="up")
    store.set_feedback("q1", "up", "still good")
    c = case(store)
    assert (c["status"], c["pending_rating"], c["pending_comment"]) == (CASE_ACTIVE, None, "still good")


def test_case_promoted_without_a_rating_needs_review_on_first_rating(make_store):
    store = make_store()
    store.insert_query(query())
    add_case(store, rating_at_review=None)
    store.set_feedback("q1", "up", None)
    assert (case(store)["status"], case(store)["pending_rating"]) == (CASE_NEEDS_REVIEW, "up")


def test_retired_case_is_untouched(make_store):
    store = make_store()
    store.insert_query(query())
    add_case(store, rating_at_review="up", status=CASE_RETIRED)
    store.set_feedback("q1", "down", None)
    c = case(store)
    assert (c["status"], c["pending_rating"]) == (CASE_RETIRED, None)


@pytest.fixture
def widened_gap(make_store, monkeypatch):
    """A store whose writer pauses between taking a write off the queue and running it."""
    store = make_store()
    q = store._writer._queue
    real_get = q.get
    in_gap, leave_gap = threading.Event(), threading.Event()

    def slow_get(*args, **kwargs):
        item = real_get(*args, **kwargs)
        in_gap.set()
        leave_gap.wait(WAIT)
        return item

    monkeypatch.setattr(q, "get", slow_get)
    time.sleep(3 * fs._WRITER_POLL_SECONDS)  # let the writer's current get() time out
    return store, in_gap, leave_gap


def test_close_waits_for_a_write_taken_but_not_yet_started(widened_gap, errors):
    store, in_gap, leave_gap = widened_gap
    ran = threading.Event()
    store._writer.submit(ran.set)
    assert in_gap.wait(WAIT)
    result = {}
    closer = threading.Thread(target=lambda: result.update(dropped=store.close(grace=WAIT)))
    closer.start()
    time.sleep(0.2)
    assert closer.is_alive()  # close() accounts for the write in the gap
    leave_gap.set()
    closer.join(WAIT)
    assert ran.is_set() and result["dropped"] == 0 and errors.count == 0


def test_write_in_the_gap_when_grace_expires_is_counted_not_lost(widened_gap, errors):
    store, in_gap, leave_gap = widened_gap
    ran = threading.Event()
    store._writer.submit(ran.set)
    assert in_gap.wait(WAIT)
    assert store.close(grace=0.1) == 0
    leave_gap.set()
    assert store.wait_idle(WAIT)
    assert not ran.is_set()
    assert errors.count == 1
