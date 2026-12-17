"""Curate captured queries into eval cases and export them (specs/rag-feedback-loop R7).

Reads the query-capture store (``feedback.db_path``, or ``--db``). Promotion freezes a
snapshot of a query into an eval case; ``export`` writes a collection's active cases in the
schema of ``eval/baseline_dataset.json`` for ``eval.run_eval --dataset``.

Usage:
    poetry run python -m eval.curate stats [--since DAYS] [--collection C]
    poetry run python -m eval.curate list [--rating up|down] [--outcome O] [--status S] [--collection C]
    poetry run python -m eval.curate show <query_id> | show --case <case_id>
    poetry run python -m eval.curate promote <query_id> [--sources 1,3] [--context-file PATH ...]
                                     [--distractors] [--question TEXT] [--type T] [--ground-truth TEXT]
    poetry run python -m eval.curate reject <query_id> [--note TEXT]
    poetry run python -m eval.curate cases [--status S] [--collection C]
    poetry run python -m eval.curate review <case_id> (--accept | --retire | relabel options)
    poetry run python -m eval.curate retire <case_id> [--note TEXT]
    poetry run python -m eval.curate delete <case_id> | delete --all-retired --yes
    poetry run python -m eval.curate checkpoint
    poetry run python -m eval.curate export --collection C [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from src.config.settings import get_settings
from src.utils.feedback_store import (
    CASE_ACTIVE,
    CASE_NEEDS_REVIEW,
    CASE_RETIRED,
    CASE_STATUSES,
    CURATION_REJECTED,
    CURATION_STATUSES,
    OUTCOME_ANSWERED,
    OUTCOME_ERROR,
    OUTCOME_INCOMPLETE,
    OUTCOME_NO_SOURCE,
    FeedbackStore,
    utc_now,
)

_EVAL_DIR = Path(__file__).resolve().parent
DATASETS_DIR = _EVAL_DIR / "datasets"

EXIT_OK = 0
EXIT_REFUSED = 1
# Deleted, but another connection blocked the WAL checkpoint: content may remain on disk.
EXIT_CONTENT_MAY_REMAIN = 3

CONTENT_MAY_REMAIN = (
    "another connection (the engine, with capture on) is reading the store, so the deleted "
    "content may remain in the database files until a full checkpoint: stop the engine and run "
    "`python -m eval.curate checkpoint`"
)

RATING_UP = "up"
RATING_DOWN = "down"
RATINGS = (RATING_UP, RATING_DOWN)
OUTCOMES = (OUTCOME_ANSWERED, OUTCOME_NO_SOURCE, OUTCOME_ERROR, OUTCOME_INCOMPLETE)

DEFAULT_CASE_TYPE = "factual"
NEGATIVE_CASE_TYPE = "negative"
SAMPLE_ORIGIN = "feedback"
DATASET_VERSION = "1.0.0"
PROVENANCE_OBSERVED = "observed"

EXPORT_FILE_MODE = 0o600
SQLITE_HEADER = b"SQLite format 3\x00"

DEFAULT_LIST_LIMIT = 50
QUESTION_PREVIEW_CHARS = 70
_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")

DOWN_NEEDS_DECISION = (
    "this query was rated down: pass --context-file (the correct passage) or --distractors "
    "(the cited passages do not answer it)"
)


UP_ON_NEGATIVE = (
    "the new rating is up on a negative case: relabel it (--context-file with the passages that answer it) "
    "or --retire"
)


class Refusal(Exception):
    """A curation step that the rules do not allow; the message says why."""


class Incomplete(Exception):
    """The step took effect, but not completely; the message says what remains."""


@dataclass(frozen=True)
class Label:
    type: str
    contexts: list[str]


# ----------------------------------------------------------------------------- labelling rules


def select(items: Sequence[str], spec: Optional[str]) -> list[str]:
    """``spec`` is a 1-based list like ``"1,3"``; ``None`` selects everything."""
    if spec is None:
        return list(items)
    try:
        indices = [int(part) for part in spec.split(",") if part.strip()]
    except ValueError as e:
        raise Refusal(f"--sources takes numbers like 1,3 (got {spec!r})") from e
    if not indices:
        raise Refusal("--sources selects nothing")
    if len(set(indices)) != len(indices):
        raise Refusal(f"--sources repeats a number ({spec})")
    out_of_range = [i for i in indices if not 1 <= i <= len(items)]
    if out_of_range:
        raise Refusal(f"--sources {out_of_range} out of range: there are {len(items)} to choose from")
    return [items[i - 1] for i in indices]


def read_context_files(paths: Sequence[str]) -> list[str]:
    contexts = []
    for path in paths:
        try:
            text = Path(path).read_text(encoding="utf-8").strip()
        except OSError as e:
            raise Refusal(f"cannot read --context-file {path}: {e}") from e
        if not text:
            raise Refusal(f"--context-file {path} is empty")
        contexts.append(text)
    return contexts


def select_cited(cited: Sequence[str], spec: Optional[str]) -> list[str]:
    """``cited`` holds every source's excerpt in ``show`` order ("" when a source has none).

    ``--sources`` numbers match ``show``; picking a source without an excerpt is refused.
    Without ``--sources``, every non-empty excerpt is kept.
    """
    if spec is None:
        return [text for text in cited if text]
    chosen = select(cited, spec)
    numbers = [part.strip() for part in spec.split(",") if part.strip()]  # as select() parses them
    empty = [n for n, text in zip(numbers, chosen) if not text]
    if empty:
        raise Refusal(f"source {', '.join(empty)} has no excerpt to use")
    return chosen


def label_promotion(
    *,
    rating: Optional[str],
    outcome: str,
    cited: Sequence[str],
    sources: Optional[str],
    context_files: Sequence[str],
    distractors: bool,
    case_type: Optional[str],
) -> Label:
    """Spec R7.2: what a query may be promoted as, given its rating and outcome.

    ``cited`` lists every source's excerpt in ``show`` order, "" for a source without one.
    """
    has_cited = any(cited)
    if context_files and (distractors or sources is not None):
        raise Refusal("--context-file replaces the cited passages: do not combine it with --sources or --distractors")
    if distractors:
        if case_type not in (None, NEGATIVE_CASE_TYPE):
            raise Refusal(f"--distractors makes a {NEGATIVE_CASE_TYPE} case; --type {case_type} conflicts")
        if outcome != OUTCOME_ANSWERED or not has_cited:
            raise Refusal(f"--distractors needs cited passages to avoid; this {outcome} query has none")
        return Label(NEGATIVE_CASE_TYPE, select_cited(cited, sources))
    if case_type == NEGATIVE_CASE_TYPE:
        raise Refusal(f"a {NEGATIVE_CASE_TYPE} case is made with --distractors")
    if context_files:
        return Label(case_type or DEFAULT_CASE_TYPE, list(context_files))
    if outcome != OUTCOME_ANSWERED or not has_cited:
        raise Refusal(f"this {outcome} query has no cited passages to use: pass --context-file")
    if rating == RATING_DOWN:
        raise Refusal(DOWN_NEEDS_DECISION)
    return Label(case_type or DEFAULT_CASE_TYPE, select_cited(cited, sources))


def label_review(
    case: dict[str, Any],
    *,
    sources: Optional[str],
    context_files: Sequence[str],
    distractors: bool,
) -> Label:
    """Relabel a frozen case from its own snapshot (the source query may be gone)."""
    if context_files and (distractors or sources is not None):
        raise Refusal("--context-file replaces the frozen contexts: do not combine it with --sources or --distractors")
    frozen = case["contexts"]
    if context_files:
        case_type = case["type"] if case["type"] != NEGATIVE_CASE_TYPE else DEFAULT_CASE_TYPE
        return Label(case_type, list(context_files))
    if distractors:
        if not frozen:
            raise Refusal("--distractors needs at least one frozen context")
        return Label(NEGATIVE_CASE_TYPE, select(frozen, sources))
    return Label(case["type"], select(frozen, sources))


# ----------------------------------------------------------------------------- store access


def open_store(db: Optional[str]) -> FeedbackStore:
    settings = get_settings().feedback
    path = Path(db or settings.db_path)
    if not path.is_file():
        raise Refusal(f"no feedback store at {path}: turn on feedback capture or pass --db")
    with open(path, "rb") as f:
        if f.read(len(SQLITE_HEADER)) != SQLITE_HEADER:
            raise Refusal(f"{path} is not a SQLite database")
    try:
        # Curation never applies retention: retention_days=0.
        return FeedbackStore(
            path, timeout=settings.db_timeout_seconds, queue_size=settings.writer_queue_size, retention_days=0
        )
    except sqlite3.Error as e:
        raise Refusal(f"cannot open the feedback store at {path}: {e}") from e


def require_query(store: FeedbackStore, query_id: str) -> dict[str, Any]:
    query = store.get_query(query_id)
    if query is None:
        raise Refusal(f"unknown query {query_id} (never captured, or purged by retention)")
    return query


def require_case(store: FeedbackStore, case_id: str) -> dict[str, Any]:
    case = store.get_case(case_id)
    if case is None:
        raise Refusal(f"unknown case {case_id}")
    return case


def preview(text: Optional[str]) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= QUESTION_PREVIEW_CHARS else text[: QUESTION_PREVIEW_CHARS - 1] + "…"


def rate(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "n/a"


# ----------------------------------------------------------------------------- commands


def cmd_stats(store: FeedbackStore, args: argparse.Namespace) -> None:
    since = (datetime.now(timezone.utc) - timedelta(days=args.since)).isoformat() if args.since else None
    s = store.stats(since=since, collection=args.collection)
    outcomes, ratings, cases = s["outcomes"], s["ratings"], s["cases"]
    total = sum(outcomes.values())
    rated = sum(ratings.values())
    scope = [f"last {args.since} days" if args.since else "all time"]
    if args.collection:
        scope.append(f"collection {args.collection}")
    print(f"Queries ({', '.join(scope)}): {total}")
    for outcome in OUTCOMES:
        print(f"  {outcome:<11} {outcomes.get(outcome, 0):>6}  {rate(outcomes.get(outcome, 0), total)}")
    print(f"Rated: {rated} ({rate(rated, total)} of queries)")
    print(
        f"  up {ratings.get(RATING_UP, 0)}  down {ratings.get(RATING_DOWN, 0)}  "
        f"thumbs-up rate {rate(ratings.get(RATING_UP, 0), rated)}"
    )
    print(f"Corrective retrieval: {s['corrective_triggered']} ({rate(s['corrective_triggered'], total)})")
    print(
        f"Verification failed: {s['verification_failed']} of {s['verification_ran']} verified "
        f"({rate(s['verification_failed'], s['verification_ran'])})"
    )
    print("Eval cases: " + ", ".join(f"{status} {cases.get(status, 0)}" for status in CASE_STATUSES))


def cmd_list(store: FeedbackStore, args: argparse.Namespace) -> None:
    rows = store.list_queries(
        rating=args.rating, outcome=args.outcome, collection=args.collection, status=args.status, limit=args.limit
    )
    if not rows:
        print("No matching queries.")
        return
    for row in rows:
        print(
            f"{row['query_id']}  {row['created_at'][:19]}  {row['collection_name'] or '-':<20}  "
            f"{row['outcome']:<10}  {row['rating'] or '-':<4}  {row['curation_status']:<8}  {preview(row['question'])}"
        )


def cmd_show(store: FeedbackStore, args: argparse.Namespace) -> None:
    if args.case:
        case = require_case(store, args.id)
        case["contexts"] = [{"n": i, "text": text} for i, text in enumerate(case["contexts"], 1)]
        print(json.dumps(case, indent=2, ensure_ascii=False))
        return
    query = require_query(store, args.id)
    query["sources"] = [{"n": i, **source} for i, source in enumerate(query["sources"], 1)]
    open_case = store.open_case_for(args.id)
    query["open_case"] = {"case_id": open_case["case_id"], "status": open_case["status"]} if open_case else None
    print(json.dumps(query, indent=2, ensure_ascii=False))


def cmd_promote(store: FeedbackStore, args: argparse.Namespace) -> None:
    query = require_query(store, args.query_id)
    existing = store.open_case_for(args.query_id)
    if existing is not None:
        raise Refusal(
            f"query already has case {existing['case_id']} ({existing['status']}): use review {existing['case_id']}"
        )
    if query["history_used"] and not args.question:
        raise Refusal("this query was asked with chat history: pass --question with a self-contained rewrite")
    rating = (query["feedback"] or {}).get("rating")
    cited = [source.get("excerpt") or "" for source in query["sources"]]
    label = label_promotion(
        rating=rating,
        outcome=query["outcome"],
        cited=cited,
        sources=args.sources,
        context_files=read_context_files(args.context_file),
        distractors=args.distractors,
        case_type=args.type,
    )
    case_id = uuid.uuid4().hex
    store.promote(
        {
            "case_id": case_id,
            "query_id": args.query_id,
            "collection_name": query["collection_name"],
            "question": args.question or query["question"],
            "original_question": query["question"],
            "history_used": query["history_used"],
            "type": label.type,
            "contexts": label.contexts,
            "ground_truth": args.ground_truth,
            "rating_at_review": rating,
            "provenance": query["provenance"],
            "status": CASE_ACTIVE,
            "reviewed_at": utc_now(),
            "note": args.note,
        }
    )
    print(f"Promoted {args.query_id} as case {case_id}: {label.type}, {len(label.contexts)} context(s)")


def cmd_reject(store: FeedbackStore, args: argparse.Namespace) -> None:
    require_query(store, args.query_id)
    existing = store.open_case_for(args.query_id)
    if existing is not None:
        raise Refusal(f"query has case {existing['case_id']}: use retire {existing['case_id']}")
    store.set_curation_status(args.query_id, CURATION_REJECTED, args.note)
    print(f"Rejected {args.query_id}")


def cmd_cases(store: FeedbackStore, args: argparse.Namespace) -> None:
    cases = store.list_cases(status=args.status, collection=args.collection)
    if not cases:
        print("No matching cases.")
        return
    for case in cases:
        pending = f" pending:{case['pending_rating']}" if case["pending_rating"] else ""
        print(
            f"{case['case_id']}  {case['status']:<12}  {case['type']:<10}  {case['collection_name'] or '-':<20}  "
            f"{case['rating_at_review'] or '-':<4}{pending}  {preview(case['question'])}"
        )


def cmd_review(store: FeedbackStore, args: argparse.Namespace) -> None:
    case = require_case(store, args.case_id)
    if case["status"] == CASE_RETIRED:
        raise Refusal("this case is retired: promote its query again to make a new case")
    relabel = args.sources is not None or bool(args.context_file) or args.distractors or args.question is not None
    if args.accept or args.retire:
        if relabel or (args.accept and args.retire):
            raise Refusal("--accept and --retire are used alone")
        if args.retire:
            store.update_case(args.case_id, {"status": CASE_RETIRED, "note": keep_note(case, args.note)})
            print(f"Retired case {args.case_id}")
            return
        if case["status"] != CASE_NEEDS_REVIEW:
            raise Refusal("--accept applies to a case in needs_review; this one is active")
        if case["pending_rating"] == RATING_DOWN and case["type"] != NEGATIVE_CASE_TYPE:
            raise Refusal(
                "the new rating is down on a positive case: relabel it (--context-file or --distractors) or --retire"
            )
        if case["pending_rating"] == RATING_UP and case["type"] == NEGATIVE_CASE_TYPE:
            raise Refusal(UP_ON_NEGATIVE)
        fields = {"rating_at_review": case["pending_rating"]}
    else:
        if not relabel:
            raise Refusal("nothing to do: pass --accept, --retire, --question or a relabel option")
        effective_rating = case["pending_rating"] if case["status"] == CASE_NEEDS_REVIEW else case["rating_at_review"]
        context_files = read_context_files(args.context_file)
        label = label_review(case, sources=args.sources, context_files=context_files, distractors=args.distractors)
        # A new down vote on a positive case needs the curator's decision (R7.2); an active case
        # was already reviewed under that rule, so rewording or narrowing it is fine.
        unreviewed_down = case["status"] == CASE_NEEDS_REVIEW and case["pending_rating"] == RATING_DOWN
        if unreviewed_down and label.type != NEGATIVE_CASE_TYPE and not context_files:
            raise Refusal(DOWN_NEEDS_DECISION)
        # Mirror of --accept: a new thumbs-up says the cited passages did answer it, so the case
        # cannot stay negative; only --context-file (a positive relabel) or --retire resolves it.
        unreviewed_up = case["status"] == CASE_NEEDS_REVIEW and case["pending_rating"] == RATING_UP
        if unreviewed_up and label.type == NEGATIVE_CASE_TYPE:
            raise Refusal(UP_ON_NEGATIVE)
        fields = {"type": label.type, "contexts": label.contexts, "rating_at_review": effective_rating}
        if args.question is not None:
            fields["question"] = args.question
    store.update_case(
        args.case_id,
        {
            **fields,
            "status": CASE_ACTIVE,
            "pending_rating": None,
            "pending_comment": None,
            "reviewed_at": utc_now(),
            "note": keep_note(case, args.note),
        },
    )
    print(f"Reviewed case {args.case_id}: active")


def keep_note(case: dict[str, Any], note: Optional[str]) -> Optional[str]:
    """A new note replaces the old one; no ``--note`` keeps it."""
    return note if note is not None else case["note"]


def cmd_retire(store: FeedbackStore, args: argparse.Namespace) -> None:
    case = require_case(store, args.case_id)
    if case["status"] == CASE_RETIRED:
        raise Refusal("this case is already retired")
    store.update_case(args.case_id, {"status": CASE_RETIRED, "note": keep_note(case, args.note)})
    print(f"Retired case {args.case_id}")


def cmd_delete(store: FeedbackStore, args: argparse.Namespace) -> None:
    """Remove cases from the store for good (retire only hides them from exports)."""
    if args.all_retired == (args.case_id is not None):
        raise Refusal("pass either a case id or --all-retired")
    if args.case_id is not None:
        cases = [require_case(store, args.case_id)]
    else:
        cases = store.list_cases(status=CASE_RETIRED)
        if not cases:
            print("No retired cases to delete.")
            return
        if not args.yes:
            raise Refusal(f"this would permanently delete {len(cases)} retired case(s): add --yes to confirm")
    result = store.delete_cases([case["case_id"] for case in cases])
    print(f"Deleted {result.deleted} case(s) from the store.")
    collections = sorted({case["collection_name"] or "-" for case in cases})
    print(
        "Earlier exports may still contain them: re-export or delete "
        + ", ".join(str(default_export_path(c)) for c in collections)
    )
    for query_id in sorted({case["query_id"] for case in cases}):
        if store.get_query(query_id) is not None:
            print(
                f"Source query {query_id} still holds the same question and excerpts until retention "
                f"removes it: python -m eval.curate purge {query_id}"
            )
    if not result.checkpointed:
        raise Incomplete(CONTENT_MAY_REMAIN)


def cmd_purge(store: FeedbackStore, args: argparse.Namespace) -> None:
    """Remove one captured query and its feedback for good, before retention would."""
    require_query(store, args.query_id)
    result = store.purge_query(args.query_id)
    print(f"Purged query {args.query_id} and its feedback from the store.")
    kept = [case["case_id"] for case in store.list_cases() if case["query_id"] == args.query_id]
    if kept:
        print(f"Eval cases promoted from it are kept ({', '.join(kept)}): `delete <case_id>` removes them.")
    if not result.checkpointed:
        raise Incomplete(CONTENT_MAY_REMAIN)


def cmd_checkpoint(store: FeedbackStore, args: argparse.Namespace) -> None:
    """Finish what an interrupted delete could not: flush and truncate the write-ahead log."""
    if not store.checkpoint():
        raise Incomplete("another connection is still reading the store: stop the engine and run this again")
    print("Checkpoint complete: the write-ahead log is empty.")


def _embedding_key(case: dict[str, Any]) -> Optional[tuple]:
    observation = (case["provenance"] or {}).get("collection_embedding") or {}
    if observation.get("status") != PROVENANCE_OBSERVED or not observation.get("value"):
        return None
    value = observation["value"]
    return (value.get("model_name"), value.get("type"), value.get("embedding_strategy"))


def build_dataset(
    cases: list[dict[str, Any]], collection: str, *, allow_unknown: bool, allow_mixed: bool
) -> dict[str, Any]:
    """Spec R7.4: the active cases of one collection in the baseline dataset schema."""
    active = [case for case in cases if case["status"] == CASE_ACTIVE]
    skipped = sum(1 for case in cases if case["status"] == CASE_NEEDS_REVIEW)
    if not active:
        raise Refusal(f"no active cases for collection {collection} ({skipped} awaiting review)")
    keys = [_embedding_key(case) for case in active]
    unknown = sum(1 for key in keys if key is None)
    if unknown and not allow_unknown:
        raise Refusal(
            f"{unknown} case(s) have unknown collection embedding provenance: "
            "pass --allow-unknown-provenance to export them anyway"
        )
    observed = sorted({key for key in keys if key is not None}, key=lambda k: tuple(str(part) for part in k))
    if len(observed) > 1 and not allow_mixed:
        raise Refusal(
            f"cases were captured against {len(observed)} different collection embeddings: "
            "pass --allow-mixed-provenance to export them together"
        )
    return {
        "version": DATASET_VERSION,
        "description": f"Reviewed feedback cases for collection {collection} (eval.curate export).",
        "metadata": {
            "collection": collection,
            "exported_at": utc_now(),
            "case_count": len(active),
            "collection_embedding": [{"model_name": m, "type": t, "embedding_strategy": s} for m, t, s in observed],
            "unknown_provenance_count": unknown,
            "mixed_provenance": len(observed) > 1,
            "skipped_needs_review": skipped,
        },
        "samples": [
            {
                "question": case["question"],
                "ground_truth": case["ground_truth"],
                "contexts": case["contexts"],
                "type": case["type"],
                "origin": SAMPLE_ORIGIN,
                "case_id": case["case_id"],
                "query_id": case["query_id"],
                "collection_name": case["collection_name"],
                "rating_at_review": case["rating_at_review"],
            }
            for case in active
        ],
    }


def default_export_path(collection: str) -> Path:
    return DATASETS_DIR / f"feedback-{_UNSAFE_FILENAME_CHARS.sub('_', collection)}.json"


def write_atomically(path: Path, data: dict[str, Any]) -> None:
    """Write via a temporary file and rename; the file is owner-only (it holds real user data)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, EXPORT_FILE_MODE)
    try:
        os.fchmod(fd, EXPORT_FILE_MODE)  # an existing tmp file keeps its old mode through O_CREAT
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            f.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    finally:
        if fd != -1:
            os.close(fd)
    os.replace(tmp, path)


def cmd_export(store: FeedbackStore, args: argparse.Namespace) -> None:
    dataset = build_dataset(
        store.list_cases(collection=args.collection),
        args.collection,
        allow_unknown=args.allow_unknown_provenance,
        allow_mixed=args.allow_mixed_provenance,
    )
    out = Path(args.out) if args.out else default_export_path(args.collection)
    write_atomically(out, dataset)
    meta = dataset["metadata"]
    print(f"Exported {meta['case_count']} case(s) to {out}")
    if meta["skipped_needs_review"]:
        print(f"Skipped {meta['skipped_needs_review']} case(s) awaiting review")


# ----------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.curate", description=__doc__.split("\n")[0])
    parser.add_argument("--db", help="feedback store path (default: feedback.db_path from config)")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    p = sub.add_parser("stats", help="quality signals: outcomes, ratings, pipeline signals, cases")
    p.add_argument("--since", type=int, metavar="DAYS")
    p.add_argument("--collection")

    p = sub.add_parser("list", help="captured queries, newest first")
    p.add_argument("--rating", choices=RATINGS)
    p.add_argument("--outcome", choices=OUTCOMES)
    p.add_argument("--status", choices=CURATION_STATUSES)
    p.add_argument("--collection")
    p.add_argument("--limit", type=int, default=DEFAULT_LIST_LIMIT)

    p = sub.add_parser("show", help="one query with numbered sources (or a case with --case)")
    p.add_argument("id")
    p.add_argument("--case", action="store_true", help="the id is a case id")

    p = sub.add_parser("promote", help="freeze a query into an eval case")
    p.add_argument("query_id")
    p.add_argument("--sources", help="cited sources to keep, numbered as in `show` (e.g. 1,3)")
    p.add_argument(
        "--context-file",
        action="append",
        default=[],
        metavar="PATH",
        help="a correct passage (repeatable); replaces the cited sources",
    )
    p.add_argument(
        "--distractors", action="store_true", help="the cited sources do not answer the question: make a negative case"
    )
    p.add_argument("--question", help="self-contained rewrite (required when chat history was used)")
    p.add_argument("--type", help=f"case type (default {DEFAULT_CASE_TYPE})")
    p.add_argument("--ground-truth")
    p.add_argument("--note")

    p = sub.add_parser("reject", help="mark a query as not useful for evaluation")
    p.add_argument("query_id")
    p.add_argument("--note")

    p = sub.add_parser("cases", help="eval cases, oldest review first")
    p.add_argument("--status", choices=CASE_STATUSES)
    p.add_argument("--collection")

    p = sub.add_parser("review", help="re-review a case from its frozen snapshot")
    p.add_argument("case_id")
    p.add_argument("--accept", action="store_true", help="keep the content and take the new rating")
    p.add_argument("--retire", action="store_true")
    p.add_argument("--sources", help="frozen contexts to keep, numbered as in `show --case`")
    p.add_argument("--context-file", action="append", default=[], metavar="PATH")
    p.add_argument("--distractors", action="store_true")
    p.add_argument("--question")
    p.add_argument("--note")

    p = sub.add_parser("retire", help="drop a case from future exports")
    p.add_argument("case_id")
    p.add_argument("--note")

    p = sub.add_parser("delete", help="permanently remove cases from the store (retire only hides them)")
    p.add_argument("case_id", nargs="?")
    p.add_argument("--all-retired", action="store_true", help="every retired case")
    p.add_argument("--yes", action="store_true", help="confirm --all-retired")

    p = sub.add_parser("purge", help="permanently remove a captured query and its feedback (before retention)")
    p.add_argument("query_id")

    sub.add_parser("checkpoint", help="flush the write-ahead log (after a delete or purge that reported exit 3)")

    p = sub.add_parser("export", help="write a collection's active cases as an eval dataset")
    p.add_argument("--collection", required=True)
    p.add_argument("--out", help="default: eval/datasets/feedback-<collection>.json")
    p.add_argument("--allow-unknown-provenance", action="store_true")
    p.add_argument("--allow-mixed-provenance", action="store_true")
    return parser


COMMANDS = {
    "stats": cmd_stats,
    "list": cmd_list,
    "show": cmd_show,
    "promote": cmd_promote,
    "reject": cmd_reject,
    "cases": cmd_cases,
    "review": cmd_review,
    "retire": cmd_retire,
    "delete": cmd_delete,
    "purge": cmd_purge,
    "checkpoint": cmd_checkpoint,
    "export": cmd_export,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        store = open_store(args.db)
    except Refusal as e:
        print(f"refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        COMMANDS[args.command](store, args)
    except Refusal as e:
        print(f"refused: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except Incomplete as e:
        print(f"warning: {e}", file=sys.stderr)
        return EXIT_CONTENT_MAY_REMAIN
    finally:
        store.close(get_settings().feedback.writer_shutdown_grace_seconds)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
