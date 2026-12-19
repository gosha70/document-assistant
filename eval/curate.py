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
    poetry run python -m eval.curate judge [--limit N] [--collection C] [--since DAYS] [--rejudge] [--yes]
    poetry run python -m eval.curate checkpoint
    poetry run python -m eval.curate export --collection C [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.config.settings import get_settings
from src.utils import curation
from src.utils.curation import (
    DEFAULT_CASE_TYPE,
    ACCEPT_RETIRE_ALONE,
    OUTCOMES,
    RATING_DOWN,
    RATING_UP,
    RATINGS,
    Refusal,
    build_dataset,
    require_case,
    require_query,
)
from src.utils.feedback_store import (
    CASE_RETIRED,
    CASE_STATUSES,
    CURATION_STATUSES,
    FeedbackStore,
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

EXPORT_FILE_MODE = 0o600
SQLITE_HEADER = b"SQLite format 3\x00"

QUESTION_PREVIEW_CHARS = 70

class Incomplete(Exception):
    """The step took effect, but not completely; the message says what remains."""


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


def preview(text: Optional[str]) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= QUESTION_PREVIEW_CHARS else text[: QUESTION_PREVIEW_CHARS - 1] + "…"


def rate(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "n/a"


# ----------------------------------------------------------------------------- commands


def cmd_stats(store: FeedbackStore, args: argparse.Namespace) -> None:
    s = curation.stats(store, since_days=args.since, collection=args.collection)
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
    print(
        f"Judged: {s['judged']} (faithfulness mean {score(s['faithfulness_mean'])}, "
        f"answer relevancy mean {score(s['answer_relevancy_mean'])})"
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
    detail = curation.case_detail(store, args.id) if args.case else curation.query_detail(store, args.id)
    print(json.dumps(detail, indent=2, ensure_ascii=False))


def cmd_promote(store: FeedbackStore, args: argparse.Namespace) -> None:
    case_id, label = curation.promote(
        store,
        args.query_id,
        sources=args.sources,
        passages=read_context_files(args.context_file),
        distractors=args.distractors,
        question=args.question,
        case_type=args.type,
        ground_truth=args.ground_truth,
        note=args.note,
    )
    print(f"Promoted {args.query_id} as case {case_id}: {label.type}, {len(label.contexts)} context(s)")


def cmd_reject(store: FeedbackStore, args: argparse.Namespace) -> None:
    curation.reject(store, args.query_id, args.note)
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
    if (args.accept or args.retire) and args.context_file:
        raise Refusal(ACCEPT_RETIRE_ALONE)  # before reading files that would not be used
    status = curation.review(
        store,
        args.case_id,
        accept=args.accept,
        retire=args.retire,
        sources=args.sources,
        passages=read_context_files(args.context_file),
        distractors=args.distractors,
        question=args.question,
        note=args.note,
    )
    print(f"Retired case {args.case_id}" if status == CASE_RETIRED else f"Reviewed case {args.case_id}: active")


def cmd_retire(store: FeedbackStore, args: argparse.Namespace) -> None:
    curation.retire(store, args.case_id, args.note)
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


def make_llm(settings: Any) -> Any:
    """The LLM configured under ``llm`` (imported lazily: only ``judge`` needs it)."""
    from eval.run_eval import _create_llm

    return _create_llm(settings)


def score(value: Optional[float]) -> str:
    return f"{value:.2f}" if value is not None else "n/a"


def cmd_judge(store: FeedbackStore, args: argparse.Namespace) -> None:
    """Grade captured answers with the configured LLM, on demand and capped (issue #153)."""
    settings = get_settings()
    cap = settings.judge.max_per_run
    plan = curation.judge_plan(
        store,
        since_days=args.since,
        collection=args.collection,
        rejudge=args.rejudge,
        limit=args.limit if args.limit is not None else cap,
        cap=cap,
    )
    llm_name = f"{settings.llm.backend} / {settings.llm.model or 'default model'}"
    print(f"{len(plan.candidates)} answer(s) to grade with {llm_name} (judge.max_per_run {cap})")
    if plan.without_answer:
        print(f"{plan.without_answer} answered query(ies) have no stored answer (feedback.store_answer) and are skipped")
    if not plan.candidates:
        return
    if not args.yes:
        raise Refusal("add --yes to grade them: each grade is one call to the configured LLM")
    run = curation.judge_queries(
        store, make_llm(settings), plan.candidates, backend=settings.llm.backend, model=settings.llm.model
    )
    print(
        f"Judged {run.judged}, unparsed {run.unparsed}, failed {run.failed}: faithfulness mean {score(run.faithfulness_mean)}, "
        f"answer relevancy mean {score(run.answer_relevancy_mean)}"
    )


def cmd_checkpoint(store: FeedbackStore, args: argparse.Namespace) -> None:
    """Finish what an interrupted delete could not: flush and truncate the write-ahead log."""
    if not store.checkpoint():
        raise Incomplete("another connection is still reading the store: stop the engine and run this again")
    print("Checkpoint complete: the write-ahead log is empty.")


def default_export_path(collection: str) -> Path:
    return DATASETS_DIR / curation.export_filename(collection)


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
    p.add_argument("--limit", type=int, default=get_settings().feedback.curation_list_limit)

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
    p.add_argument("--question", help="self-contained rewrite (required when chat history or document_id was used)")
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

    p = sub.add_parser("judge", help="grade captured answers with the configured LLM (capped; needs --yes)")
    p.add_argument("--limit", type=int, help="at most this many (default and maximum: judge.max_per_run)")
    p.add_argument("--collection")
    p.add_argument("--since", type=int, metavar="DAYS")
    p.add_argument("--rejudge", action="store_true", help="grade again answers that already have scores")
    p.add_argument("--yes", action="store_true", help="call the LLM (without it, only report what would be graded)")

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
    "judge": cmd_judge,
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
