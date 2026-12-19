"""Curation rules and operations shared by ``eval.curate`` and the admin console (specs/rag-feedback-loop R7).

Turns captured queries into eval cases: the labelling rules decide what a query or case may
become, and the operations apply them to the feedback store. Callers pass plain values (the
text of a correct passage, not a file path) and get data back; a rule that does not allow a
step raises ``Refusal`` with the reason. Refusal messages name the CLI options (the admin view
labels its controls with the same names).
"""

from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

from src.utils.feedback_store import (
    CASE_ACTIVE,
    CASE_NEEDS_REVIEW,
    CASE_RETIRED,
    CURATION_REJECTED,
    OUTCOME_ANSWERED,
    OUTCOME_ERROR,
    OUTCOME_INCOMPLETE,
    OUTCOME_NO_SOURCE,
    PROVENANCE_DOCUMENT_ID,
    FeedbackStore,
    utc_now,
)

logger = logging.getLogger(__name__)

RATING_UP = "up"
RATING_DOWN = "down"
RATINGS = (RATING_UP, RATING_DOWN)
OUTCOMES = (OUTCOME_ANSWERED, OUTCOME_NO_SOURCE, OUTCOME_ERROR, OUTCOME_INCOMPLETE)

DEFAULT_CASE_TYPE = "factual"
NEGATIVE_CASE_TYPE = "negative"
SAMPLE_ORIGIN = "feedback"
DATASET_VERSION = "1.0.0"
PROVENANCE_OBSERVED = "observed"

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")

DOWN_NEEDS_DECISION = (
    "this query was rated down: pass --context-file (the correct passage) or --distractors "
    "(the cited passages do not answer it)"
)

UP_ON_NEGATIVE = (
    "the new rating is up on a negative case: relabel it (--context-file with the passages that answer it) or --retire"
)


class Refusal(Exception):
    """A curation step that the rules do not allow; the message says why."""


class NotFound(Refusal):
    """The query or case does not exist (never captured, purged, or deleted)."""


class InvalidRequest(Refusal):
    """The options themselves are wrong (malformed, empty, or a combination that is never allowed)."""


ACCEPT_RETIRE_ALONE = "--accept and --retire are used alone"
CASE_CHANGED = "the case changed while it was being reviewed (a new rating arrived): reload it and review again"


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
        raise InvalidRequest(f"--sources takes numbers like 1,3 (got {spec!r})") from e
    if not indices:
        raise InvalidRequest("--sources selects nothing")
    if len(set(indices)) != len(indices):
        raise InvalidRequest(f"--sources repeats a number ({spec})")
    out_of_range = [i for i in indices if not 1 <= i <= len(items)]
    if out_of_range:
        raise InvalidRequest(f"--sources {out_of_range} out of range: there are {len(items)} to choose from")
    return [items[i - 1] for i in indices]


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
    ``context_files`` holds the text of each correct passage.
    """
    has_cited = any(cited)
    if context_files and (distractors or sources is not None):
        raise InvalidRequest("--context-file replaces the cited passages: do not combine it with --sources or --distractors")
    if distractors:
        if case_type not in (None, NEGATIVE_CASE_TYPE):
            raise InvalidRequest(f"--distractors makes a {NEGATIVE_CASE_TYPE} case; --type {case_type} conflicts")
        if outcome != OUTCOME_ANSWERED or not has_cited:
            raise Refusal(f"--distractors needs cited passages to avoid; this {outcome} query has none")
        return Label(NEGATIVE_CASE_TYPE, select_cited(cited, sources))
    if case_type == NEGATIVE_CASE_TYPE:
        raise InvalidRequest(f"a {NEGATIVE_CASE_TYPE} case is made with --distractors")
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
        raise InvalidRequest("--context-file replaces the frozen contexts: do not combine it with --sources or --distractors")
    frozen = case["contexts"]
    if context_files:
        case_type = case["type"] if case["type"] != NEGATIVE_CASE_TYPE else DEFAULT_CASE_TYPE
        return Label(case_type, list(context_files))
    if distractors:
        if not frozen:
            raise Refusal("--distractors needs at least one frozen context")
        return Label(NEGATIVE_CASE_TYPE, select(frozen, sources))
    return Label(case["type"], select(frozen, sources))


def require_passages(texts: Sequence[str]) -> list[str]:
    """Correct passages given as text: stripped, and none may be empty."""
    passages = [text.strip() for text in texts]
    if any(not text for text in passages):
        raise InvalidRequest("a --context-file passage is empty")
    return passages


def clean_question(question: Optional[str]) -> Optional[str]:
    """A rewritten question, stripped; ``None`` when not given, refused when blank."""
    if question is None:
        return None
    question = question.strip()
    if not question:
        raise InvalidRequest("--question is empty")
    return question


def keep_note(case: dict[str, Any], note: Optional[str]) -> Optional[str]:
    """A new note replaces the old one; no ``--note`` keeps it."""
    return note if note is not None else case["note"]


# ----------------------------------------------------------------------------- reads


def require_query(store: FeedbackStore, query_id: str) -> dict[str, Any]:
    query = store.get_query(query_id)
    if query is None:
        raise NotFound(f"unknown query {query_id} (never captured, or purged by retention)")
    return query


def require_case(store: FeedbackStore, case_id: str) -> dict[str, Any]:
    case = store.get_case(case_id)
    if case is None:
        raise NotFound(f"unknown case {case_id}")
    return case


def query_detail(store: FeedbackStore, query_id: str) -> dict[str, Any]:
    """A query with numbered sources (the numbers ``--sources`` uses) and its open case, if any."""
    query = require_query(store, query_id)
    query["sources"] = [{"n": i, **source} for i, source in enumerate(query["sources"], 1)]
    open_case = store.open_case_for(query_id)
    query["open_case"] = {"case_id": open_case["case_id"], "status": open_case["status"]} if open_case else None
    return query


def case_detail(store: FeedbackStore, case_id: str) -> dict[str, Any]:
    """A case with numbered frozen contexts (the numbers ``review --sources`` uses)."""
    case = require_case(store, case_id)
    case["contexts"] = [{"n": i, "text": text} for i, text in enumerate(case["contexts"], 1)]
    return case


def stats(store: FeedbackStore, *, since_days: Optional[int], collection: Optional[str]) -> dict[str, Any]:
    since = (datetime.now(timezone.utc) - timedelta(days=since_days)).isoformat() if since_days else None
    return store.stats(since=since, collection=collection)


# ----------------------------------------------------------------------------- operations


def promote(
    store: FeedbackStore,
    query_id: str,
    *,
    sources: Optional[str] = None,
    passages: Sequence[str] = (),
    distractors: bool = False,
    question: Optional[str] = None,
    case_type: Optional[str] = None,
    ground_truth: Optional[str] = None,
    note: Optional[str] = None,
) -> tuple[str, Label]:
    """Freeze a query into a new active eval case; returns its id and label."""
    question = clean_question(question)
    query = require_query(store, query_id)
    existing = store.open_case_for(query_id)
    if existing is not None:
        raise Refusal(
            f"query already has case {existing['case_id']} ({existing['status']}): use review {existing['case_id']}"
        )
    if query["history_used"] and not question:
        raise Refusal("this query was asked with chat history: pass --question with a self-contained rewrite")
    if query["provenance"].get(PROVENANCE_DOCUMENT_ID) and not question:
        raise Refusal("this query was limited to one document: pass --question with a question that stands alone")
    rating = (query["feedback"] or {}).get("rating")
    cited = [source.get("excerpt") or "" for source in query["sources"]]
    label = label_promotion(
        rating=rating,
        outcome=query["outcome"],
        cited=cited,
        sources=sources,
        context_files=require_passages(passages),
        distractors=distractors,
        case_type=case_type,
    )
    case_id = uuid.uuid4().hex
    try:
        store.promote(
            {
                "case_id": case_id,
                "query_id": query_id,
                "collection_name": query["collection_name"],
                "question": question or query["question"],
                "original_question": query["question"],
                "history_used": query["history_used"],
                "type": label.type,
                "contexts": label.contexts,
                "ground_truth": ground_truth,
                "rating_at_review": rating,
                "provenance": query["provenance"],
                "status": CASE_ACTIVE,
                "reviewed_at": utc_now(),
                "note": note,
            }
        )
    except sqlite3.IntegrityError as e:
        # Another promotion of the same query won the race (one open case per query).
        raise Refusal(f"query {query_id} already has an open case: reload it") from e
    return case_id, label


def reject(store: FeedbackStore, query_id: str, note: Optional[str] = None) -> None:
    """Mark a query as not useful for evaluation."""
    require_query(store, query_id)
    existing = store.open_case_for(query_id)
    if existing is not None:
        raise Refusal(f"query has case {existing['case_id']}: use retire {existing['case_id']}")
    store.set_curation_status(query_id, CURATION_REJECTED, note)


def retire(store: FeedbackStore, case_id: str, note: Optional[str] = None) -> None:
    """Drop a case from future exports (it stays in the store)."""
    case = require_case(store, case_id)
    if case["status"] == CASE_RETIRED:
        raise Refusal("this case is already retired")
    store.update_case(case_id, {"status": CASE_RETIRED, "note": keep_note(case, note)})


def review(
    store: FeedbackStore,
    case_id: str,
    *,
    accept: bool = False,
    retire: bool = False,
    sources: Optional[str] = None,
    passages: Sequence[str] = (),
    distractors: bool = False,
    question: Optional[str] = None,
    note: Optional[str] = None,
) -> str:
    """Re-review a case from its frozen snapshot; returns its new status.

    Writes only while the case still has the status and pending rating that were read, so a
    rating that arrives meanwhile is not overwritten (the curator is asked to reload).
    """
    question = clean_question(question)
    case = require_case(store, case_id)
    seen = {"status": case["status"], "pending_rating": case["pending_rating"]}
    if case["status"] == CASE_RETIRED:
        raise Refusal("this case is retired: promote its query again to make a new case")
    relabel = sources is not None or bool(passages) or distractors or question is not None
    if accept or retire:
        if relabel or (accept and retire):
            raise InvalidRequest(ACCEPT_RETIRE_ALONE)
        if retire:
            if not store.update_case(case_id, {"status": CASE_RETIRED, "note": keep_note(case, note)}, expect=seen):
                raise Refusal(CASE_CHANGED)
            return CASE_RETIRED
        if case["status"] != CASE_NEEDS_REVIEW:
            raise Refusal("--accept applies to a case in needs_review; this one is active")
        if case["pending_rating"] == RATING_DOWN and case["type"] != NEGATIVE_CASE_TYPE:
            raise Refusal(
                "the new rating is down on a positive case: relabel it (--context-file or --distractors) or --retire"
            )
        if case["pending_rating"] == RATING_UP and case["type"] == NEGATIVE_CASE_TYPE:
            raise Refusal(UP_ON_NEGATIVE)
        fields: dict[str, Any] = {"rating_at_review": case["pending_rating"]}
    else:
        if not relabel:
            raise InvalidRequest("nothing to do: pass --accept, --retire, --question or a relabel option")
        effective_rating = case["pending_rating"] if case["status"] == CASE_NEEDS_REVIEW else case["rating_at_review"]
        context_files = require_passages(passages)
        label = label_review(case, sources=sources, context_files=context_files, distractors=distractors)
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
        if question is not None:
            fields["question"] = question
    updated = store.update_case(
        case_id,
        {
            **fields,
            "status": CASE_ACTIVE,
            "pending_rating": None,
            "pending_comment": None,
            "reviewed_at": utc_now(),
            "note": keep_note(case, note),
        },
        expect=seen,
    )
    if not updated:
        raise Refusal(CASE_CHANGED)
    return CASE_ACTIVE


# ----------------------------------------------------------------------------- export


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


def export_filename(collection: str) -> str:
    """``feedback-<collection>.json``, with characters unsafe in a file name replaced."""
    return f"feedback-{_UNSAFE_FILENAME_CHARS.sub('_', collection)}.json"


# ----------------------------------------------------------------------------- judge (issue #153)


@dataclass(frozen=True)
class JudgePlan:
    candidates: list[dict[str, Any]]
    # Answered queries whose answer was not stored (feedback.store_answer: false).
    without_answer: int


@dataclass(frozen=True)
class JudgeRun:
    judged: int
    unparsed: int
    # The LLM call itself failed (timeout, rate limit, backend down); the run carries on.
    failed: int
    faithfulness_mean: Optional[float]
    answer_relevancy_mean: Optional[float]


def judge_plan(
    store: FeedbackStore,
    *,
    since_days: Optional[int],
    collection: Optional[str],
    rejudge: bool,
    limit: int,
    cap: int,
) -> JudgePlan:
    """What a judge run would grade: newest answered queries first, at most ``limit`` (≤ ``cap``)."""
    if limit < 1:
        raise InvalidRequest("--limit must be at least 1")
    if limit > cap:
        raise InvalidRequest(f"--limit {limit} is over judge.max_per_run ({cap})")
    since = (datetime.now(timezone.utc) - timedelta(days=since_days)).isoformat() if since_days else None
    return JudgePlan(
        candidates=store.queries_to_judge(since=since, collection=collection, rejudge=rejudge, limit=limit),
        without_answer=store.count_answered_without_answer(since=since, collection=collection),
    )


def judge_queries(
    store: FeedbackStore,
    llm: Any,
    candidates: Sequence[dict[str, Any]],
    *,
    backend: Optional[str],
    model: Optional[str],
) -> JudgeRun:
    """Grade each candidate with the judge rubric and store the scores; unparseable replies are counted."""
    from src.rag.judge import judge_answer, judge_prompt_version

    version = judge_prompt_version()
    judged: list[Any] = []
    unparsed = failed = 0
    for query in candidates:
        excerpts = [source.get("excerpt") or "" for source in query["sources"]]
        try:
            judgment = judge_answer(query["question"], query["answer"], [e for e in excerpts if e], llm)
        except Exception as e:  # any backend error on one answer: count it and grade the rest
            logger.warning("Judge call failed for query %s (%s: %s)", query["query_id"], type(e).__name__, e)
            failed += 1
            continue
        if judgment is None:
            unparsed += 1
            continue
        store.save_judgment(
            query["query_id"],
            {
                "faithfulness": judgment.faithfulness,
                "answer_relevancy": judgment.answer_relevancy,
                "judge_backend": backend,
                "judge_model": model,
                "prompt_version": version,
            },
        )
        judged.append(judgment)
    return JudgeRun(
        judged=len(judged),
        unparsed=unparsed,
        failed=failed,
        faithfulness_mean=sum(j.faithfulness for j in judged) / len(judged) if judged else None,
        answer_relevancy_mean=sum(j.answer_relevancy for j in judged) / len(judged) if judged else None,
    )
