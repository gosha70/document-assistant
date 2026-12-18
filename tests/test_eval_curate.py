"""eval.curate against a real feedback store (specs/rag-feedback-loop R7, AC 8)."""

import json
import sqlite3

import pytest

from eval import curate
from eval.run_eval import load_dataset
from src.utils import feedback_store as fs
from src.utils.feedback_store import (
    CASE_ACTIVE,
    CASE_NEEDS_REVIEW,
    CASE_RETIRED,
    CURATION_PROMOTED,
    CURATION_REJECTED,
    OUTCOME_ANSWERED,
    OUTCOME_NO_SOURCE,
    FeedbackStore,
)

WAIT = 5.0
OBSERVED = {
    "status": "observed",
    "value": {"model_name": "mini", "type": "huggingface", "embedding_strategy": "standard"},
    "observed_at": "2026-12-13T00:00:00+00:00",
    "cached": False,
}
UNKNOWN = {"status": "unknown", "value": None, "observed_at": "2026-12-13T00:00:00+00:00", "cached": False}


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "feedback.sqlite3"
    store = FeedbackStore(path, timeout=1.0, queue_size=10, retention_days=0)
    store.close(WAIT)
    return path


@pytest.fixture
def store(db):
    s = FeedbackStore(db, timeout=1.0, queue_size=10, retention_days=0)
    yield s
    s.close(WAIT)


def add_query(
    store,
    query_id,
    *,
    outcome=OUTCOME_ANSWERED,
    excerpts=("alpha passage", "beta passage"),
    rating=None,
    collection="docs",
    history_used=False,
    provenance=OBSERVED,
    created_at=None,
    document_id=None,
):
    store.insert_query(
        {
            "query_id": query_id,
            "created_at": created_at or fs.utc_now(),
            "finalized_at": fs.utc_now(),
            "endpoint": "chat",
            "collection_name": collection,
            "question": f"question {query_id}",
            "history_used": history_used,
            "history": [{"role": "user", "content": "earlier"}] if history_used else None,
            "outcome": outcome,
            "sources": [{"file": f"{i}.txt", "excerpt": e} for i, e in enumerate(excerpts)]
            if outcome == OUTCOME_ANSWERED
            else [],
            "pipeline": {},
            "provenance": {"collection_embedding": provenance, "document_id": document_id},
        }
    )
    if rating:
        store.set_feedback(query_id, rating, None)


def run(db, *argv):
    return curate.main(["--db", str(db), *argv])


def only_case(store):
    [case] = store.list_cases()
    return case


def refused(db, capsys, *argv) -> str:
    assert run(db, *argv) == curate.EXIT_REFUSED
    return capsys.readouterr().err


# ----------------------------------------------------------------------------- promote


def test_up_rated_answer_keeps_its_cited_passages(store, db):
    add_query(store, "q1", rating="up")
    assert run(db, "promote", "q1", "--ground-truth", "Alpha.", "--note", "good") == 0
    case = only_case(store)
    assert case["contexts"] == ["alpha passage", "beta passage"]
    assert (case["type"], case["status"], case["rating_at_review"]) == ("factual", CASE_ACTIVE, "up")
    assert (case["question"], case["original_question"], case["ground_truth"]) == ("question q1",) * 2 + ("Alpha.",)
    assert case["provenance"]["collection_embedding"] == OBSERVED
    assert store.get_query("q1")["curation_status"] == CURATION_PROMOTED


def test_sources_selects_a_subset(store, db):
    add_query(store, "q1", rating="up")
    assert run(db, "promote", "q1", "--sources", "2", "--type", "comparison") == 0
    assert (only_case(store)["contexts"], only_case(store)["type"]) == (["beta passage"], "comparison")


@pytest.mark.parametrize("spec", ["3", "0", "1,1", "x", ","])
def test_bad_source_numbers_are_refused(store, db, capsys, spec):
    add_query(store, "q1", rating="up")
    assert "--sources" in refused(db, capsys, "promote", "q1", "--sources", spec)
    assert store.list_cases() == []


def test_unrated_answer_can_be_promoted_by_the_curator(store, db):
    add_query(store, "q1")
    assert run(db, "promote", "q1") == 0
    assert only_case(store)["rating_at_review"] is None


def test_down_rated_answer_needs_a_decision(store, db, capsys):
    add_query(store, "q1", rating="down")
    assert "--context-file" in refused(db, capsys, "promote", "q1")
    assert "--context-file" in refused(db, capsys, "promote", "q1", "--sources", "1")


def test_down_rated_answer_with_the_correct_passage(store, db, tmp_path):
    add_query(store, "q1", rating="down")
    correct = tmp_path / "correct.txt"
    correct.write_text("  the right passage \n")
    assert run(db, "promote", "q1", "--context-file", str(correct)) == 0
    case = only_case(store)
    assert (case["type"], case["contexts"], case["rating_at_review"]) == ("factual", ["the right passage"], "down")


def test_down_rated_answer_as_distractors(store, db):
    add_query(store, "q1", rating="down")
    assert run(db, "promote", "q1", "--distractors", "--sources", "1") == 0
    assert (only_case(store)["type"], only_case(store)["contexts"]) == ("negative", ["alpha passage"])


@pytest.mark.parametrize("outcome", [OUTCOME_NO_SOURCE, "error", "incomplete"])
def test_queries_without_citations_need_a_context_file(store, db, capsys, tmp_path, outcome):
    add_query(store, "q1", outcome=outcome, rating="down")
    assert "has none" in refused(db, capsys, "promote", "q1", "--distractors")
    assert "--context-file" in refused(db, capsys, "promote", "q1")
    passage = tmp_path / "p.txt"
    passage.write_text("the passage")
    assert run(db, "promote", "q1", "--context-file", str(passage)) == 0


@pytest.mark.parametrize(
    "extra",
    [["--context-file", "PASSAGE", "--distractors"], ["--context-file", "PASSAGE", "--sources", "1"]],
    ids=["with-distractors", "with-sources"],
)
def test_context_file_is_not_combined(store, db, capsys, tmp_path, extra):
    add_query(store, "q1", rating="down")
    passage = tmp_path / "p.txt"
    passage.write_text("x")
    extra = [str(passage) if a == "PASSAGE" else a for a in extra]
    assert "do not combine" in refused(db, capsys, "promote", "q1", *extra)


def test_type_and_distractors_must_agree(store, db, capsys):
    add_query(store, "q1", rating="up")
    assert "--distractors" in refused(db, capsys, "promote", "q1", "--type", "negative")
    assert "conflicts" in refused(db, capsys, "promote", "q1", "--distractors", "--type", "factual")


def test_missing_or_empty_context_file_is_refused(store, db, capsys, tmp_path):
    add_query(store, "q1", rating="down")
    assert "cannot read" in refused(db, capsys, "promote", "q1", "--context-file", str(tmp_path / "nope.txt"))
    empty = tmp_path / "empty.txt"
    empty.write_text("   ")
    assert "is empty" in refused(db, capsys, "promote", "q1", "--context-file", str(empty))


def test_history_questions_need_a_standalone_rewrite(store, db, capsys):
    add_query(store, "q1", rating="up", history_used=True)
    assert "--question" in refused(db, capsys, "promote", "q1")
    assert run(db, "promote", "q1", "--question", "What is alpha in Greek?") == 0
    case = only_case(store)
    assert (case["question"], case["original_question"], case["history_used"]) == (
        "What is alpha in Greek?",
        "question q1",
        True,
    )


def test_questions_limited_to_a_document_need_a_standalone_rewrite(store, db, capsys):
    add_query(store, "q1", rating="up", document_id="notes.txt")
    assert "--question" in refused(db, capsys, "promote", "q1")
    assert run(db, "promote", "q1", "--question", "What do the course notes say about alpha?") == 0
    assert only_case(store)["question"] == "What do the course notes say about alpha?"


def test_second_promotion_points_to_review(store, db, capsys):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    assert "use review" in refused(db, capsys, "promote", "q1")


def test_unknown_query_is_refused(db, capsys):
    assert "unknown query" in refused(db, capsys, "promote", "nope")


def test_missing_store_is_refused(tmp_path, capsys):
    assert curate.main(["--db", str(tmp_path / "none.sqlite3"), "stats"]) == curate.EXIT_REFUSED
    assert "no feedback store" in capsys.readouterr().err
    assert not (tmp_path / "none.sqlite3").exists()


# ----------------------------------------------------------------------------- reject, retire


def test_reject_marks_the_query(store, db):
    add_query(store, "q1")
    assert run(db, "reject", "q1", "--note", "off topic") == 0
    q = store.get_query("q1")
    assert (q["curation_status"], q["curation_note"]) == (CURATION_REJECTED, "off topic")


def test_reject_of_a_promoted_query_points_to_retire(store, db, capsys):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    assert "use retire" in refused(db, capsys, "reject", "q1")


def test_retire_then_promote_again(store, db, capsys):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    case_id = only_case(store)["case_id"]
    assert run(db, "retire", case_id, "--note", "stale") == 0
    assert store.get_case(case_id)["status"] == CASE_RETIRED
    assert "already retired" in refused(db, capsys, "retire", case_id)
    assert "retired" in refused(db, capsys, "review", case_id, "--accept")
    assert run(db, "promote", "q1") == 0
    assert len(store.list_cases()) == 2


# ----------------------------------------------------------------------------- review


def promoted_then_rerated(store, db, first, second, *promote_args):
    add_query(store, "q1", rating=first)
    assert run(db, "promote", "q1", *promote_args) == 0
    store.set_feedback("q1", second, "changed my mind")
    return only_case(store)


def test_rating_change_puts_the_case_in_review_and_export_skips_it(store, db, capsys):
    case = promoted_then_rerated(store, db, "up", "down")
    assert (case["status"], case["pending_rating"]) == (CASE_NEEDS_REVIEW, "down")
    assert "awaiting review" in refused(db, capsys, "export", "--collection", "docs")


def test_accept_is_refused_for_a_down_vote_on_a_positive_case(store, db, capsys):
    case = promoted_then_rerated(store, db, "up", "down")
    assert "relabel" in refused(db, capsys, "review", case["case_id"], "--accept")


def test_accept_takes_the_new_rating_and_keeps_the_content(store, db, tmp_path):
    correct = tmp_path / "correct.txt"
    correct.write_text("the right passage")
    case = promoted_then_rerated(store, db, "down", "up", "--context-file", str(correct))
    assert run(db, "review", case["case_id"], "--accept") == 0
    after = store.get_case(case["case_id"])
    assert (after["status"], after["rating_at_review"], after["pending_rating"]) == (CASE_ACTIVE, "up", None)
    assert (after["type"], after["contexts"]) == ("factual", ["the right passage"])


def test_accept_is_refused_for_an_up_vote_on_a_negative_case(store, db, capsys):
    case = promoted_then_rerated(store, db, "down", "up", "--distractors")
    assert "negative case" in refused(db, capsys, "review", case["case_id"], "--accept")
    assert store.get_case(case["case_id"])["status"] == CASE_NEEDS_REVIEW


def test_accept_on_an_active_case_is_refused(store, db, capsys):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    assert "needs_review" in refused(db, capsys, "review", only_case(store)["case_id"], "--accept")


def test_review_relabels_from_the_snapshot_after_the_query_is_purged(store, db, tmp_path):
    add_query(store, "q1", rating="up", created_at="2000-01-01T00:00:00+00:00")
    run(db, "promote", "q1")
    store.set_feedback("q1", "down", "wrong")
    case_id = only_case(store)["case_id"]
    assert store.purge_older_than(30).deleted == 1
    assert store.get_query("q1") is None
    correct = tmp_path / "correct.txt"
    correct.write_text("the correct passage")
    assert run(db, "review", case_id, "--context-file", str(correct), "--note", "fixed") == 0
    after = store.get_case(case_id)
    assert (after["status"], after["contexts"], after["rating_at_review"], after["note"]) == (
        CASE_ACTIVE,
        ["the correct passage"],
        "down",
        "fixed",
    )


def test_review_with_sources_keeps_the_rule_for_down_votes(store, db, capsys):
    case = promoted_then_rerated(store, db, "up", "down")
    assert "--context-file" in refused(db, capsys, "review", case["case_id"], "--sources", "1")
    assert run(db, "review", case["case_id"], "--distractors", "--sources", "2") == 0
    after = store.get_case(case["case_id"])
    assert (after["type"], after["contexts"], after["status"]) == ("negative", ["beta passage"], CASE_ACTIVE)


def test_review_question_rewrite(store, db):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    case_id = only_case(store)["case_id"]
    assert run(db, "review", case_id, "--question", "Better question?") == 0
    assert store.get_case(case_id)["question"] == "Better question?"


def test_review_needs_an_action_and_accept_stands_alone(store, db, capsys):
    case = promoted_then_rerated(store, db, "up", "down")
    assert "nothing to do" in refused(db, capsys, "review", case["case_id"])
    assert "alone" in refused(db, capsys, "review", case["case_id"], "--accept", "--sources", "1")
    assert run(db, "review", case["case_id"], "--retire") == 0
    assert store.get_case(case["case_id"])["status"] == CASE_RETIRED


# ----------------------------------------------------------------------------- export


def test_export_writes_active_cases_in_the_baseline_schema(store, db, tmp_path, capsys):
    add_query(store, "q1", rating="up")
    add_query(store, "q2", rating="down")
    add_query(store, "q3", rating="up", collection="other")
    run(db, "promote", "q1")
    run(db, "promote", "q2", "--distractors")
    run(db, "promote", "q3")
    out = tmp_path / "out" / "feedback-docs.json"
    assert run(db, "export", "--collection", "docs", "--out", str(out)) == 0
    data = load_dataset(out)
    assert [s["query_id"] for s in data["samples"]] == ["q1", "q2"]
    assert [s["type"] for s in data["samples"]] == ["factual", "negative"]
    assert {s["origin"] for s in data["samples"]} == {"feedback"}
    meta = data["metadata"]
    assert (meta["collection"], meta["case_count"], meta["skipped_needs_review"]) == ("docs", 2, 0)
    assert meta["collection_embedding"] == [OBSERVED["value"]]
    assert (meta["unknown_provenance_count"], meta["mixed_provenance"]) == (0, False)
    assert not out.with_name(out.name + ".tmp").exists()
    assert "Exported 2 case(s)" in capsys.readouterr().out


def test_export_default_path_is_sanitised(store, db, monkeypatch, tmp_path):
    monkeypatch.setattr(curate, "DATASETS_DIR", tmp_path)
    add_query(store, "q1", rating="up", collection="team/docs v2")
    run(db, "promote", "q1")
    assert run(db, "export", "--collection", "team/docs v2") == 0
    assert (tmp_path / "feedback-team_docs_v2.json").is_file()


def test_export_with_no_active_cases_is_refused(store, db, capsys):
    add_query(store, "q1")
    assert "no active cases" in refused(db, capsys, "export", "--collection", "docs")


def test_unknown_provenance_needs_its_flag(store, db, capsys, tmp_path):
    add_query(store, "q1", rating="up", provenance=UNKNOWN)
    run(db, "promote", "q1")
    out = tmp_path / "f.json"
    assert "--allow-unknown-provenance" in refused(db, capsys, "export", "--collection", "docs", "--out", str(out))
    assert not out.exists()
    assert run(db, "export", "--collection", "docs", "--out", str(out), "--allow-unknown-provenance") == 0
    assert json.loads(out.read_text())["metadata"]["unknown_provenance_count"] == 1


def test_mixed_provenance_needs_its_flag(store, db, capsys, tmp_path):
    other = {**OBSERVED, "value": {**OBSERVED["value"], "model_name": "large"}}
    add_query(store, "q1", rating="up")
    add_query(store, "q2", rating="up", provenance=other)
    run(db, "promote", "q1")
    run(db, "promote", "q2")
    out = tmp_path / "f.json"
    assert "--allow-mixed-provenance" in refused(db, capsys, "export", "--collection", "docs", "--out", str(out))
    assert run(db, "export", "--collection", "docs", "--out", str(out), "--allow-mixed-provenance") == 0
    meta = json.loads(out.read_text())["metadata"]
    assert meta["mixed_provenance"] is True and len(meta["collection_embedding"]) == 2


# ----------------------------------------------------------------------------- stats, list, show, cases


def test_stats_reports_the_quality_signals(store, db, capsys):
    add_query(store, "q1", rating="up")
    add_query(store, "q2", rating="down")
    add_query(store, "q3", outcome=OUTCOME_NO_SOURCE)
    store._run(
        lambda conn: conn.execute(
            """UPDATE queries SET pipeline = '{"corrective_triggered": true, "verified": false}' WHERE query_id = 'q2'"""
        )
    )
    run(db, "promote", "q1")
    capsys.readouterr()
    assert run(db, "stats") == 0
    out = capsys.readouterr().out
    assert "Queries (all time): 3" in out
    assert "no_source        1  33.3%" in out
    assert "up 1  down 1  thumbs-up rate 50.0%" in out
    assert "Corrective retrieval: 1 (33.3%)" in out
    assert "Verification failed: 1 of 1 verified (100.0%)" in out
    assert "Eval cases: active 1, needs_review 0, retired 0" in out
    assert run(db, "stats", "--since", "1", "--collection", "other") == 0
    assert "Queries (last 1 days, collection other): 0" in capsys.readouterr().out


def test_list_filters_and_show(store, db, capsys):
    add_query(store, "q1", rating="up")
    add_query(store, "q2", rating="down")
    capsys.readouterr()
    assert run(db, "list", "--rating", "down") == 0
    out = capsys.readouterr().out
    assert "q2" in out and "q1" not in out
    assert run(db, "list", "--status", "rejected") == 0
    assert "No matching queries." in capsys.readouterr().out
    assert run(db, "show", "q1") == 0
    shown = json.loads(capsys.readouterr().out)
    assert [s["n"] for s in shown["sources"]] == [1, 2]
    assert shown["open_case"] is None


def test_cases_and_show_case(store, db, capsys):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    case_id = only_case(store)["case_id"]
    capsys.readouterr()
    assert run(db, "cases", "--status", "active") == 0
    assert case_id in capsys.readouterr().out
    assert run(db, "show", "--case", case_id) == 0
    assert json.loads(capsys.readouterr().out)["contexts"][0] == {"n": 1, "text": "alpha passage"}
    assert run(db, "cases", "--status", "retired") == 0
    assert "No matching cases." in capsys.readouterr().out


# ----------------------------------------------------------------------------- review fixes (PR #151 review)


def test_sources_numbers_match_show_when_a_source_has_no_excerpt(store, db, capsys):
    add_query(store, "q1", rating="up", excerpts=("alpha", "", "gamma", "delta"))
    assert run(db, "show", "q1") == 0
    assert [s["n"] for s in json.loads(capsys.readouterr().out)["sources"]] == [1, 2, 3, 4]
    assert "source 2 has no excerpt" in refused(db, capsys, "promote", "q1", "--sources", "2,3")
    assert run(db, "promote", "q1", "--sources", "3") == 0
    assert only_case(store)["contexts"] == ["gamma"]


def test_default_promotion_skips_sources_without_an_excerpt(store, db):
    add_query(store, "q1", rating="up", excerpts=("alpha", "", "gamma"))
    assert run(db, "promote", "q1") == 0
    assert only_case(store)["contexts"] == ["alpha", "gamma"]


def test_a_reviewed_down_case_can_be_reworded_and_narrowed(store, db, tmp_path):
    first, second = tmp_path / "a.txt", tmp_path / "b.txt"
    first.write_text("first right passage")
    second.write_text("second right passage")
    add_query(store, "q1", rating="down")
    assert run(db, "promote", "q1", "--context-file", str(first), "--context-file", str(second)) == 0
    case_id = only_case(store)["case_id"]
    assert run(db, "review", case_id, "--question", "Reworded?") == 0
    assert run(db, "review", case_id, "--sources", "2") == 0
    after = store.get_case(case_id)
    assert (after["question"], after["contexts"], after["rating_at_review"]) == (
        "Reworded?",
        ["second right passage"],
        "down",
    )


def test_a_new_down_vote_still_needs_a_decision_before_rewording(store, db, capsys):
    case = promoted_then_rerated(store, db, "up", "down")
    assert "--context-file" in refused(db, capsys, "review", case["case_id"], "--question", "Reworded?")


@pytest.mark.parametrize("how", ["retire", "review --retire"])
def test_retiring_without_a_note_keeps_the_existing_note(store, db, how):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1", "--note", "kept on purpose")
    case_id = only_case(store)["case_id"]
    assert run(db, *how.split(), case_id) == 0
    after = store.get_case(case_id)
    assert (after["status"], after["note"]) == (CASE_RETIRED, "kept on purpose")


def test_retiring_with_a_note_replaces_it(store, db):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1", "--note", "old")
    case_id = only_case(store)["case_id"]
    assert run(db, "retire", case_id, "--note", "new") == 0
    assert store.get_case(case_id)["note"] == "new"


def test_export_is_owner_only(store, db, tmp_path):
    import os
    import stat

    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    out = tmp_path / "f.json"
    stale_tmp = out.with_name(out.name + ".tmp")
    stale_tmp.write_text("left over")
    os.chmod(stale_tmp, 0o644)
    assert run(db, "export", "--collection", "docs", "--out", str(out)) == 0
    assert stat.S_IMODE(out.stat().st_mode) == curate.EXPORT_FILE_MODE
    assert json.loads(out.read_text())["metadata"]["case_count"] == 1


def test_db_that_is_not_a_database_is_refused_untouched(tmp_path, capsys):
    import os
    import stat

    notes = tmp_path / "notes.txt"
    notes.write_text("just text, not a database")
    os.chmod(notes, 0o644)
    assert curate.main(["--db", str(notes), "stats"]) == curate.EXIT_REFUSED
    assert "is not a SQLite database" in capsys.readouterr().err
    assert stat.S_IMODE(notes.stat().st_mode) == 0o644
    assert notes.read_text() == "just text, not a database"


@pytest.mark.parametrize("relabel", [["--question", "Reworded?"], ["--sources", "1"], ["--distractors"]])
def test_a_new_up_vote_on_a_negative_case_cannot_stay_negative(store, db, capsys, relabel):
    case = promoted_then_rerated(store, db, "down", "up", "--distractors")
    assert "negative case" in refused(db, capsys, "review", case["case_id"], *relabel)
    assert store.get_case(case["case_id"])["status"] == CASE_NEEDS_REVIEW


def test_a_new_up_vote_on_a_negative_case_relabels_with_a_context_file(store, db, tmp_path):
    case = promoted_then_rerated(store, db, "down", "up", "--distractors")
    passage = tmp_path / "answer.txt"
    passage.write_text("the passage that answers it")
    assert run(db, "review", case["case_id"], "--context-file", str(passage), "--question", "Reworded?") == 0
    after = store.get_case(case["case_id"])
    assert (after["status"], after["type"], after["rating_at_review"], after["question"]) == (
        CASE_ACTIVE,
        "factual",
        "up",
        "Reworded?",
    )


# ----------------------------------------------------------------------------- delete (issue #157)


def test_delete_removes_a_case_and_frees_its_query(store, db, capsys):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    case_id = only_case(store)["case_id"]
    capsys.readouterr()
    assert run(db, "delete", case_id) == 0
    out = capsys.readouterr().out
    assert "Deleted 1 case(s) from the store." in out and "feedback-docs.json" in out
    assert store.get_case(case_id) is None
    assert store.get_query("q1")["curation_status"] == "new"
    assert run(db, "promote", "q1") == 0


def test_deleted_content_is_gone_from_the_database_files(store, db):
    marker = "UNIQUE-MARKER-7f3c2a-passage"
    add_query(store, "q1", rating="up", excerpts=(marker,))
    run(db, "promote", "q1")
    case_id = only_case(store)["case_id"]
    store._run(lambda conn: conn.execute("DELETE FROM feedback WHERE query_id = 'q1'"))
    # Remove the source query too, so the marker's only copy is the case's frozen context.
    conn = store._connect()
    conn.execute("PRAGMA secure_delete=ON")
    with conn:
        conn.execute("DELETE FROM queries WHERE query_id = 'q1'")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    assert marker.encode() in b"".join(p.read_bytes() for p in db.parent.glob(db.name + "*"))

    assert run(db, "delete", case_id) == 0
    for path in db.parent.glob(db.name + "*"):
        assert marker.encode() not in path.read_bytes(), path.name


def test_delete_all_retired_needs_confirmation(store, db, capsys):
    for qid in ("q1", "q2", "q3"):
        add_query(store, qid, rating="up")
        run(db, "promote", qid)
    cases = {c["query_id"]: c["case_id"] for c in store.list_cases()}
    run(db, "retire", cases["q1"])
    run(db, "retire", cases["q2"])
    assert "would permanently delete 2 retired case(s)" in refused(db, capsys, "delete", "--all-retired")
    assert len(store.list_cases()) == 3
    assert run(db, "delete", "--all-retired", "--yes") == 0
    assert [c["query_id"] for c in store.list_cases()] == ["q3"]


def test_delete_all_retired_with_none_reports_it(store, db, capsys):
    assert run(db, "delete", "--all-retired", "--yes") == 0
    assert "No retired cases to delete." in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["delete"], ["delete", "CASE", "--all-retired"]])
def test_delete_takes_a_case_id_or_all_retired(store, db, capsys, argv):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    argv = [only_case(store)["case_id"] if a == "CASE" else a for a in argv]
    assert "either a case id or --all-retired" in refused(db, capsys, *argv)
    assert len(store.list_cases()) == 1


def test_delete_unknown_case_is_refused(db, capsys):
    assert "unknown case" in refused(db, capsys, "delete", "nope")


def test_deleting_a_retired_case_keeps_a_query_with_another_open_case_promoted(store, db):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    old_case = only_case(store)["case_id"]
    run(db, "retire", old_case)
    run(db, "promote", "q1")
    assert run(db, "delete", old_case) == 0
    assert store.get_query("q1")["curation_status"] == "promoted"
    assert [c["status"] for c in store.list_cases()] == ["active"]



def marker_on_disk(db, marker) -> bool:
    return any(marker.encode() in path.read_bytes() for path in db.parent.glob(db.name + "*"))


@pytest.fixture
def short_db_timeout(tmp_path, monkeypatch):
    """curate opens the store with feedback.db_timeout_seconds: keep the busy wait short."""
    import yaml

    override = tmp_path / "short-timeout.yaml"
    override.write_text(yaml.safe_dump({"feedback": {"db_timeout_seconds": 0.2}}))
    monkeypatch.setenv("DOT_CONFIG_PATH", str(override))


def test_delete_with_a_reader_open_warns_and_checkpoint_finishes_it(store, db, capsys, short_db_timeout):
    marker = "UNIQUE-MARKER-reader-4b1e"
    add_query(store, "q1", rating="up", excerpts=(marker,))
    run(db, "promote", "q1")
    case_id = only_case(store)["case_id"]
    store._run(lambda conn: conn.execute("DELETE FROM feedback WHERE query_id = 'q1'"))
    conn = store._connect()
    conn.execute("PRAGMA secure_delete=ON")
    with conn:
        conn.execute("DELETE FROM queries WHERE query_id = 'q1'")
    conn.close()
    capsys.readouterr()

    reader = sqlite3.connect(db)  # e.g. the engine with capture on
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM eval_cases").fetchone()
    try:
        assert run(db, "delete", case_id) == curate.EXIT_CONTENT_MAY_REMAIN
        captured = capsys.readouterr()
        assert "Deleted 1 case(s) from the store." in captured.out
        assert "may remain in the database files" in captured.err and "eval.curate checkpoint" in captured.err
        assert store.get_case(case_id) is None
        assert marker_on_disk(db, marker)  # the reviewer's finding: still in the files
        assert run(db, "checkpoint") == curate.EXIT_CONTENT_MAY_REMAIN  # reader still open
    finally:
        reader.rollback()
        reader.close()

    assert run(db, "checkpoint") == 0
    assert "Checkpoint complete" in capsys.readouterr().out
    assert not marker_on_disk(db, marker)


# ----------------------------------------------------------------------------- purge (issue #159)


def test_purge_removes_a_query_and_its_text_from_the_files(store, db, capsys):
    marker = "UNIQUE-MARKER-purge-cli-8c41"
    add_query(store, "q1", rating="down", excerpts=(marker,))
    capsys.readouterr()
    assert run(db, "purge", "q1") == 0
    out = capsys.readouterr().out
    assert "Purged query q1 and its feedback from the store." in out
    assert "Eval cases promoted from it are kept" not in out
    assert store.get_query("q1") is None
    assert not marker_on_disk(db, marker)


def test_purge_keeps_cases_promoted_from_the_query(store, db, capsys):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    case_id = only_case(store)["case_id"]
    capsys.readouterr()
    assert run(db, "purge", "q1") == 0
    assert f"Eval cases promoted from it are kept ({case_id})" in capsys.readouterr().out
    assert store.get_case(case_id)["status"] == "active"


def test_purge_unknown_query_is_refused(db, capsys):
    assert "unknown query" in refused(db, capsys, "purge", "nope")


def test_delete_points_to_purge_only_while_the_source_query_exists(store, db, capsys):
    add_query(store, "q1", rating="up")
    add_query(store, "q2", rating="up")
    run(db, "promote", "q1")
    run(db, "promote", "q2")
    cases = {c["query_id"]: c["case_id"] for c in store.list_cases()}
    run(db, "purge", "q2")
    capsys.readouterr()
    assert run(db, "delete", cases["q1"]) == 0
    assert "python -m eval.curate purge q1" in capsys.readouterr().out
    assert run(db, "delete", cases["q2"]) == 0
    assert "eval.curate purge" not in capsys.readouterr().out


def test_purge_with_a_reader_open_warns_and_checkpoint_finishes_it(store, db, capsys, short_db_timeout):
    marker = "UNIQUE-MARKER-purge-reader-2f90"
    add_query(store, "q1", rating="up", excerpts=(marker,))
    capsys.readouterr()
    reader = sqlite3.connect(db)  # e.g. the engine with capture on
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM queries").fetchone()
    try:
        assert run(db, "purge", "q1") == curate.EXIT_CONTENT_MAY_REMAIN
        captured = capsys.readouterr()
        assert "Purged query q1" in captured.out
        assert "may remain in the database files" in captured.err and "eval.curate checkpoint" in captured.err
        assert marker_on_disk(db, marker)
    finally:
        reader.rollback()
        reader.close()
    assert run(db, "checkpoint") == 0
    assert not marker_on_disk(db, marker)



def test_review_accept_or_retire_with_a_context_file_is_refused_before_reading_it(store, db, capsys, tmp_path):
    add_query(store, "q1", rating="up")
    run(db, "promote", "q1")
    case_id = only_case(store)["case_id"]
    missing = str(tmp_path / "missing.txt")
    assert "--accept and --retire are used alone" in refused(db, capsys, "review", case_id, "--retire", "--context-file", missing)
