"""Curation in the admin console: /admin/curation/* through the real app (issue #154)."""

import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.routes import curation as routes
from src.utils import curation
from src.config.settings import get_settings
from src.utils.feedback_store import CASE_ACTIVE, CASE_NEEDS_REVIEW, CASE_RETIRED, get_feedback_store
from tests.test_eval_curate import UNKNOWN, add_query

ADMIN = {"Authorization": "Bearer admin-secret"}
USER = {"Authorization": "Bearer user-secret"}
BASE = "/admin/curation"


def make_app():
    app = create_app()

    @asynccontextmanager
    async def noop_lifespan(app):
        yield

    app.router.lifespan_context = noop_lifespan
    return app


def set_override(**sections):
    import os

    path = Path(os.environ["DOT_CONFIG_PATH"])
    data = yaml.safe_load(path.read_text())
    for name, values in sections.items():
        data.setdefault(name, {}).update(values)
    path.write_text(yaml.safe_dump(data))


@pytest.fixture
def auth_on(feedback_enabled):
    set_override(auth={"enabled": True, "admin_token": "admin-secret", "user_token": "user-secret"})


@pytest.fixture
def client():
    with TestClient(make_app(), raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def store(auth_on):
    return get_feedback_store()


def only_case(store):
    (case,) = store.list_cases()
    return case


# ----------------------------------------------------------------------------- access


def test_refused_when_auth_is_off_even_with_capture_on(feedback_enabled, client):
    response = client.get(f"{BASE}/stats")
    assert response.status_code == 403
    assert response.json()["detail"] == routes.AUTH_REQUIRED_DETAIL


def test_needs_the_admin_token(auth_on, client):
    assert client.get(f"{BASE}/stats").status_code == 403
    assert client.get(f"{BASE}/stats", headers=USER).status_code == 403
    assert client.get(f"{BASE}/stats", headers=ADMIN).status_code == 200


def test_unavailable_when_capture_is_off(auth_on, client):
    set_override(feedback={"enabled": False})
    response = client.get(f"{BASE}/queries", headers=ADMIN)
    assert response.status_code == 503
    assert response.json()["detail"] == routes.CAPTURE_DISABLED_DETAIL


# ----------------------------------------------------------------------------- reads


def test_stats_counts_outcomes_ratings_and_cases(store, client):
    add_query(store, "q1", rating="up")
    add_query(store, "q2", rating="down")
    add_query(store, "q3", outcome="no_source")
    data = client.get(f"{BASE}/stats", headers=ADMIN).json()
    assert data["outcomes"] == {"answered": 2, "no_source": 1}
    assert data["ratings"] == {"up": 1, "down": 1}
    assert client.get(f"{BASE}/stats", params={"collection": "other"}, headers=ADMIN).json()["outcomes"] == {}


def test_queries_filter_and_validate(store, client):
    add_query(store, "q1", rating="up")
    add_query(store, "q2", rating="down")
    rows = client.get(f"{BASE}/queries", params={"rating": "down"}, headers=ADMIN).json()
    assert [r["query_id"] for r in rows] == ["q2"]
    assert client.get(f"{BASE}/queries", params={"rating": "meh"}, headers=ADMIN).status_code == 422
    assert client.get(f"{BASE}/queries", params={"limit": 0}, headers=ADMIN).status_code == 422
    too_many = get_settings().feedback.curation_list_max + 1
    assert client.get(f"{BASE}/queries", params={"limit": too_many}, headers=ADMIN).status_code == 422


def test_query_detail_numbers_sources_and_404s(store, client):
    add_query(store, "q1", rating="up")
    detail = client.get(f"{BASE}/queries/q1", headers=ADMIN).json()
    assert [(s["n"], s["excerpt"]) for s in detail["sources"]] == [(1, "alpha passage"), (2, "beta passage")]
    assert detail["open_case"] is None
    response = client.get(f"{BASE}/queries/nope", headers=ADMIN)
    assert response.status_code == 404 and "unknown query nope" in response.json()["detail"]


# ----------------------------------------------------------------------------- promote / reject


def test_promote_uses_the_cli_rules(store, client):
    add_query(store, "q1", rating="up")
    response = client.post(f"{BASE}/queries/q1/promote", json={"sources": "2", "note": "from the UI"}, headers=ADMIN)
    assert response.status_code == 200
    body = response.json()
    assert (body["type"], body["context_count"]) == ("factual", 1)
    case = store.get_case(body["case_id"])
    assert case["contexts"] == ["beta passage"] and case["note"] == "from the UI"
    again = client.post(f"{BASE}/queries/q1/promote", json={}, headers=ADMIN)
    assert again.status_code == 409 and "already has case" in again.json()["detail"]


def test_a_down_rated_query_needs_a_decision(store, client):
    add_query(store, "q1", rating="down")
    response = client.post(f"{BASE}/queries/q1/promote", json={}, headers=ADMIN)
    assert response.status_code == 409
    assert response.json()["detail"] == curation.DOWN_NEEDS_DECISION
    ok = client.post(f"{BASE}/queries/q1/promote", json={"passages": ["  the correct passage "]}, headers=ADMIN)
    assert ok.status_code == 200
    assert only_case(store)["contexts"] == ["the correct passage"]


def test_promote_refuses_an_empty_passage_and_unknown_fields(store, client):
    add_query(store, "q1", rating="down")
    empty = client.post(f"{BASE}/queries/q1/promote", json={"passages": ["  "]}, headers=ADMIN)
    assert empty.status_code == 422 and "empty" in empty.json()["detail"]
    assert client.post(f"{BASE}/queries/q1/promote", json={"context_file": ["x"]}, headers=ADMIN).status_code == 422
    assert store.list_cases() == []


def test_reject_and_its_refusal_once_promoted(store, client):
    add_query(store, "q1", rating="up")
    add_query(store, "q2", rating="up")
    response = client.post(f"{BASE}/queries/q1/reject", json={"note": "off topic"}, headers=ADMIN)
    assert response.json() == {"query_id": "q1", "curation_status": "rejected"}
    assert store.get_query("q1")["curation_status"] == "rejected"
    client.post(f"{BASE}/queries/q2/promote", json={}, headers=ADMIN)
    refused = client.post(f"{BASE}/queries/q2/reject", json={}, headers=ADMIN)
    assert refused.status_code == 409 and "use retire" in refused.json()["detail"]


# ----------------------------------------------------------------------------- cases / review


def promoted_then_rerated(store, client, new_rating):
    add_query(store, "q1", rating="up")
    client.post(f"{BASE}/queries/q1/promote", json={}, headers=ADMIN)
    store.set_feedback("q1", new_rating, "changed my mind")
    case = only_case(store)
    assert case["status"] == CASE_NEEDS_REVIEW
    return case["case_id"]


def test_cases_queue_and_detail(store, client):
    case_id = promoted_then_rerated(store, client, "down")
    queue = client.get(f"{BASE}/cases", params={"status": CASE_NEEDS_REVIEW}, headers=ADMIN).json()
    assert [c["case_id"] for c in queue] == [case_id]
    assert client.get(f"{BASE}/cases", params={"status": "bogus"}, headers=ADMIN).status_code == 422
    detail = client.get(f"{BASE}/cases/{case_id}", headers=ADMIN).json()
    assert [c["n"] for c in detail["contexts"]] == [1, 2]
    assert client.get(f"{BASE}/cases/nope", headers=ADMIN).status_code == 404


def test_review_accept_is_refused_on_a_contradicting_rating(store, client):
    case_id = promoted_then_rerated(store, client, "down")
    response = client.post(f"{BASE}/cases/{case_id}/review", json={"accept": True}, headers=ADMIN)
    assert response.status_code == 409 and "relabel it" in response.json()["detail"]
    relabel = client.post(f"{BASE}/cases/{case_id}/review", json={"distractors": True}, headers=ADMIN)
    assert relabel.json() == {"case_id": case_id, "status": CASE_ACTIVE}
    assert store.get_case(case_id)["type"] == "negative"


def test_review_retire(store, client):
    case_id = promoted_then_rerated(store, client, "down")
    response = client.post(f"{BASE}/cases/{case_id}/review", json={"retire": True, "note": "stale"}, headers=ADMIN)
    assert response.json() == {"case_id": case_id, "status": CASE_RETIRED}
    again = client.post(f"{BASE}/cases/{case_id}/review", json={"accept": True}, headers=ADMIN)
    assert again.status_code == 409 and "retired" in again.json()["detail"]


# ----------------------------------------------------------------------------- export


def test_export_downloads_the_dataset(store, client):
    add_query(store, "q1", rating="up", collection="my docs")
    client.post(f"{BASE}/queries/q1/promote", json={}, headers=ADMIN)
    response = client.get(f"{BASE}/export", params={"collection": "my docs"}, headers=ADMIN)
    assert response.status_code == 200
    assert response.headers["content-disposition"] == 'attachment; filename="feedback-my_docs.json"'
    assert response.headers["cache-control"] == "no-store"
    dataset = json.loads(response.text)
    assert dataset["metadata"]["collection"] == "my docs"
    assert [s["query_id"] for s in dataset["samples"]] == ["q1"]


def test_export_refusals_match_the_cli(store, client):
    none = client.get(f"{BASE}/export", params={"collection": "docs"}, headers=ADMIN)
    assert none.status_code == 409 and "no active cases" in none.json()["detail"]
    add_query(store, "q1", rating="up", provenance=UNKNOWN)
    client.post(f"{BASE}/queries/q1/promote", json={}, headers=ADMIN)
    unknown = client.get(f"{BASE}/export", params={"collection": "docs"}, headers=ADMIN)
    assert unknown.status_code == 409 and "--allow-unknown-provenance" in unknown.json()["detail"]
    allowed = client.get(
        f"{BASE}/export", params={"collection": "docs", "allow_unknown_provenance": True}, headers=ADMIN
    )
    assert allowed.status_code == 200
    assert client.get(f"{BASE}/export", headers=ADMIN).status_code == 422


# ----------------------------------------------------------------------------- the page itself


def test_the_admin_page_loads_with_auth_on_and_the_data_still_needs_the_token(auth_on, client):
    page = client.get("/static/admin.html")
    assert page.status_code == 200 and 'data-tab="curation"' in page.text
    assert client.get("/static/index.html").status_code == 200
    assert client.get(f"{BASE}/stats").status_code == 403


@pytest.mark.parametrize("path", ["/static/../admin/curation/stats", "/static/%2e%2e/admin/curation/stats"])
def test_a_static_prefix_does_not_open_other_routes(auth_on, client, path):
    response = client.get(path)
    assert response.status_code in (403, 404)
    assert "outcomes" not in response.text



# ----------------------------------------------------------------------------- review of PR #167


def test_a_second_promotion_that_loses_the_race_is_a_refusal_not_a_500(store, client, monkeypatch):
    """Two clicks (or two admins) both pass the open-case check; the unique index stops the second."""
    add_query(store, "q1", rating="up")
    assert client.post(f"{BASE}/queries/q1/promote", json={}, headers=ADMIN).status_code == 200
    monkeypatch.setattr(store, "open_case_for", lambda query_id: None)  # as if read before the first insert
    response = client.post(f"{BASE}/queries/q1/promote", json={}, headers=ADMIN)
    assert response.status_code == 409 and "already has an open case" in response.json()["detail"]
    assert len(store.list_cases()) == 1


def test_a_rating_that_arrives_during_a_review_is_not_overwritten(store, client, monkeypatch):
    add_query(store, "q1", rating="up")
    client.post(f"{BASE}/queries/q1/promote", json={}, headers=ADMIN)
    case_id = only_case(store)["case_id"]
    real_get_case = store.get_case

    def read_then_user_rates(cid):
        case = real_get_case(cid)
        store.set_feedback("q1", "down", "wrong after all")  # lands between the read and the write
        return case

    monkeypatch.setattr(store, "get_case", read_then_user_rates)
    response = client.post(f"{BASE}/cases/{case_id}/review", json={"sources": "1"}, headers=ADMIN)
    assert response.status_code == 409 and response.json()["detail"] == curation.CASE_CHANGED
    monkeypatch.setattr(store, "get_case", real_get_case)
    case = store.get_case(case_id)
    assert (case["status"], case["pending_rating"]) == (CASE_NEEDS_REVIEW, "down")
    assert len(case["contexts"]) == 2


def test_a_store_error_is_503_not_500(store, client, monkeypatch):
    def locked(**kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "list_queries", locked)
    response = client.get(f"{BASE}/queries", headers=ADMIN)
    assert response.status_code == 503 and response.json()["detail"] == routes.STORE_BUSY_DETAIL


def test_since_days_is_bounded(store, client):
    response = client.get(f"{BASE}/stats", params={"since_days": 1_000_000_000}, headers=ADMIN)
    assert response.status_code == 422
    assert client.get(f"{BASE}/stats", params={"since_days": routes.MAX_SINCE_DAYS}, headers=ADMIN).status_code == 200


def test_a_blank_question_is_refused(store, client):
    add_query(store, "q1", rating="up", history_used=True)
    blank = client.post(f"{BASE}/queries/q1/promote", json={"question": "   "}, headers=ADMIN)
    assert blank.status_code == 422 and "--question is empty" in blank.json()["detail"]
    ok = client.post(f"{BASE}/queries/q1/promote", json={"question": " What is alpha? "}, headers=ADMIN)
    case_id = ok.json()["case_id"]
    assert store.get_case(case_id)["question"] == "What is alpha?"
    review = client.post(f"{BASE}/cases/{case_id}/review", json={"question": ""}, headers=ADMIN)
    assert review.status_code == 422
    assert store.get_case(case_id)["question"] == "What is alpha?"


@pytest.mark.parametrize(
    "payload, detail",
    [
        ({"sources": "x"}, "--sources takes numbers"),
        ({"sources": "9"}, "out of range"),
        ({"sources": "1", "passages": ["p"]}, "do not combine"),
    ],
)
def test_malformed_options_are_422_and_state_conflicts_409(store, client, payload, detail):
    add_query(store, "q1", rating="up")
    response = client.post(f"{BASE}/queries/q1/promote", json=payload, headers=ADMIN)
    assert response.status_code == 422 and detail in response.json()["detail"]


def test_review_with_nothing_to_do_or_accept_and_retire_is_422(store, client):
    case_id = promoted_then_rerated(store, client, "down")
    assert client.post(f"{BASE}/cases/{case_id}/review", json={}, headers=ADMIN).status_code == 422
    both = client.post(f"{BASE}/cases/{case_id}/review", json={"accept": True, "retire": True}, headers=ADMIN)
    assert both.status_code == 422 and both.json()["detail"] == curation.ACCEPT_RETIRE_ALONE


def test_cases_are_limited(store, client):
    for qid in ("q1", "q2", "q3"):
        add_query(store, qid, rating="up")
        client.post(f"{BASE}/queries/{qid}/promote", json={}, headers=ADMIN)
    assert len(client.get(f"{BASE}/cases", params={"limit": 2}, headers=ADMIN).json()) == 2
    too_many = get_settings().feedback.curation_list_max + 1
    assert client.get(f"{BASE}/cases", params={"limit": too_many}, headers=ADMIN).status_code == 422


def test_a_token_that_only_shares_a_prefix_is_refused(auth_on, client):
    assert client.get(f"{BASE}/stats", headers={"Authorization": "Bearer admin-secre"}).status_code == 403
    assert client.get(f"{BASE}/stats", headers={"Authorization": "Bearer admin-secretX"}).status_code == 403
