"""Playwright tests: answer rating controls in the chat UI (specs/rag-feedback-loop R6, AC 7).

/chat/stream and /feedback are intercepted in the browser, so these tests need only the page
served at BASE_URL (see conftest.py), not an LLM or query capture.
"""

import json

from playwright.sync_api import Page, Route, expect

BASE_URL = "http://127.0.0.1:8000"
QUERY_ID = "q-0123456789abcdef"
ANSWER = "Alpha is the first letter."
SOURCE = {
    "file": "greek.txt",
    "page": None,
    "excerpt": "Alpha is the first letter",
    "chunk_id": "c-1",
    "search_type": "hybrid",
    "full_excerpt": "Alpha is the first letter",
    "score": None,
    "score_type": None,
}


def sse(*events) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def stream_with(query_id, sources=(SOURCE,), error=False):
    events = [{"type": "token", "content": ANSWER}]
    if error:
        events.append({"type": "error", "detail": "Internal server error", "code": "engine_error"})
    else:
        events.append({"type": "sources", "sources": list(sources), "query_id": query_id})

    def handle(route: Route):
        route.fulfill(status=200, content_type="text/event-stream", body=sse(*events))

    return handle


def feedback_recorder(requests: list, status=200):
    def handle(route: Route):
        body = json.loads(route.request.post_data or "{}")
        requests.append(body)
        if status == 200:
            payload = {"query_id": body["query_id"], "rating": body["rating"], "code": "ok"}
        else:
            payload = {"detail": "Internal server error", "code": "engine_error"}
        route.fulfill(status=status, content_type="application/json", body=json.dumps(payload))

    return handle


def ask(page: Page, question="What is alpha?"):
    page.goto(BASE_URL)
    page.locator("#msg-input").fill(question)
    page.locator("#send-btn").click()
    expect(page.locator(".system-message").last).to_contain_text(ANSWER)


def test_rating_up_then_down_with_comment(page: Page):
    requests: list = []
    page.route("**/chat/stream", stream_with(QUERY_ID))
    page.route("**/feedback", feedback_recorder(requests))
    ask(page)

    row = page.get_by_role("group", name="Rate this answer")
    up = row.get_by_role("button", name="Helpful answer", exact=True)
    down = row.get_by_role("button", name="Not helpful answer", exact=True)
    expect(up).to_have_attribute("aria-pressed", "false")

    up.click()
    expect(up).to_have_attribute("aria-pressed", "true")
    expect(row.locator(".feedback-status")).to_have_text("Thanks for the feedback.")
    assert requests[-1] == {"query_id": QUERY_ID, "rating": "up", "comment": None}

    down.click()
    expect(down).to_have_attribute("aria-pressed", "true")
    expect(up).to_have_attribute("aria-pressed", "false")
    comment = row.get_by_role("textbox", name="What was wrong with this answer? (optional)")
    expect(comment).to_be_focused()
    assert requests[-1] == {"query_id": QUERY_ID, "rating": "down", "comment": None}

    comment.fill("It cites the wrong letter")
    row.get_by_role("button", name="Send").click()
    expect(row.locator(".feedback-status")).to_have_text("Thanks — comment saved.")
    assert requests[-1] == {"query_id": QUERY_ID, "rating": "down", "comment": "It cites the wrong letter"}


def test_rating_is_keyboard_operable(page: Page):
    requests: list = []
    page.route("**/chat/stream", stream_with(QUERY_ID))
    page.route("**/feedback", feedback_recorder(requests))
    ask(page)
    up = page.get_by_role("button", name="Helpful answer", exact=True)
    up.focus()
    page.keyboard.press("Enter")
    expect(up).to_have_attribute("aria-pressed", "true")
    expect(up).to_be_focused()  # focus stays on the button after the save
    assert requests[-1]["rating"] == "up"
    page.keyboard.press("Tab")
    expect(page.get_by_role("button", name="Not helpful answer", exact=True)).to_be_focused()


def test_failed_submit_shows_an_inline_error_and_keeps_the_answer(page: Page):
    requests: list = []
    page.route("**/chat/stream", stream_with(QUERY_ID))
    page.route("**/feedback", feedback_recorder(requests, status=500))
    ask(page)
    up = page.get_by_role("button", name="Helpful answer", exact=True)
    up.click()
    status = page.locator(".feedback-status")
    expect(status).to_have_text("Could not save feedback: Internal server error")
    expect(status).to_have_class("feedback-status feedback-error")
    expect(up).to_have_attribute("aria-pressed", "false")
    expect(up).not_to_have_attribute("aria-disabled", "true")
    expect(page.locator(".system-message").last).to_contain_text(ANSWER)


def test_no_source_answers_can_be_rated(page: Page):
    page.route("**/chat/stream", stream_with(QUERY_ID, sources=()))
    page.route("**/feedback", feedback_recorder([]))
    ask(page)
    expect(page.get_by_role("group", name="Rate this answer")).to_be_visible()
    expect(page.locator(".sources-section")).to_have_count(0)


def test_no_controls_without_a_query_id(page: Page):
    page.route("**/chat/stream", stream_with(None))
    ask(page)
    expect(page.locator(".sources-section")).to_be_visible()
    expect(page.locator(".feedback-row")).to_have_count(0)


def test_no_controls_after_a_stream_error(page: Page):
    page.route("**/chat/stream", stream_with(QUERY_ID, error=True))
    page.goto(BASE_URL)
    page.locator("#msg-input").fill("What is alpha?")
    page.locator("#send-btn").click()
    expect(page.locator(".error-bubble").last).to_contain_text("Internal server error")
    expect(page.locator(".feedback-row")).to_have_count(0)
