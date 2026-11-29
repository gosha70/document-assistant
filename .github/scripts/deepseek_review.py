#!/usr/bin/env python3
"""Advisory DeepSeek code review for a pull request.

Reads the PR diff, asks DeepSeek for findings, and posts them as a single sticky
comment that is updated in place on each push.

Advisory by design: the script exits 0 even when findings are reported, so the
review informs the author without blocking the merge. Making it blocking is a
branch-protection decision, not a script change. Provider, git and GitHub API
failures are logged and annotated as warnings, and also exit 0. When a review
cannot run, the sticky comment is replaced with a "could not run" notice, so a
review of an older commit never looks current and misconfiguration is visible.

The diff is untrusted input. It is sent as data to be reviewed. Before the reply
is posted, HTML outside code is escaped and @-mentions are neutralised.
Nothing in the reply is executed, and no PR state is changed beyond that one
comment.

Settings live in config/deepseek_review.yaml and the prompts in
prompts/deepseek_review.yaml. The only dependency beyond the stdlib is PyYAML.
A broken config or prompt file fails the job on purpose: that is a bug in the
repository, not a provider problem, and the PR that introduces it should go red.

Environment:
  DEEPSEEK_API_KEY   required; the job skips when absent (e.g. fork PRs)
  DEEPSEEK_MODEL     optional override of the configured model
  GITHUB_TOKEN       required to post, unless --dry-run
  GITHUB_REPOSITORY  owner/repo
  PR_NUMBER, BASE_SHA, HEAD_SHA
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from http import HTTPStatus
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config" / "deepseek_review.yaml"
PROMPT_PATH = REPO_ROOT / "prompts" / "deepseek_review.yaml"

MARKER = "<!-- deepseek-review -->"
MODEL_ENV = "DEEPSEEK_MODEL"
GITHUB_API = "https://api.github.com"
GITHUB_PAGE_SIZE = 100  # the maximum GitHub allows for list endpoints
COMMENT_TITLE = "## 🔍 DeepSeek review (advisory)"
SHORT_SHA_LEN = 7
MIN_FENCE_LEN = 3
FINISH_REASON_LENGTH = "length"  # DeepSeek's finish_reason when max_tokens cut the reply off

# 4xx statuses that mean "try again later", not "misconfigured".
TRANSIENT_CLIENT_STATUSES = frozenset({HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.TOO_MANY_REQUESTS})

# Shown in the "could not run" notice for permanent client errors.
CLIENT_ERROR_HINT = (
    "Common causes: invalid API key (401), exhausted account balance (402), "
    "unknown model or invalid request (400/422). The workflow log has the response body."
)
TRANSIENT_ERROR_HINT = "This is usually temporary; the next push retries the review."
UNUSABLE_REPLY_HINT = (
    "DeepSeek answered, but the reply could not be used. If this repeats, check the model "
    "and max_tokens in config/deepseek_review.yaml; the workflow log has details."
)

# GitHub notifies "@name" / "@org/team" after a non-word character outside code;
# a zero-width space after "@" stops that.
MENTION_RE = re.compile(r"(?<!\w)@(?=[A-Za-z0-9])")
# Code GitHub renders literally, following CommonMark closely enough to never call
# plain text "code": a fenced block opens at the start of a line with 3+ backticks or
# tildes and closes on a line with at least as many of the same character; an inline
# span closes only on a backtick run of exactly the opening length, on the same line.
# An opening run escaped with "\" is not code. Anything unmatched is treated as text,
# which is the safe direction (it gets escaped).
CODE_RE = re.compile(
    r"^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^ {0,3}(?P=fence)[`~]*[ \t]*$"
    r"|(?<![\\`])(?P<tick>`+)(?!`)[^\n]*?(?<!`)(?P=tick)(?!`)",
    re.DOTALL | re.MULTILINE,
)
BACKTICK_RUN_RE = re.compile(r"`+")
ZERO_WIDTH_SPACE = "​"
NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')

# Failures that must never fail an advisory job: network and TLS errors
# (OSError covers URLError, HTTPError, TimeoutError, ConnectionResetError),
# truncated or malformed responses (HTTPException, ValueError covers
# JSONDecodeError), unusable replies (RuntimeError) and git failures.
ADVISORY_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    http.client.HTTPException,
    ValueError,
    RuntimeError,
    subprocess.CalledProcessError,
)

logger = logging.getLogger("deepseek_review")


def load_settings() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_prompts() -> dict[str, str]:
    """Return the system prompt, user-message template and truncation note."""
    with PROMPT_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def annotate_warning(message: str) -> None:
    """Emit a GitHub Actions warning annotation (shown on the run summary)."""
    escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    sys.stdout.write(f"::warning title=DeepSeek review::{escaped}\n")


def advisory_failure(what: str, exc: BaseException) -> int:
    message = f"{what}: {type(exc).__name__}: {exc}"
    logger.warning(message)
    annotate_warning(message)
    return 0


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def collect_diff(base: str, head: str, settings: dict[str, Any]) -> tuple[str, bool]:
    """Return (diff, truncated). Empty diff means nothing reviewable."""
    excludes = [f":(exclude){path}" for path in settings["excluded_paths"]]
    diff = run(["git", "diff", "--unified=3", f"{base}...{head}", "--", ".", *excludes])
    limit = settings["max_diff_chars"]
    if len(diff) > limit:
        return diff[:limit], True
    return diff, False


def ask_deepseek(
    diff: str, truncated: bool, model: str, api_key: str, prompts: dict[str, str], settings: dict[str, Any]
) -> tuple[str, dict[str, Any], bool]:
    """Return (review, usage, cut_off); cut_off is True when max_tokens ended the reply."""
    note = prompts["truncated_note"] if truncated else ""
    # A fence longer than any backtick run in the diff, so the diff cannot close it.
    longest = max((len(run) for run in BACKTICK_RUN_RE.findall(diff)), default=0)
    fence = "`" * max(MIN_FENCE_LEN, longest + 1)
    user_message = prompts["user_template"].format(diff=diff, truncated_note=note, fence=fence)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompts["system_prompt"]},
            {"role": "user", "content": user_message},
        ],
        "temperature": settings["temperature"],
        "max_tokens": settings["max_tokens"],
        "thinking": settings["thinking"],
    }
    request = urllib.request.Request(
        settings["api_url"],
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    started = time.monotonic()
    outcome = "error"
    usage: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(request, timeout=settings["request_timeout_sec"]) as response:
            body = json.load(response)
        if not isinstance(body, dict):
            raise RuntimeError(f"unexpected response type {type(body).__name__}")
        raw_usage = body.get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        outcome = "ok"
    finally:
        logger.info(
            "deepseek call model=%s outcome=%s latency_ms=%d prompt_tokens=%s completion_tokens=%s",
            model,
            outcome,
            round((time.monotonic() - started) * 1000),
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"no usable choices in response: {json.dumps(body)[: settings['error_preview_chars']]}")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("model returned empty content")
    return content.strip(), usage, choices[0].get("finish_reason") == FINISH_REASON_LENGTH


def github(
    method: str, url: str, token: str, timeout: float, payload: dict[str, Any] | None = None
) -> tuple[Any, str | None]:
    """Call the GitHub REST API. Returns (decoded body, Link header)."""
    request = urllib.request.Request(
        url,
        method=method,
        data=json.dumps(payload).encode() if payload else None,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response), response.headers.get("Link")


def next_page(link_header: str | None) -> str | None:
    """Return the rel="next" URL, refusing anything off the GitHub API so the token never leaves it."""
    match = NEXT_LINK_RE.search(link_header or "")
    if not match:
        return None
    url = match.group(1)
    if not url.startswith(f"{GITHUB_API}/"):
        raise ValueError(f"refusing to follow pagination link outside {GITHUB_API}: {url}")
    return url


def list_comments(repo: str, pr: str, token: str, timeout: float) -> Iterator[dict[str, Any]]:
    """Yield every issue comment on the PR, following pagination."""
    url: str | None = f"{GITHUB_API}/repos/{repo}/issues/{pr}/comments?per_page={GITHUB_PAGE_SIZE}"
    while url:
        page, link = github("GET", url, token, timeout)
        if not isinstance(page, list):
            raise RuntimeError(f"unexpected comments page type {type(page).__name__}")
        yield from page
        url = next_page(link)


def upsert_comment(repo: str, pr: str, token: str, body: str, settings: dict[str, Any], create: bool = True) -> str:
    """Update this job's previous comment if present, else create one (unless create is False)."""
    timeout = settings["github_timeout_sec"]
    for comment in list_comments(repo, pr, token, timeout):
        author = (comment.get("user") or {}).get("login")
        if author == settings["bot_login"] and MARKER in (comment.get("body") or ""):
            github(
                "PATCH", f"{GITHUB_API}/repos/{repo}/issues/comments/{comment['id']}", token, timeout, {"body": body}
            )
            return f"updated comment {comment['id']}"
    if not create:
        return "no earlier review comment to update"
    created, _ = github("POST", f"{GITHUB_API}/repos/{repo}/issues/{pr}/comments", token, timeout, {"body": body})
    return f"created comment {created.get('id') if isinstance(created, dict) else '?'}"


def sanitize(text: str) -> str:
    """Make untrusted model output safe to post.

    Outside code, "&" and "<" are escaped, so the text cannot open HTML (no
    spoofed marker, no unclosed comment hiding the footer) or smuggle a mention
    through an entity such as "&#64;", and mentions get a zero-width space.
    Code spans and blocks are left untouched: GitHub renders them literally.
    """
    out: list[str] = []
    pos = 0
    for match in CODE_RE.finditer(text):
        out.extend((_escape_text(text[pos : match.start()]), match.group(0)))
        pos = match.end()
    out.append(_escape_text(text[pos:]))
    return "".join(out)


def _escape_text(text: str) -> str:
    escaped = text.replace("&", "&amp;").replace("<", "&lt;")
    return MENTION_RE.sub("@" + ZERO_WIDTH_SPACE, escaped)


def footer(model: str, extra: str) -> str:
    return f"<sub>`{model}` · {extra} · advisory only, does not gate merge</sub>"


def publish(body: str, dry_run: bool, settings: dict[str, Any], create: bool = True) -> int:
    if dry_run:
        sys.stdout.write(f"--- dry run, comment body follows ---\n{body}\n")
        return 0
    token, repo, pr = (
        os.environ.get("GITHUB_TOKEN", ""),
        os.environ.get("GITHUB_REPOSITORY", ""),
        os.environ.get("PR_NUMBER", ""),
    )
    if not (token and repo and pr):
        logger.info("GITHUB_TOKEN/REPOSITORY/PR_NUMBER missing — printing instead of posting.")
        sys.stdout.write(f"{body}\n")
        return 0
    try:
        logger.info(upsert_comment(repo, pr, token, body, settings, create))
    except ADVISORY_ERRORS as exc:
        return advisory_failure("Could not post the review comment", exc)
    return 0


def post_notice(reason: str, hint: str, model: str, head: str, dry_run: bool, settings: dict[str, Any]) -> int:
    """Replace the sticky comment so a review of an older commit never looks current."""
    notice = (
        f"{MARKER}\n{COMMENT_TITLE}\n\n"
        f"The review could not run for `{head[:SHORT_SHA_LEN]}`: {reason}. {hint}\n\n"
        f"{footer(model, 'review not run')}"
    )
    return publish(notice, dry_run, settings)


def handle_review_error(exc: BaseException, model: str, head: str, dry_run: bool, settings: dict[str, Any]) -> int:
    advisory_failure("DeepSeek review unavailable", exc)
    if not isinstance(exc, urllib.error.HTTPError):
        # Network failures and non-JSON bodies (typically a proxy's error page) are worth
        # retrying; a well-formed reply with nothing usable in it will likely repeat.
        network = isinstance(exc, (OSError, http.client.HTTPException, json.JSONDecodeError))
        hint = TRANSIENT_ERROR_HINT if network else UNUSABLE_REPLY_HINT
        # Only the exception type is posted; messages can echo response content.
        return post_notice(type(exc).__name__, hint, model, head, dry_run, settings)
    try:
        preview = exc.read()[: settings["error_preview_chars"]].decode(errors="replace")
    except ADVISORY_ERRORS:
        preview = ""
    if preview:
        logger.warning("DeepSeek error body: %s", preview)
    client_error = HTTPStatus.BAD_REQUEST <= exc.code < HTTPStatus.INTERNAL_SERVER_ERROR
    permanent = client_error and exc.code not in TRANSIENT_CLIENT_STATUSES
    hint = CLIENT_ERROR_HINT if permanent else TRANSIENT_ERROR_HINT
    return post_notice(f"DeepSeek returned HTTP {exc.code}", hint, model, head, dry_run, settings)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    dry_run = "--dry-run" in sys.argv
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        logger.info("DEEPSEEK_API_KEY is not set — skipping review (expected on fork PRs).")
        return 0

    base, head = os.environ.get("BASE_SHA", ""), os.environ.get("HEAD_SHA", "")
    if not base or not head:
        logger.info("BASE_SHA/HEAD_SHA missing — nothing to review.")
        return 0

    settings = load_settings()
    prompts = load_prompts()
    model = os.environ.get(MODEL_ENV) or settings["model"]

    try:
        diff, truncated = collect_diff(base, head, settings)
    except ADVISORY_ERRORS as exc:
        advisory_failure("Could not collect the diff", exc)
        return post_notice(
            f"the diff could not be collected ({type(exc).__name__})", TRANSIENT_ERROR_HINT, model, head, dry_run, settings
        )
    if not diff.strip():
        logger.info("No reviewable changes after exclusions — skipping.")
        # Retire an earlier review so it does not look current; never create one,
        # so PRs that only touch excluded files (e.g. lockfiles) stay quiet.
        notice = (
            f"{MARKER}\n{COMMENT_TITLE}\n\n"
            f"Nothing to review in `{head[:SHORT_SHA_LEN]}`: every change is in an excluded path. "
            "The earlier review no longer applies.\n\n"
            f"{footer(model, 'review not run')}"
        )
        return publish(notice, dry_run, settings, create=False)

    logger.info("reviewing %d chars of diff with %s (truncated=%s)", len(diff), model, truncated)
    try:
        review, usage, cut_off = ask_deepseek(diff, truncated, model, api_key, prompts, settings)
    except ADVISORY_ERRORS as exc:
        return handle_review_error(exc, model, head, dry_run, settings)

    tokens = f"{usage.get('prompt_tokens', '?')} in / {usage.get('completion_tokens', '?')} out"
    details = f"{tokens} tokens · reviewed `{base[:SHORT_SHA_LEN]}...{head[:SHORT_SHA_LEN]}`"
    if truncated:
        details += " · diff truncated"
    if cut_off:
        details += " · review cut off at max_tokens"
    body = f"{MARKER}\n{COMMENT_TITLE}\n\n{sanitize(review)}\n\n{footer(model, details)}"
    return publish(body, dry_run, settings)


if __name__ == "__main__":
    sys.exit(main())
