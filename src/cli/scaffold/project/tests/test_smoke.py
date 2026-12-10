"""End-to-end smoke test against a running stack (skipped unless RAG_SERVICE_URL is set).

    docker compose up -d
    RAG_SERVICE_URL=http://localhost:8080 pytest tests/test_smoke.py

The check itself lives in smoke.py (also runnable as `python smoke.py URL`), so
`document-assistant scaffold --smoke` and the compose workflow assert exactly the same things.
"""

from __future__ import annotations

import os

import pytest

import smoke

BASE_URL = os.environ.get("RAG_SERVICE_URL")
READY_TIMEOUT_SECONDS = float(os.environ.get(smoke.READY_TIMEOUT_ENV) or smoke.DEFAULT_READY_TIMEOUT_SECONDS)
JOB_TIMEOUT_SECONDS = float(os.environ.get(smoke.JOB_TIMEOUT_ENV) or smoke.DEFAULT_JOB_TIMEOUT_SECONDS)

pytestmark = pytest.mark.skipif(not BASE_URL, reason="set RAG_SERVICE_URL to run against a live stack")


def test_ingest_then_cited_answer():
    smoke.run_smoke(BASE_URL or "", ready_timeout=READY_TIMEOUT_SECONDS, job_timeout=JOB_TIMEOUT_SECONDS)
