"""Shared fixtures: gateway settings on a temporary spool, a fake engine, and a running app."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rag_service.app import create_app
from rag_service.config import Settings, load_settings
from tests.fake_engine import FakeEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config" / "service.yaml"


def make_settings(tmp_path: Path, **sections: dict[str, Any]) -> Settings:
    """The shipped config with a temporary spool and audit file, plus per-section overrides."""
    environ = {
        "INGEST_SPOOL_DIR": str(tmp_path / "spool"),
        "AUDIT_DESTINATION": str(tmp_path / "audit.log"),
        "ENGINE_URL": "http://engine.test",
    }
    settings = load_settings(CONFIG_FILE, environ=environ)
    for section, values in sections.items():
        setattr(settings, section, getattr(settings, section).model_copy(update=values))
    return settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@contextmanager
def running(settings: Settings, engine: FakeEngine) -> Iterator[TestClient]:
    app = create_app(settings, engine_transport=engine.transport())
    with TestClient(app) as client:
        yield client


@pytest.fixture
def gateway(settings: Settings, engine: FakeEngine) -> Iterator[TestClient]:
    with running(settings, engine) as client:
        yield client


def audit_records(settings: Settings) -> list[dict[str, Any]]:
    """Audit lines written to the file destination (call after the app shut down)."""
    path = Path(settings.audit.destination)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def spool_entries(settings: Settings) -> list[str]:
    spool = Path(settings.ingest.spool_dir)
    return sorted(p.name for p in spool.iterdir() if p.name != ".rag-service-spool") if spool.exists() else []


def wait_for(predicate, timeout: float = 5.0, interval: float = 0.02) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(interval)
