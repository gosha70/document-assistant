"""The generated project as a whole (spec R3.3, R3.4, R4.2; SC4, SC11).

- The committed openapi.json and client/ equal a fresh regeneration (drift).
- The generated project's own test suite passes.
- History sent to the gateway reaches the engine's history prompt variant, through the real
  engine routes in process, on /query and /query/stream.
"""

from __future__ import annotations

import filecmp
import importlib.util
import subprocess
import sys
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from string import Template
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src.api import deps
from src.cli.scaffold.render import PROJECT_DIR

REPO_ROOT = Path(__file__).resolve().parent.parent
SHA = "3c7f025d7cc6dc3835b5800ceb04ed7590c1efdc"


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "generate_scaffold_client", REPO_ROOT / "scripts" / "generate_scaffold_client.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _tree_differences(left: Path, right: Path) -> list[str]:
    comparison = filecmp.dircmp(left, right, ignore=["__pycache__", ".ruff_cache", ".mypy_cache", ".pytest_cache"])
    problems = [f"only committed: {n}" for n in comparison.left_only] + [
        f"only regenerated: {n}" for n in comparison.right_only
    ]
    _, mismatch, errors = filecmp.cmpfiles(left, right, comparison.common_files, shallow=False)
    problems += [f"differs: {n}" for n in mismatch + errors]
    for sub in comparison.common_dirs:
        problems += [f"{sub}/{p}" for p in _tree_differences(left / sub, right / sub)]
    return problems


def test_committed_schema_and_client_match_a_regeneration(tmp_path):
    generator = _load_generator()
    generator.build(tmp_path)
    assert (tmp_path / "openapi.json").read_text() == (PROJECT_DIR / "openapi.json").read_text(), (
        "openapi.json is stale: run `poetry run python scripts/generate_scaffold_client.py`"
    )
    assert _tree_differences(PROJECT_DIR / "client", tmp_path / "client") == [], (
        "client/ is stale: run `poetry run python scripts/generate_scaffold_client.py`"
    )


def test_generated_project_tests_pass(tmp_path):
    target = tmp_path / "svc"
    scaffold = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli.main",
            "scaffold",
            "svc",
            "--out",
            str(target),
            "--engine-ref",
            SHA,
            "--allow-unverified-sha",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert scaffold.returncode == 0, scaffold.stderr
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly"],
        cwd=target,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert " passed" in result.stdout and " failed" not in result.stdout


# -- SC11: gateway → real engine routes, in process -------------------------------


@contextmanager
def gateway_package():
    """Import the generated gateway (``rag_service``) from the template project."""
    sys.path.insert(0, str(PROJECT_DIR))
    try:
        yield
    finally:
        sys.path.remove(str(PROJECT_DIR))
        for name in [m for m in sys.modules if m == "rag_service" or m.startswith("rag_service.")]:
            del sys.modules[name]


@pytest.fixture
def engine_app():
    """The engine's real FastAPI app with a no-op lifespan, a fake store and a recording LLM."""
    from src.api.main import create_app as create_engine_app

    @asynccontextmanager
    async def noop_lifespan(app):
        yield

    backend = MagicMock()
    backend.count.return_value = 1
    backend.get_embedding_provenance.return_value = None
    backend.hybrid_search.side_effect = lambda **kw: [
        Document(page_content="The scaffold generates a service.", metadata={"id": "c1", "source": "guide.md"})
    ]
    llm = MagicMock()
    llm.invoke.return_value = "It generates a service."
    del llm.stream
    deps._backend, deps._llm, deps._reranker, deps._embedding = backend, llm, None, MagicMock()
    app = create_engine_app()
    app.router.lifespan_context = noop_lifespan
    yield app, llm
    deps._backend = deps._llm = deps._reranker = deps._embedding = None


def gateway_settings(tmp_path: Path):
    from rag_service.config import load_settings

    config = tmp_path / "service.yaml"
    config.write_text(
        Template((PROJECT_DIR / "config" / "service.yaml.tmpl").read_text()).substitute(
            name="svc", min_contract_version=1
        )
    )
    return load_settings(
        config,
        environ={
            "INGEST_SPOOL_DIR": str(tmp_path / "spool"),
            "AUDIT_DESTINATION": str(tmp_path / "audit.log"),
            "ENGINE_URL": "http://engine.test",
        },
    )


HISTORY = [{"role": "user", "content": "earlier question"}, {"role": "assistant", "content": "earlier answer"}]
FORMATTED = "User: earlier question\nAssistant: earlier answer"


@pytest.mark.parametrize("route", ["/query", "/query/stream"])
def test_history_reaches_the_engine_history_variant(tmp_path, engine_app, route):
    app, llm = engine_app
    with gateway_package():
        from rag_service.app import create_app

        gateway = create_app(gateway_settings(tmp_path), engine_transport=httpx.ASGITransport(app=app))
        with TestClient(gateway) as client:
            resp = client.post(route, json={"question": "What does it generate?", "history": HISTORY})
            assert resp.status_code == 200
            if route == "/query":
                body = resp.json()
                assert body["answer"] == "It generates a service." and body["sources"][0]["document_id"] == "guide.md"
            else:
                assert '"type":"done"' in resp.text.replace(" ", "")
            prompt = llm.invoke.call_args.args[0]
            assert FORMATTED in prompt

            llm.invoke.reset_mock()
            client.post(route, json={"question": "No history this time"})
            assert "earlier question" not in llm.invoke.call_args.args[0]


def test_gateway_ready_against_the_real_engine_contract(tmp_path, engine_app):
    app, _ = engine_app
    deps.set_startup_complete(True)
    deps._backend.collection_exists.return_value = True
    try:
        with gateway_package():
            from rag_service.app import create_app

            gateway = create_app(gateway_settings(tmp_path), engine_transport=httpx.ASGITransport(app=app))
            with TestClient(gateway) as client:
                resp = client.get("/ready")
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "ready"
    finally:
        deps.set_startup_complete(False)


def test_committed_openapi_validates():
    """SC4: openapi.json is a valid OpenAPI document (openapi-spec-validator)."""
    import json

    from openapi_spec_validator import validate

    validate(json.loads((PROJECT_DIR / "openapi.json").read_text(encoding="utf-8")))
