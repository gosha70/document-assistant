"""`document-assistant scaffold`: options, rendering per combination, the record, and packaging
(spec R3.1–R3.3, SC4)."""

from __future__ import annotations

import argparse
import http.server
import itertools
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import pytest
import yaml

from src.cli import main as cli
from src.cli.scaffold import command
from src.cli.scaffold.provenance import ResolvedRef
from src.cli.scaffold.render import PROJECT_DIR

REPO_ROOT = Path(__file__).resolve().parent.parent
SHA = "3c7f025d7cc6dc3835b5800ceb04ed7590c1efdc"
REF = ResolvedRef("v9.9.9", "tag", SHA, "ls-remote", "2026-12-06T00:00:00+00:00")
COMBINATIONS = list(itertools.product(["qdrant", "chroma"], ["openai", "ollama"]))


def args(name="demo", vector_store="qdrant", llm="openai") -> argparse.Namespace:
    return argparse.Namespace(name=name, vector_store=vector_store, llm=llm)


def render(vector_store="qdrant", llm="openai", name="demo") -> dict[str, bytes]:
    files = command.build_files(args(name, vector_store, llm), REF, command.load_defaults())
    return {rel: out.content for rel, out in files.items()}


@pytest.fixture(autouse=True)
def outside_any_repo(tmp_path, monkeypatch):
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)


@pytest.mark.parametrize("vector_store, llm", COMBINATIONS)
def test_every_combination_renders_completely(vector_store, llm):
    files = render(vector_store, llm)
    expected = {
        "README.md",
        "Dockerfile",
        "docker-compose.yml",
        "engine/config.yaml",
        "config/service.yaml",
        ".env.example",
        "pyproject.toml",
        "openapi.json",
        "openapi-python-client.yaml",
        "client_stream.py",
        "examples/curl.sh",
        "scaffold.json",
        "tests/test_smoke.py",
        "rag_service/app.py",
    }
    assert expected <= set(files)
    assert not [rel for rel in files if rel.endswith(".tmpl") or rel.startswith("_fragments")]
    assert any(rel.startswith("client/rag_service_client/") for rel in files)
    for rel, content in files.items():
        if rel.endswith((".md", ".yml", ".yaml", ".toml", ".example")):
            text = content.decode()
            compose_variables = ("OPENAI_API_KEY", "SERVICE_PORT")  # interpolated by docker compose
            leftovers = [
                line for line in text.splitlines() if "${" in line and not any(v in line for v in compose_variables)
            ]
            assert leftovers == [], (rel, leftovers)


@pytest.mark.parametrize("vector_store, llm", COMBINATIONS)
def test_rendered_configs_match_the_options(vector_store, llm):
    files = render(vector_store, llm)
    compose = yaml.safe_load(files["docker-compose.yml"])
    engine_config = yaml.safe_load(files["engine/config.yaml"])
    service = yaml.safe_load(files["config/service.yaml"])
    assert (
        compose["services"]["engine"]["build"]["context"] == f"https://github.com/gosha70/document-assistant.git#{SHA}"
    )
    assert ("qdrant" in compose["services"]) is (vector_store == "qdrant")
    assert engine_config["vectorstore"]["backend"] == vector_store
    assert engine_config["llm"]["backend"] == llm
    assert "api_key" not in engine_config["llm"]
    assert service["engine"]["min_contract_version"] == command.load_defaults()["engine"]["min_contract_version"]
    env = compose["services"]["engine"].get("environment", {})
    assert ("OPENAI_API_KEY" in env) is (llm == "openai")
    assert ("OPENAI_API_KEY" in files[".env.example"].decode()) is (llm == "openai")
    assert "OPENAI_API_KEY" not in json.dumps(compose["services"]["service"])  # the gateway never holds LLM secrets
    assert compose["services"]["service"].get("deploy") is None  # one replica
    assert compose["services"]["service"]["ports"] == ["${SERVICE_PORT:-8080}:8080"]
    assert "SERVICE_PORT" in files[".env.example"].decode()


def test_rendering_is_deterministic():
    assert render() == render()


def test_api_files_do_not_depend_on_the_options():
    renders = [render(vs, llm, name=f"svc-{vs}-{llm}") for vs, llm in COMBINATIONS]
    api_files = [
        rel
        for rel in renders[0]
        if rel.startswith(("rag_service/", "client/", "tests/")) or rel in ("openapi.json", "client_stream.py")
    ]
    for rel in api_files:
        assert len({r[rel] for r in renders}) == 1, rel


def test_scaffold_record():
    record = json.loads(render()["scaffold.json"])
    assert record == {
        "name": "demo",
        "vector_store": "qdrant",
        "llm": "openai",
        "engine_repo_url": "https://github.com/gosha70/document-assistant.git",
        "requested_ref": "v9.9.9",
        "ref_kind": "tag",
        "resolved_sha": SHA,
        "verification": "ls-remote",
        "resolved_at": "2026-12-06T00:00:00+00:00",
        "scaffolder_version": cli.distribution_version(),
    }
    readme = render()["README.md"].decode()
    for value in ("v9.9.9", SHA, "ls-remote", "2026-12-06T00:00:00+00:00"):
        assert value in readme


def run_cli(*argv: str) -> int:
    return cli.main(["scaffold", *argv])


@pytest.fixture
def no_network(monkeypatch):
    monkeypatch.setattr(
        command,
        "resolve_ref",
        lambda url, ref, **kw: ResolvedRef(
            ref, "branch" if ref == "main" else "tag", SHA, "ls-remote", REF.resolved_at
        ),
    )


def test_cli_scaffolds_and_refuses_a_second_run(tmp_path, no_network, capsys):
    target = tmp_path / "svc"
    assert run_cli("my-svc", "--out", str(target), "--vector-store", "chroma", "--llm", "ollama") == 0
    out = capsys.readouterr().out
    assert f"engine {command.load_defaults()['engine']['default_ref']} -> {SHA}" in out
    assert "created: docker-compose.yml" in out
    assert json.loads((target / "scaffold.json").read_text())["vector_store"] == "chroma"
    assert os.access(target / "examples" / "curl.sh", os.X_OK)

    assert run_cli("my-svc", "--out", str(target)) == command.EXIT_FAILURE
    assert "not empty" in capsys.readouterr().err
    (target / "notes.txt").write_text("mine")
    assert run_cli("my-svc", "--out", str(target), "--force") == 0
    out = capsys.readouterr().out
    assert "overwritten: README.md" in out and "not managed: notes.txt" in out


def test_default_out_is_the_name(tmp_path, no_network):
    assert run_cli("named-svc") == 0
    assert (Path.cwd() / "named-svc" / "scaffold.json").exists()


def test_branch_refs_warn(tmp_path, no_network, capsys):
    assert run_cli("svc", "--out", str(tmp_path / "svc"), "--engine-ref", "main") == 0
    assert "is a branch" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name", ["Bad", "1svc", "svc/../x", "-svc", "s" * 64, "svc_name", "", "svc\n", "svc\ninjected: true"]
)
def test_invalid_names(name, capsys, no_network, tmp_path):
    try:
        code = run_cli(name, "--out", str(tmp_path / "x"))
    except SystemExit as exc:  # argparse rejects a name that looks like an option
        code = exc.code
    assert code == cli.EXIT_USAGE
    assert not (tmp_path / "x").exists()


def test_resolution_failure_writes_nothing(tmp_path, monkeypatch, capsys):
    from src.cli.scaffold.provenance import RefResolutionError

    def fail(*a, **k):
        raise RefResolutionError("tag v0 not found")

    monkeypatch.setattr(command, "resolve_ref", fail)
    assert run_cli("svc", "--out", str(tmp_path / "svc")) == command.EXIT_FAILURE
    assert "tag v0 not found" in capsys.readouterr().err and not (tmp_path / "svc").exists()


def test_scaffold_help_lists_the_options(capsys):
    with pytest.raises(SystemExit):
        cli.main(["scaffold", "--help"])
    out = capsys.readouterr().out
    for option in ("--out", "--vector-store", "--llm", "--engine-ref", "--allow-unverified-sha", "--force"):
        assert option in out


def test_defaults_come_from_package_data():
    defaults = yaml.safe_load((PROJECT_DIR.parent / "defaults.yaml").read_text())
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    parsed = parser.parse_args(["svc"])
    assert (parsed.vector_store, parsed.llm, parsed.engine_ref) == (
        defaults["vector_store"],
        defaults["llm"],
        defaults["engine"]["default_ref"],
    )


# -- SC4: a plain (non-dev) install can scaffold ---------------------------------


def test_scaffold_runs_without_dev_dependencies(tmp_path):
    """The generator is a dev dependency; scaffold must never import it."""
    target = tmp_path / "svc"
    code = (
        "import sys; sys.modules['openapi_python_client'] = None; "
        "from src.cli.main import main; "
        f"sys.exit(main(['scaffold', 'svc', '--out', {str(target)!r}, '--engine-ref', '{SHA}', '--allow-unverified-sha']))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (target / "client" / "rag_service_client" / "client.py").exists()


def test_wheel_contains_the_scaffold_package_data(tmp_path):
    result = subprocess.run(
        ["poetry", "build", "--format", "wheel", "--output", str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    (wheel,) = tmp_path.glob("*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    project = "src/cli/scaffold/project/"
    for rel in (
        "src/cli/scaffold/defaults.yaml",
        "src/cli/scaffold/smoke/engine.yaml",
        "src/cli/scaffold/smoke/stub_llm.py",
        project + "smoke.py",
        project + ".env.example.tmpl",
        project + "openapi.json",
        project + "client/rag_service_client/client.py",
        project + "_fragments/engine_llm/openai",
        project + "_fragments/compose_store_service/chroma",
        project + "rag_service/app.py",
        project + "examples/curl.sh",
    ):
        assert rel in names, rel
    tracked = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", str(PROJECT_DIR)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert tracked and set(tracked) - names == set()


def test_os_errors_are_reported_without_a_traceback(tmp_path, no_network, capsys):
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        assert run_cli("svc", "--out", str(locked / "svc")) == command.EXIT_FAILURE
    finally:
        locked.chmod(0o700)
    err = capsys.readouterr().err
    assert err.startswith("scaffold: error:") and "Traceback" not in err and "nothing was written" in err


def test_os_clutter_is_never_rendered(tmp_path, monkeypatch):
    from src.cli.scaffold import render as render_module

    project = tmp_path / "project"
    (project / "examples" / "__pycache__").mkdir(parents=True)
    (project / "README.md.tmpl").write_text("# ${name}\n")
    (project / "examples" / "curl.sh").write_text("#!/bin/sh\n")
    (project / "examples" / ".DS_Store").write_bytes(b"\x00")
    (project / "Thumbs.db").write_bytes(b"\x00")
    (project / "examples" / "__pycache__" / "x.pyc").write_bytes(b"\x00")
    monkeypatch.setattr(render_module, "PROJECT_DIR", project)
    assert sorted(render_module.render_project({"name": "svc"}, {})) == ["README.md", "examples/curl.sh"]


# -- the generated project's runtime files -----------------------------------------


@pytest.mark.skipif(shutil.which("docker") is None, reason="needs the docker CLI")
@pytest.mark.parametrize("port, expected", [(None, "8080"), ("18099", "18099")])
def test_compose_publishes_the_configured_host_port(tmp_path, port, expected):
    target = tmp_path / "svc"
    for rel, content in render().items():
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        (target / rel).write_bytes(content)
    env = {k: v for k, v in os.environ.items() if k != "SERVICE_PORT"}
    env["OPENAI_API_KEY"] = "test-placeholder"
    if port is not None:
        env["SERVICE_PORT"] = port
    result = subprocess.run(
        ["docker", "compose", "config", "--format", "json"], cwd=target, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    (published,) = json.loads(result.stdout)["services"]["service"]["ports"]
    assert (published["published"], published["target"]) == (expected, 8080)


class _StubGateway(http.server.BaseHTTPRequestHandler):
    """Answers like the gateway, except that /query fails with a 502."""

    def _json(self, status: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802 - http.server API
        if self.path.startswith("/ingest/"):
            self._json(200, {"status": "succeeded"})
        else:
            self._json(200, {"status": "ready"})

    def do_POST(self):  # noqa: N802 - http.server API
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path == "/ingest":
            self._json(202, {"job_id": "a" * 32, "status": "queued"})
        else:
            self._json(502, {"code": "engine_error", "message": "The RAG engine failed.", "request_id": "r"})

    def log_message(self, *args):
        pass


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("curl") is None, reason="needs bash and curl")
def test_curl_example_stops_on_a_failed_request(tmp_path):
    target = tmp_path / "svc"
    for rel, content in render().items():
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        (target / rel).write_bytes(content)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubGateway)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        result = subprocess.run(
            ["bash", "examples/curl.sh", url], cwd=target, capture_output=True, text=True, timeout=60
        )
    finally:
        server.shutdown()
    assert result.returncode != 0
    assert "succeeded" in result.stdout and "engine_error" in result.stdout  # the error body is still shown
    assert "== POST /query/stream" not in result.stdout  # stopped at the failed request
