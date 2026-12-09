"""`scaffold --smoke` pieces: the stub LLM, the runner's process handling, and the command's
routing (spec R5.1). The full run is the scaffold-smoke CI workflow."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from src.cli import main as cli
from src.cli.scaffold import command
from src.cli.scaffold.provenance import ResolvedRef
from src.cli.scaffold.smoke import runner
from src.cli.scaffold.smoke.stub_llm import ANSWER_PREFIX, Handler, answer_for

SHA = "325d298281d621cd42189b4c76cd752d9583cd10"
PROMPT = "System rules.\n\nContext: The scaffold command generates a service. It writes a client.\nUser: What?\nAnswer:"


# -- stub LLM ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "messages, expected",
    [
        ([{"role": "user", "content": PROMPT}], ANSWER_PREFIX + "The scaffold command generates a service."),
        ([{"role": "user", "content": "no context marker here"}], ANSWER_PREFIX + "no context marker here"),
        ([], ANSWER_PREFIX + "no context was provided."),
    ],
)
def test_stub_answers_deterministically(messages, expected):
    assert answer_for(messages) == expected


def test_stub_context_ends_at_an_indented_user_line():
    prompt = "Context: First fact here. Second.\n   User: question?"
    assert answer_for([{"role": "user", "content": prompt}]) == ANSWER_PREFIX + "First fact here."


@pytest.mark.parametrize(
    "prompt",
    [
        "Context:" + " a" * 200_000,  # no sentence end, no User line
        "Context:" + "a" * 400_000,
        "Context:" + "\n" * 200_000 + "x",
        "a." * 200_000,
    ],
)
def test_stub_parsing_is_linear_on_pathological_prompts(prompt):
    """The prompt is caller-supplied: parsing must not backtrack (CodeQL py/polynomial-redos)."""
    started = time.monotonic()
    answer = answer_for([{"role": "user", "content": prompt}])
    assert time.monotonic() - started < 1.0
    assert answer.startswith(ANSWER_PREFIX)


@pytest.fixture
def stub_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_stub_speaks_openai_chat_completions(stub_url):
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="smoke-stub", base_url=f"{stub_url}/v1", api_key="placeholder", max_tokens=32)
    expected = ANSWER_PREFIX + "The scaffold command generates a service."
    assert llm.invoke(PROMPT).content == expected
    assert "".join(chunk.content for chunk in llm.stream(PROMPT)) == expected


def test_stub_health_models_and_errors(stub_url):
    with urllib.request.urlopen(f"{stub_url}/health") as resp:
        assert json.loads(resp.read()) == {"status": "ok"}
    with urllib.request.urlopen(f"{stub_url}/v1/models") as resp:
        assert json.loads(resp.read())["data"][0]["id"] == "smoke-stub"
    bad = urllib.request.Request(f"{stub_url}/v1/chat/completions", data=b"{not json", method="POST")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(bad)
    assert exc.value.code == 400


def test_stub_runs_as_a_standalone_script(tmp_path):
    """The compose workflow runs it with a bare Python, outside this package."""
    port = runner._free_port()
    process = subprocess.Popen([sys.executable, "-I", str(runner.STUB_SCRIPT), "--port", str(port)], cwd=tmp_path)
    try:
        deadline = time.monotonic() + 10
        while not runner._http_ok(f"http://127.0.0.1:{port}/health"):
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.1)
    finally:
        process.terminate()
        process.wait(5)


# -- runner -----------------------------------------------------------------------


def test_engine_config_points_at_the_stub_and_a_temp_store(tmp_path):
    path = runner._engine_config(tmp_path, 4242)
    config = yaml.safe_load(path.read_text())
    assert config["llm"] == {
        "backend": "openai",
        "model": "smoke-stub",
        "api_key": "smoke-test-placeholder",
        "base_url": "http://127.0.0.1:4242/v1",
    }
    assert config["vectorstore"]["persist_directory"] == str(tmp_path / "chroma")
    assert config["embedding"]["type"] == "huggingface" and config["reranker"]["enabled"] is True


def test_inherited_engine_and_gateway_settings_are_cleared():
    environ = {
        "PATH": "/usr/bin",
        "HOME": "/home/x",
        "HF_HOME": "/cache/hf",
        "DOT_CONFIG_PATH": "/etc/other.yaml",
        "RAG_SERVICE_CONFIG": "/etc/svc.yaml",
        "ENGINE_TOKEN": "secret",
        "INGEST_MAX_FILE_BYTES": "1",
        "AUDIT_DESTINATION": "/dev/full",
        "CITATIONS_SNIPPET_CHARS": "1",
        "LOGGING_LEVEL": "ERROR",
    }
    assert runner.clean_env(environ) == {"PATH": "/usr/bin", "HOME": "/home/x", "HF_HOME": "/cache/hf"}


def test_engine_root_is_this_source_tree():
    root = runner.engine_root()
    assert (root / "config" / "defaults.yaml").is_file() and (root / "src" / "api" / "main.py").is_file()


def test_engine_root_without_config_is_a_clear_error(tmp_path, monkeypatch):
    import src

    fake_src = tmp_path / "src"
    fake_src.mkdir()
    monkeypatch.setattr(src, "__file__", str(fake_src / "__init__.py"))
    with pytest.raises(runner.SmokeError, match="source checkout"):
        runner.engine_root()


def test_stop_kills_the_whole_process_group(tmp_path):
    pid_file = tmp_path / "child.pid"
    script = f"sleep 60 & echo $! > {pid_file}; trap '' TERM; wait"  # the parent ignores SIGTERM
    process = runner._start("sleeper", ["sh", "-c", script], tmp_path, dict(os.environ), tmp_path)
    deadline = time.monotonic() + 5
    while not pid_file.exists() or not pid_file.read_text().strip():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    child = int(pid_file.read_text())
    runner._stop(process, timeout=0.5)
    assert process.popen.poll() is not None
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(child, signal.SIGKILL)
        pytest.fail("a child process outlived the stop")


def test_waiting_notices_a_process_that_died(tmp_path):
    process = runner._start(
        "crasher", [sys.executable, "-c", "raise SystemExit(3)"], tmp_path, dict(os.environ), tmp_path
    )
    try:
        with pytest.raises(runner.SmokeError, match="crasher exited with code 3"):
            runner._wait_ok("the service", f"http://127.0.0.1:{runner._free_port()}/ready", 30, [process])
    finally:
        runner._stop(process, timeout=1)


def test_waiting_times_out(tmp_path):
    with pytest.raises(runner.SmokeError, match="not ready within"):
        runner._wait_ok("nothing", f"http://127.0.0.1:{runner._free_port()}/ready", 0.5, [])


def test_a_project_without_smoke_py_is_refused(tmp_path):
    with pytest.raises(runner.SmokeError, match="smoke.py"):
        runner.run_smoke(tmp_path, command.load_defaults()["smoke"])


# -- command routing --------------------------------------------------------------


@pytest.fixture
def recorded_smoke(monkeypatch, tmp_path):
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(command, "resolve_ref", lambda url, ref, **kw: ResolvedRef(ref, "tag", SHA, "ls-remote", "t"))
    calls: list[Path] = []

    def fake_run_smoke(project: Path, settings: dict) -> int:
        calls.append(project)
        assert settings == command.load_defaults()["smoke"]
        return 0

    monkeypatch.setattr(runner, "run_smoke", fake_run_smoke)
    return calls


def test_smoke_scaffolds_then_tests(tmp_path, recorded_smoke):
    target = tmp_path / "svc"
    assert cli.main(["scaffold", "svc", "--out", str(target), "--smoke"]) == 0
    assert (target / "scaffold.json").exists() and recorded_smoke == [target]


def test_smoke_tests_an_existing_scaffold_as_it_is(tmp_path, recorded_smoke, capsys):
    target = tmp_path / "svc"
    assert cli.main(["scaffold", "svc", "--out", str(target)]) == 0
    (target / "README.md").write_text("my edits")
    assert cli.main(["scaffold", "svc", "--out", str(target), "--smoke"]) == 0
    assert (target / "README.md").read_text() == "my edits"
    assert "Smoke-testing the existing scaffold" in capsys.readouterr().out and recorded_smoke == [target]


def test_smoke_with_force_rewrites_first(tmp_path, recorded_smoke):
    target = tmp_path / "svc"
    assert cli.main(["scaffold", "svc", "--out", str(target)]) == 0
    (target / "README.md").write_text("my edits")
    assert cli.main(["scaffold", "svc", "--out", str(target), "--smoke", "--force"]) == 0
    assert (target / "README.md").read_text() != "my edits" and recorded_smoke == [target]


def test_smoke_failure_is_the_exit_code(tmp_path, monkeypatch, recorded_smoke):
    monkeypatch.setattr(runner, "run_smoke", lambda project, settings: 1)
    assert cli.main(["scaffold", "svc", "--out", str(tmp_path / "svc"), "--smoke"]) == 1


def test_smoke_errors_are_reported(tmp_path, monkeypatch, recorded_smoke, capsys):
    def broken(project, settings):
        raise runner.SmokeError("engine needs a source checkout")

    monkeypatch.setattr(runner, "run_smoke", broken)
    assert cli.main(["scaffold", "svc", "--out", str(tmp_path / "svc"), "--smoke"]) == command.EXIT_FAILURE
    assert "engine needs a source checkout" in capsys.readouterr().err


def test_smoke_flag_is_parsed():
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    assert parser.parse_args(["svc", "--smoke"]).smoke is True and parser.parse_args(["svc"]).smoke is False


def test_smoke_settings_cover_every_timeout_the_runner_uses():
    settings = command.load_defaults()["smoke"]
    for key in ("ready_timeout_seconds", "stub_ready_timeout_seconds", "job_timeout_seconds", "stop_timeout_seconds"):
        assert settings[key] > 0, key
