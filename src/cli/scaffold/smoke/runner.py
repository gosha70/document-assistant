"""`document-assistant scaffold --smoke`: prove a generated project end to end (spec R5.1).

Starts, as processes on free localhost ports: the deterministic stub LLM, the engine
(`uvicorn src.api.main:app`) with the smoke config, and the generated gateway. Then runs the
project's own `smoke.py` against the gateway. Every process runs in its own process group and
is stopped on every exit path, with hard timeouts. All per-run files live under one temporary
directory (passed through ``os.path.realpath``) that is removed afterwards.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess  # nosec B404
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import yaml

SMOKE_DIR = Path(__file__).resolve().parent
STUB_SCRIPT = SMOKE_DIR / "stub_llm.py"
ENGINE_CONFIG = SMOKE_DIR / "engine.yaml"
PROJECT_SMOKE_SCRIPT = "smoke.py"
LOCALHOST = "127.0.0.1"
POLL_SECONDS = 1.0
# Variables that point the engine or gateway at another config file, and the gateway's
# `<SECTION>_<KEY>` overrides (config/service.yaml sections).
INHERITED_CONFIG_VARIABLES = frozenset({"DOT_CONFIG_PATH", "RAG_SERVICE_CONFIG"})
GATEWAY_CONFIG_PREFIXES = ("ENGINE_", "CITATIONS_", "INGEST_", "AUDIT_", "LOGGING_")
HTTP_PROBE_TIMEOUT_SECONDS = 5.0


class SmokeError(Exception):
    """The smoke run could not complete; the message says why."""


@dataclass
class _Process:
    name: str
    popen: subprocess.Popen[bytes]
    log_path: Path
    log_file: IO[bytes]


def engine_root() -> Path:
    """The source tree the engine runs from: it needs config/ and prompts/ beside src/."""
    import src

    root = Path(src.__file__).resolve().parent.parent
    if not (root / "config" / "defaults.yaml").is_file() or not (root / "prompts").is_dir():
        raise SmokeError(
            f"--smoke runs the engine from a document-assistant source checkout, but {root} has no "
            "config/defaults.yaml or prompts/ (a wheel install does not ship them)"
        )
    return root


def clean_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The caller's environment without anything that would reconfigure the engine or the
    gateway: the smoke run must not depend on the shell it is started from."""
    return {
        key: value
        for key, value in environ.items()
        if key not in INHERITED_CONFIG_VARIABLES and not key.startswith(GATEWAY_CONFIG_PREFIXES)
    }


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind((LOCALHOST, 0))
        return int(probe.getsockname()[1])


def _say(message: str) -> None:
    print(f"smoke: {message}", flush=True)


def _start(name: str, argv: Sequence[str], cwd: Path, env: dict[str, str], logs: Path) -> _Process:
    log_path = logs / f"{name}.log"
    log_file = open(log_path, "wb")  # noqa: SIM115 - closed in _stop
    # Fixed argv from this module, no shell.
    popen = subprocess.Popen(  # nosec B603
        list(argv), cwd=cwd, env=env, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
    )
    return _Process(name, popen, log_path, log_file)


def _stop(process: _Process, timeout: float) -> None:
    if process.popen.poll() is None:
        try:
            os.killpg(process.popen.pid, signal.SIGTERM)
            process.popen.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.popen.pid, signal.SIGKILL)
            process.popen.wait()
        except ProcessLookupError:
            pass
    process.log_file.close()


def _http_ok(url: str) -> bool:
    try:
        # The URL is built by this module and always points at localhost.
        with urllib.request.urlopen(url, timeout=HTTP_PROBE_TIMEOUT_SECONDS) as response:  # nosec B310
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _wait_ok(name: str, url: str, timeout: float, processes: list[_Process]) -> float:
    started = time.monotonic()
    while not _http_ok(url):
        for process in processes:
            code = process.popen.poll()
            if code is not None:
                raise SmokeError(f"{process.name} exited with code {code} while waiting for {name}")
        if time.monotonic() - started > timeout:
            raise SmokeError(f"{name} was not ready within {timeout:g}s ({url})")
        time.sleep(POLL_SECONDS)
    return time.monotonic() - started


def _tail(path: Path, lines: int) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(no log)"
    return "\n".join(text.splitlines()[-lines:])


def _engine_config(base: Path, stub_port: int) -> Path:
    config: dict[str, Any] = yaml.safe_load(ENGINE_CONFIG.read_text(encoding="utf-8"))
    config["llm"]["base_url"] = f"http://{LOCALHOST}:{stub_port}/v1"
    config["vectorstore"]["persist_directory"] = str(base / "chroma")
    config["feedback"]["db_path"] = str(base / "feedback" / "feedback.sqlite3")
    path = base / "engine.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def run_smoke(project: Path, settings: dict[str, Any]) -> int:
    """Smoke-test the generated project at ``project``; returns 0 on success, 1 on failure."""
    project = project.resolve()
    if not (project / PROJECT_SMOKE_SCRIPT).is_file():
        raise SmokeError(f"{project} has no {PROJECT_SMOKE_SCRIPT}; is it a scaffolded project?")
    root = engine_root()
    base = Path(os.path.realpath(tempfile.mkdtemp(prefix="scaffold-smoke-")))
    logs = base / "logs"
    logs.mkdir()
    processes: list[_Process] = []
    passed = False
    try:
        env = clean_env(os.environ)
        # Each port is probed right before its process binds it, to keep the window in which
        # another program could take it as small as possible.
        stub_port = _free_port()
        processes.append(
            _start("stub-llm", [sys.executable, str(STUB_SCRIPT), "--port", str(stub_port)], base, env, logs)
        )
        _wait_ok(
            "the stub LLM", f"http://{LOCALHOST}:{stub_port}/health", settings["stub_ready_timeout_seconds"], processes
        )
        _say(f"stub LLM on port {stub_port}")

        engine_env = {**env, "DOT_CONFIG_PATH": str(_engine_config(base, stub_port))}
        uvicorn = [sys.executable, "-m", "uvicorn"]
        engine_port = _free_port()
        processes.append(
            _start(
                "engine",
                [*uvicorn, "src.api.main:app", "--host", LOCALHOST, "--port", str(engine_port)],
                root,
                engine_env,
                logs,
            )
        )
        waited = _wait_ok(
            "the engine", f"http://{LOCALHOST}:{engine_port}/ready", settings["ready_timeout_seconds"], processes
        )
        _say(f"engine ready on port {engine_port} after {waited:.0f}s")

        gateway_env = {
            **env,
            "ENGINE_URL": f"http://{LOCALHOST}:{engine_port}",
            "INGEST_SPOOL_DIR": str(base / "spool"),
            "AUDIT_DESTINATION": str(base / "audit.log"),
        }
        gateway_port = _free_port()
        processes.append(
            _start(
                "gateway",
                [*uvicorn, "rag_service.main:app", "--host", LOCALHOST, "--port", str(gateway_port)],
                project,
                gateway_env,
                logs,
            )
        )
        gateway_url = f"http://{LOCALHOST}:{gateway_port}"
        waited = _wait_ok("the gateway", f"{gateway_url}/ready", settings["ready_timeout_seconds"], processes)
        _say(f"gateway ready on port {gateway_port} after {waited:.0f}s")

        budget = settings["ready_timeout_seconds"] + settings["job_timeout_seconds"]
        # The check gets this run's timeouts, so its own limits and this budget agree.
        check_env = {
            **env,
            "SMOKE_READY_TIMEOUT_SECONDS": str(settings["ready_timeout_seconds"]),
            "SMOKE_JOB_TIMEOUT_SECONDS": str(settings["job_timeout_seconds"]),
            # The smoke engine captures queries, so the answer must be rateable (issue #152).
            "SMOKE_REQUIRE_FEEDBACK": "1",
        }
        # Runs the generated project's own check: plain Python, fixed argv.
        check = subprocess.run(  # nosec B603
            [sys.executable, str(project / PROJECT_SMOKE_SCRIPT), gateway_url],
            cwd=project,
            env=check_env,
            capture_output=True,
            text=True,
            timeout=budget,
        )
        for line in (check.stdout + check.stderr).strip().splitlines():
            print(line, flush=True)
        passed = check.returncode == 0
    except subprocess.TimeoutExpired as e:
        _say(f"FAILED: the smoke check did not finish within {e.timeout:g}s")
    except SmokeError as e:
        _say(f"FAILED: {e}")
    finally:
        for process in reversed(processes):
            _stop(process, settings["stop_timeout_seconds"])
        if not passed:
            for process in processes:
                print(f"--- last lines of {process.name} log ---", file=sys.stderr)
                print(_tail(process.log_path, settings["log_tail_lines"]), file=sys.stderr)
        shutil.rmtree(base, ignore_errors=True)
    _say("passed" if passed else "failed")
    return 0 if passed else 1
