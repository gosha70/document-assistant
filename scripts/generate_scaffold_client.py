"""Regenerate the scaffold's committed ``openapi.json`` and ``client/`` (spec R3.3, R3.4).

Development-time only: ``document-assistant scaffold`` copies the committed files and never
runs a generator. ``tests/test_scaffold_generated.py`` runs ``build()`` into a temporary
directory and fails if the result differs from the committed package data.

Usage: poetry run python scripts/generate_scaffold_client.py
"""

from __future__ import annotations

import json
import os
import shutil

# Runs the pinned generator with an argument list, never through a shell.
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path
from string import Template

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT_DIR = REPO_ROOT / "src" / "cli" / "scaffold" / "project"
DEFAULTS = REPO_ROOT / "src" / "cli" / "scaffold" / "defaults.yaml"
OPENAPI_FILE = "openapi.json"
CLIENT_DIR = "client"
GENERATOR_CONFIG = "openapi-python-client.yaml"
GENERATOR_META = "poetry"
RUFF_CACHE = ".ruff_cache"
SERVICE_CONFIG_TEMPLATE = Path("config") / "service.yaml.tmpl"
# Rendering values for exporting the schema; the API does not depend on them (spec R3.2).
EXPORT_NAME = "rag-service"


def export_openapi() -> str:
    """The gateway's OpenAPI document as committed (sorted keys, trailing newline)."""
    min_version = yaml.safe_load(DEFAULTS.read_text(encoding="utf-8"))["engine"]["min_contract_version"]
    config_text = Template((PROJECT_DIR / SERVICE_CONFIG_TEMPLATE).read_text(encoding="utf-8")).substitute(
        name=EXPORT_NAME, min_contract_version=min_version
    )
    sys.path.insert(0, str(PROJECT_DIR))
    try:
        from rag_service.app import create_app
        from rag_service.config import load_settings

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as config:
            config.write(config_text)
        try:
            settings = load_settings(config.name, environ={})
        finally:
            Path(config.name).unlink()
        return json.dumps(create_app(settings).openapi(), indent=2, sort_keys=True) + "\n"
    finally:
        sys.path.remove(str(PROJECT_DIR))


def generate_client(openapi_path: Path, output: Path) -> None:
    """Run the pinned generator with the shipped config.

    The generator formats its output with the ``ruff`` it finds on PATH, so this environment's
    bin directory goes first: the locked ruff then formats the client, wherever this runs.
    """
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
    # Fixed argv; the generator comes from the dev dependencies.
    subprocess.run(  # nosec B603
        [
            sys.executable,
            "-m",
            "openapi_python_client",
            "generate",
            "--path",
            str(openapi_path),
            "--config",
            str(PROJECT_DIR / GENERATOR_CONFIG),
            "--meta",
            GENERATOR_META,
            "--output-path",
            str(output),
            "--overwrite",
            "--fail-on-warning",
        ],
        check=True,
        cwd=output.parent,
        env=env,
    )


def build(destination: Path) -> None:
    """Write ``openapi.json`` and ``client/`` into ``destination``."""
    destination.mkdir(parents=True, exist_ok=True)
    openapi_path = destination / OPENAPI_FILE
    openapi_path.write_text(export_openapi(), encoding="utf-8")
    generate_client(openapi_path, destination / CLIENT_DIR)
    # The generator's ruff post-hooks leave a cache behind; it is not part of the client.
    shutil.rmtree(destination / CLIENT_DIR / RUFF_CACHE, ignore_errors=True)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        built = Path(tmp)
        build(built)
        shutil.copyfile(built / OPENAPI_FILE, PROJECT_DIR / OPENAPI_FILE)
        if (PROJECT_DIR / CLIENT_DIR).exists():
            shutil.rmtree(PROJECT_DIR / CLIENT_DIR)
        shutil.copytree(built / CLIENT_DIR, PROJECT_DIR / CLIENT_DIR)
    print(f"Regenerated {PROJECT_DIR / OPENAPI_FILE} and {PROJECT_DIR / CLIENT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
