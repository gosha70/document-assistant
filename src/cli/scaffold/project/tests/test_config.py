"""Gateway configuration: schema-only models, env overrides, fail-fast errors (spec R4.5)."""

from __future__ import annotations

import pytest

from rag_service.config import ConfigError, load_settings
from tests.conftest import CONFIG_FILE


def test_shipped_config_loads():
    settings = load_settings(CONFIG_FILE, environ={})
    assert settings.engine.url == "http://engine:8000"
    assert settings.audit.destination == "stdout" and settings.audit.include_text is False


def test_env_overrides_keep_their_types():
    settings = load_settings(
        CONFIG_FILE,
        environ={
            "ENGINE_URL": "https://engine.example/",
            "INGEST_WORKERS": "3",
            "AUDIT_INCLUDE_TEXT": "true",
            "ENGINE_TOKEN": "",
            "INGEST_ALLOWED_EXTENSIONS": "[TXT, .md]",
        },
    )
    assert settings.engine.url == "https://engine.example"
    assert settings.ingest.workers == 3 and settings.audit.include_text is True
    assert settings.engine.token == ""  # empty: no Authorization header is sent
    assert settings.ingest.allowed_extensions == ["txt", "md"]


def test_config_path_from_environment(tmp_path):
    custom = tmp_path / "service.yaml"
    custom.write_text(CONFIG_FILE.read_text().replace("snippet_chars: 300", "snippet_chars: 42"))
    assert load_settings(environ={"RAG_SERVICE_CONFIG": str(custom)}).citations.snippet_chars == 42


@pytest.mark.parametrize(
    "environ, fragment",
    [
        ({"ENGINE_URL": "engine:8000"}, "engine.url"),
        ({"INGEST_WORKERS": "0"}, "ingest.workers"),
        ({"INGEST_MAX_FILE_BYTES": "lots"}, "ingest.max_file_bytes"),
        ({"LOGGING_LEVEL": "LOUD"}, "logging.level"),
        ({"ENGINE_TIMEOUT_SECONDS": "-1"}, "engine.timeout_seconds"),
    ],
)
def test_invalid_values_fail_with_the_field_name(environ, fragment):
    with pytest.raises(ConfigError) as exc:
        load_settings(CONFIG_FILE, environ=environ)
    assert fragment in str(exc.value)


def test_missing_keys_and_unknown_keys_fail(tmp_path):
    missing = tmp_path / "missing.yaml"
    missing.write_text(CONFIG_FILE.read_text().replace("  snippet_chars: 300\n", ""))
    with pytest.raises(ConfigError, match="citations.snippet_chars"):
        load_settings(missing, environ={})
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(CONFIG_FILE.read_text() + "\nextra_section:\n  x: 1\n")
    with pytest.raises(ConfigError, match="extra_section"):
        load_settings(unknown, environ={})


def test_unreadable_and_invalid_files(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        load_settings(tmp_path / "absent.yaml", environ={})
    bad = tmp_path / "bad.yaml"
    bad.write_text("engine: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_settings(bad, environ={})
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just a string")
    with pytest.raises(ConfigError, match="mapping"):
        load_settings(scalar, environ={})


@pytest.mark.parametrize("token", ["s3cr3t #x", "12345", "*abc", "null", "true", "[a, b]", "x: y"])
def test_string_values_are_taken_literally(token):
    assert load_settings(CONFIG_FILE, environ={"ENGINE_TOKEN": token}).engine.token == token


def test_unparseable_typed_values_never_echo_the_value():
    with pytest.raises(ConfigError) as exc:
        load_settings(CONFIG_FILE, environ={"INGEST_WORKERS": "*secret-looking"})
    assert "INGEST_WORKERS" in str(exc.value) and "secret-looking" not in str(exc.value)
