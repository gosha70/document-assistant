"""Gateway configuration (spec R4.5).

Schema only: every value comes from ``config/service.yaml``, and an environment variable
``<SECTION>_<KEY>`` (for example ``ENGINE_URL``, ``INGEST_SPOOL_DIR``) overrides the file.
Environment values are parsed as YAML scalars, so ``5``, ``true``, ``null`` and ``[txt, md]``
keep their types. Invalid or missing values stop startup with one clear message.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

CONFIG_PATH_ENV = "RAG_SERVICE_CONFIG"
DEFAULT_CONFIG_PATH = "config/service.yaml"
STDOUT_DESTINATION = "stdout"


class ConfigError(Exception):
    """The gateway configuration is missing or invalid."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EngineSettings(_Section):
    url: str
    token: Optional[str]
    connect_timeout_seconds: float = Field(gt=0)
    timeout_seconds: float = Field(gt=0)
    ready_timeout_seconds: float = Field(gt=0)
    min_contract_version: int = Field(ge=1)

    @field_validator("url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")


class CitationSettings(_Section):
    snippet_chars: int = Field(ge=1)


class IngestSettings(_Section):
    spool_dir: str
    allowed_extensions: list[str] = Field(min_length=1)
    max_request_bytes: int = Field(ge=1)
    max_part_header_bytes: int = Field(ge=1)
    max_field_bytes: int = Field(ge=1)
    max_files_per_job: int = Field(ge=1)
    max_file_bytes: int = Field(ge=1)
    max_job_bytes: int = Field(ge=1)
    upload_idle_seconds: float = Field(gt=0)
    upload_deadline_seconds: float = Field(gt=0)
    max_pending_jobs: int = Field(ge=1)
    retry_after_seconds: int = Field(ge=1)
    workers: int = Field(ge=1)
    engine_timeout_seconds: float = Field(gt=0)
    retention_seconds: float = Field(ge=0)
    max_finished_jobs: int = Field(ge=0)
    shutdown_grace_seconds: float = Field(ge=0)

    @field_validator("allowed_extensions")
    @classmethod
    def _lowercase(cls, value: list[str]) -> list[str]:
        return [ext.lower().lstrip(".") for ext in value]


class AuditSettings(_Section):
    destination: str = Field(min_length=1)
    include_text: bool
    queue_size: int = Field(ge=1)
    max_bytes: int = Field(ge=1)
    backup_count: int = Field(ge=0)
    shutdown_drain_seconds: float = Field(ge=0)
    warn_interval_seconds: float = Field(gt=0)


class LoggingSettings(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class Settings(_Section):
    engine: EngineSettings
    citations: CitationSettings
    ingest: IngestSettings
    audit: AuditSettings
    logging: LoggingSettings


def _is_string_field(section: str, key: str) -> bool:
    """Whether ``section.key`` is a ``str`` (or optional ``str``) field: its env value is taken literally."""
    section_field = Settings.model_fields.get(section)
    model = section_field.annotation if section_field is not None else None
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        return False
    field = cast("type[BaseModel]", model).model_fields.get(key)
    return field is not None and (field.annotation is str or field.annotation == Optional[str])


def _apply_env(data: dict[str, Any], environ: dict[str, str]) -> dict[str, Any]:
    """Overlay ``<SECTION>_<KEY>`` variables. String fields take the value literally (a token such
    as ``s3cr3t #x`` or ``12345`` stays exactly that); other fields are parsed as YAML scalars.
    Errors never echo the value, which may be a secret."""
    merged = {section: dict(values or {}) for section, values in data.items()}
    for section, values in merged.items():
        if not isinstance(values, dict):
            continue
        for key in list(values):
            name = f"{section}_{key}".upper()
            if name not in environ:
                continue
            if _is_string_field(section, key):
                values[key] = environ[name]
                continue
            try:
                values[key] = yaml.safe_load(environ[name])
            except yaml.YAMLError:
                raise ConfigError(f"environment variable {name} is not a valid value for {section}.{key}") from None
    return merged


def load_settings(path: str | os.PathLike[str] | None = None, environ: dict[str, str] | None = None) -> Settings:
    """Load ``path`` (default: ``$RAG_SERVICE_CONFIG`` or ``config/service.yaml``) plus env overrides."""
    environ = dict(os.environ) if environ is None else environ
    config_path = Path(path or environ.get(CONFIG_PATH_ENV) or DEFAULT_CONFIG_PATH)
    try:
        data = yaml.safe_load(config_path.read_text())
    except OSError as e:
        raise ConfigError(f"cannot read gateway config {config_path}: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"gateway config {config_path} is not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ConfigError(f"gateway config {config_path} must be a mapping of sections")
    try:
        return Settings.model_validate(_apply_env(data, environ))
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in e.errors())
        raise ConfigError(f"invalid gateway config ({config_path} and environment): {problems}") from e
