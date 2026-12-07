"""Render the generated project from package data with ``string.Template`` (spec R3.2).

Files under ``project/`` are copied verbatim, except ``*.tmpl`` files, which are rendered
(``${name}`` placeholders) and written without the suffix. ``project/_fragments/<placeholder>/
<value>`` files supply option-dependent blocks: the fragment chosen by the option named in
``defaults.yaml`` (``fragments``) becomes the value of ``${<placeholder>}``. Output is
deterministic for the same inputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from string import Template

from src.cli.scaffold.publish import OutputFile

PROJECT_DIR = Path(__file__).resolve().parent / "project"
TEMPLATE_SUFFIX = ".tmpl"
FRAGMENTS_DIR = "_fragments"
EXECUTABLE_SUFFIX = ".sh"
FILE_MODE = 0o644
EXECUTABLE_MODE = 0o755
_SKIPPED_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
_SKIPPED_SUFFIXES = {".pyc", ".pyo"}
# OS clutter a development checkout may hold; never part of a scaffold.
_SKIPPED_NAMES = {".DS_Store", "Thumbs.db"}


def _fragments(values: Mapping[str, str], selectors: Mapping[str, str]) -> dict[str, str]:
    """``${placeholder}`` → the fragment file chosen by the option ``selectors[placeholder]``."""
    blocks = {}
    for placeholder, option in selectors.items():
        path = PROJECT_DIR / FRAGMENTS_DIR / placeholder / values[option]
        blocks[placeholder] = Template(path.read_text(encoding="utf-8")).substitute(values)
    return blocks


def _project_files() -> list[Path]:
    files = []
    for path in sorted(PROJECT_DIR.rglob("*")):
        rel = path.relative_to(PROJECT_DIR)
        if rel.parts[0] == FRAGMENTS_DIR or _SKIPPED_DIRS.intersection(rel.parts):
            continue
        if path.is_file() and path.suffix not in _SKIPPED_SUFFIXES and path.name not in _SKIPPED_NAMES:
            files.append(path)
    return files


def render_project(values: Mapping[str, str], selectors: Mapping[str, str]) -> dict[str, OutputFile]:
    """The whole generated project as relative POSIX path → file, in a stable order."""
    substitutions = {**values, **_fragments(values, selectors)}
    rendered: dict[str, OutputFile] = {}
    for path in _project_files():
        rel = path.relative_to(PROJECT_DIR).as_posix()
        mode = EXECUTABLE_MODE if rel.endswith(EXECUTABLE_SUFFIX) else FILE_MODE
        if rel.endswith(TEMPLATE_SUFFIX):
            try:
                text = Template(path.read_text(encoding="utf-8")).substitute(substitutions)
            except (KeyError, ValueError) as e:
                raise ValueError(f"cannot render template {rel}: {e!r}") from e
            rendered[rel.removesuffix(TEMPLATE_SUFFIX)] = OutputFile(text.encode("utf-8"), mode)
        else:
            rendered[rel] = OutputFile(path.read_bytes(), mode)
    return rendered
