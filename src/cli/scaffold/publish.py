"""Transactional publication of a rendered scaffold into its target directory (spec R3.1).

1. Validate every path before touching the disk (symlinks, containment, dangerous targets).
2. Write all files into ``<target>/.scaffold-staging-<random>`` (mode 0700), recording every
   directory this run creates, in order.
3. Publish file by file: back up an existing file into the staging area, then ``os.replace``
   the staged file into place.
4. On any exception or ``KeyboardInterrupt``, roll back: restore backups, remove created
   files, the staging directory and the created directories (reverse order).

Atomicity across a killed process or power loss is out of scope; a leftover staging
directory makes the next run stop before writing.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

STAGING_PREFIX = ".scaffold-staging-"
_NEW = "new"
_BACKUP = "backup"
# Indirection so tests can inject a failure midway through publication.
_os_replace = os.replace


class PublishError(Exception):
    """The scaffold cannot be written to the target; nothing was changed."""


@dataclass(frozen=True)
class OutputFile:
    content: bytes
    mode: int


@dataclass
class PublishReport:
    created: list[str] = field(default_factory=list)
    overwritten: list[str] = field(default_factory=list)
    not_managed: list[str] = field(default_factory=list)


def _repo_root(start: Path) -> Path | None:
    """The git work tree containing ``start`` (nearest ancestor holding ``.git``)."""
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _check_relpath(rel: str) -> None:
    path = PurePosixPath(rel)
    if path.is_absolute() or not path.parts or ".." in path.parts or "." in path.parts or str(path) != rel:
        raise PublishError(f"invalid manifest path {rel!r}")


def _check_target(target: Path, force: bool) -> None:
    resolved = target.resolve()
    dangerous = {Path("/").resolve(), Path.home().resolve()}
    repo = _repo_root(Path.cwd().resolve())
    if repo is not None:
        dangerous.add(repo)
    if resolved in dangerous:
        raise PublishError(
            f"refusing to scaffold into {resolved}: it is /, your home directory or the current git repository root"
        )
    if target.is_symlink():
        raise PublishError(f"refusing to write through symlink {target}")
    if target.exists() and not target.is_dir():
        raise PublishError(f"{target} exists and is not a directory")
    if target.is_dir():
        leftovers = sorted(p.name for p in target.iterdir() if p.name.startswith(STAGING_PREFIX))
        if leftovers:
            raise PublishError(
                f"{target / leftovers[0]} is left over from an interrupted scaffold run. Its 'backup' "
                "directory holds the files that run had replaced: restore them to their places if you "
                "need them, then delete the staging directory and run scaffold again."
            )
        if not force and any(target.iterdir()):
            raise PublishError(f"{target} exists and is not empty; pass --force to write the scaffold's files into it")


def _check_paths(target: Path, files: dict[str, OutputFile]) -> None:
    root = target.resolve()
    for rel in files:
        _check_relpath(rel)
        current = target
        parts = PurePosixPath(rel).parts
        for index, part in enumerate(parts):
            current = current / part
            if current.is_symlink():
                raise PublishError(f"refusing to write through symlink {current}")
            last = index == len(parts) - 1
            if current.exists() and (current.is_dir() if last else not current.is_dir()):
                kind = "a directory" if last else "a file"
                raise PublishError(f"{current} is {kind}; the scaffold needs it the other way round")
        if not os.path.realpath(target / rel).startswith(str(root) + os.sep):
            raise PublishError(f"{rel} resolves outside {target}")


def _not_managed(target: Path, files: dict[str, OutputFile]) -> list[str]:
    if not target.is_dir():
        return []
    managed = set(files)
    found = []
    for path in sorted(target.rglob("*")):
        rel = path.relative_to(target).as_posix()
        if path.is_file() and not path.is_symlink() and rel not in managed:
            found.append(rel)
    return found


def _make_dirs(path: Path, created: list[Path]) -> None:
    """Create ``path`` and missing ancestors, recording each directory created, in order."""
    missing = []
    current = path
    while not current.exists():
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        created.append(directory)  # recorded first: an interrupt right after mkdir is still rolled back
        directory.mkdir()


def publish(target: Path, files: dict[str, OutputFile], *, force: bool) -> PublishReport:
    """Write ``files`` (relative POSIX path → content) into ``target`` transactionally."""
    _check_target(target, force)
    _check_paths(target, files)
    report = PublishReport(not_managed=_not_managed(target, files))

    created_dirs: list[Path] = []
    staging: Path | None = None
    backed_up: list[str] = []
    placed: list[str] = []
    try:
        _make_dirs(target, created_dirs)
        staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=target))
        for rel, out in files.items():
            staged = staging / _NEW / rel
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(out.content)
            os.chmod(staged, out.mode)

        # Each move is recorded *before* it happens, and rollback checks what actually moved,
        # so an interrupt between a move and its bookkeeping can never lose a file.
        for rel in sorted(files):
            dest = target / rel
            _make_dirs(dest.parent, created_dirs)
            if dest.exists():
                backup = staging / _BACKUP / rel
                backup.parent.mkdir(parents=True, exist_ok=True)
                backed_up.append(rel)
                _os_replace(dest, backup)
            placed.append(rel)
            _os_replace(staging / _NEW / rel, dest)
    except BaseException:
        _rollback(target, staging, placed, backed_up, created_dirs)
        raise

    # Commit point: every file is in place. Never roll back from here on; a cleanup that is
    # interrupted leaves a staging directory, which the next run refuses with instructions.
    assert staging is not None
    try:
        shutil.rmtree(staging)
    except BaseException as e:
        raise PublishError(
            f"the scaffold was written, but its staging directory {staging} could not be removed ({type(e).__name__}); "
            "delete it before running scaffold again"
        ) from e

    backed = set(backed_up)
    report.overwritten = [rel for rel in placed if rel in backed]
    report.created = [rel for rel in placed if rel not in backed]
    return report


def _rollback(
    target: Path, staging: Path | None, placed: list[str], backed_up: list[str], created_dirs: list[Path]
) -> None:
    if staging is not None and staging.exists():
        for rel in reversed(placed):
            # Placed only if the staged copy is gone (moved into the target).
            if not (staging / _NEW / rel).exists() and os.path.lexists(target / rel):
                (target / rel).unlink()
        for rel in reversed(backed_up):
            backup = staging / _BACKUP / rel
            if backup.exists():
                os.replace(backup, target / rel)
        shutil.rmtree(staging)
    for directory in reversed(created_dirs):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
