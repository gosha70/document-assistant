"""Spool directory ownership and cleanup (spec R4.12).

Only a valid ownership marker authorises the gateway to delete anything in the spool
directory, and then only ``admission-<32 hex>`` / ``job-<32 hex>`` real directories.
Startup refuses (and deletes nothing) on any doubt.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

MARKER_NAME = ".rag-service-spool"
MARKER_CONTENT = b"rag-service-spool v1\n"
DIR_MODE = 0o700
MARKER_MODE = 0o600
ADMISSION_PREFIX = "admission-"
JOB_PREFIX = "job-"
SERVICE_ENTRY_RE = re.compile(r"^(admission|job)-[0-9a-f]{32}$")
_NOT_WRITABLE_BY_OTHERS = stat.S_IWGRP | stat.S_IWOTH
_ROOT_UID = 0


class SpoolError(Exception):
    """The spool directory is unsafe to use; startup must stop."""


def _refuse(path: Path | str, reason: str) -> SpoolError:
    return SpoolError(f"refusing ingest.spool_dir {path}: {reason}")


def _dangerous(resolved: Path) -> list[Path]:
    """Resolved locations the spool may never be: /, home, the temp dir, cwd and its parents."""
    cwd = Path(os.getcwd()).resolve()
    return [Path("/").resolve(), Path.home().resolve(), Path(tempfile.gettempdir()).resolve(), cwd, *cwd.parents]


def _check_parents(resolved: Path, uid: int) -> None:
    """Every resolved parent is owned by root or us and not writable by others unless sticky."""
    for parent in resolved.parents:
        st = os.lstat(parent)
        if st.st_uid not in (_ROOT_UID, uid):
            raise _refuse(resolved, f"parent {parent} is owned by another user")
        if st.st_mode & _NOT_WRITABLE_BY_OTHERS and not st.st_mode & stat.S_ISVTX:
            raise _refuse(resolved, f"parent {parent} is writable by other users and not sticky")


def _create_marker(directory: Path) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(directory / MARKER_NAME, flags, MARKER_MODE)
    try:
        os.fchmod(fd, MARKER_MODE)
        os.write(fd, MARKER_CONTENT)
    finally:
        os.close(fd)


def _validate(directory: Path, uid: int) -> None:
    st = os.lstat(directory)
    if not stat.S_ISDIR(st.st_mode):
        raise _refuse(directory, "not a real directory")
    if st.st_uid != uid:
        raise _refuse(directory, "owned by another user")
    if st.st_mode & _NOT_WRITABLE_BY_OTHERS:
        raise _refuse(directory, "group- or world-writable")
    marker = directory / MARKER_NAME
    try:
        mst = os.lstat(marker)
    except FileNotFoundError as e:
        raise _refuse(directory, f"ownership marker {MARKER_NAME} is missing") from e
    if not stat.S_ISREG(mst.st_mode):
        raise _refuse(directory, "ownership marker is not a regular file")
    if mst.st_uid != uid:
        raise _refuse(directory, "ownership marker is owned by another user")
    if stat.S_IMODE(mst.st_mode) != MARKER_MODE:
        raise _refuse(directory, f"ownership marker mode is {oct(stat.S_IMODE(mst.st_mode))}, not 0o600")
    fd = os.open(marker, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        content = os.read(fd, len(MARKER_CONTENT) + 1)
    finally:
        os.close(fd)
    if content != MARKER_CONTENT:
        raise _refuse(directory, "ownership marker is malformed or has an unknown version")


def _adopt(directory: Path, uid: int) -> None:
    if os.lstat(directory).st_uid != uid:
        raise _refuse(directory, "an empty directory owned by another user cannot be adopted")
    try:
        _create_marker(directory)
    except FileExistsError as e:
        raise _refuse(directory, "the ownership marker appeared while adopting the directory") from e
    os.chmod(directory, DIR_MODE)
    if set(os.listdir(directory)) != {MARKER_NAME}:
        (directory / MARKER_NAME).unlink()
        raise _refuse(directory, "the directory gained other entries while it was being adopted")


def _cleanup(directory: Path) -> None:
    for name in sorted(os.listdir(directory)):
        if name == MARKER_NAME:
            continue
        path = directory / name
        if SERVICE_ENTRY_RE.fullmatch(name) and stat.S_ISDIR(os.lstat(path).st_mode):
            shutil.rmtree(path)
        else:
            logger.warning("leaving unrecognised spool entry untouched", extra={"entry": name})


def prepare_spool(configured: str) -> Path:
    """Validate (creating or adopting when allowed) the spool directory, clean leftovers, return its resolved path."""
    uid = os.geteuid()
    configured_path = Path(configured)
    if configured_path.is_symlink():
        raise _refuse(configured, "the path itself is a symlink")
    resolved = Path(os.path.realpath(configured_path))
    if resolved in _dangerous(resolved):
        raise _refuse(
            resolved, "it is /, the home directory, the temp directory, or the working directory or one of its parents"
        )
    if not resolved.parent.is_dir():
        raise _refuse(resolved, f"its parent {resolved.parent} does not exist")
    _check_parents(resolved, uid)

    if not os.path.lexists(resolved):
        os.mkdir(resolved, DIR_MODE)
        os.chmod(resolved, DIR_MODE)
        _create_marker(resolved)
    elif not stat.S_ISDIR(os.lstat(resolved).st_mode):
        raise _refuse(resolved, "not a real directory")
    elif MARKER_NAME not in os.listdir(resolved):
        if os.listdir(resolved):
            raise _refuse(resolved, f"it is not empty and has no ownership marker {MARKER_NAME}")
        _adopt(resolved, uid)

    _validate(resolved, uid)
    _cleanup(resolved)
    return resolved


def new_entry(spool: Path, prefix: str) -> Path:
    """Create ``<spool>/<prefix><32 hex>`` (mode 0700) and return it."""
    path = spool / f"{prefix}{os.urandom(16).hex()}"
    os.mkdir(path, DIR_MODE)
    return path
