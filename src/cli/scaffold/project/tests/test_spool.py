"""Spool directory ownership, adoption, validation and cleanup (spec R4.12, SC13)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from rag_service import spool as spool_module
from rag_service.spool import MARKER_CONTENT, MARKER_NAME, SpoolError, prepare_spool

HEX = "0123456789abcdef" * 2


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def test_missing_directory_is_created_with_marker(tmp_path):
    spool = prepare_spool(str(tmp_path / "spool"))
    assert mode(spool) == 0o700
    marker = spool / MARKER_NAME
    assert marker.read_bytes() == MARKER_CONTENT and mode(marker) == 0o600


def test_empty_directory_is_adopted(tmp_path):
    target = tmp_path / "spool"
    target.mkdir(mode=0o755)
    spool = prepare_spool(str(target))
    assert mode(spool) == 0o700 and (spool / MARKER_NAME).read_bytes() == MARKER_CONTENT


def test_adoption_refused_if_the_directory_gains_an_entry(tmp_path, monkeypatch):
    target = tmp_path / "spool"
    target.mkdir()
    real_create = spool_module._create_marker

    def create_and_race(directory):
        real_create(directory)
        (directory / "intruder").write_text("x")

    monkeypatch.setattr(spool_module, "_create_marker", create_and_race)
    with pytest.raises(SpoolError, match="gained other entries"):
        prepare_spool(str(target))
    assert not (target / MARKER_NAME).exists() and (target / "intruder").exists()


def test_adoption_refused_if_the_marker_appears_meanwhile(tmp_path, monkeypatch):
    target = tmp_path / "spool"
    target.mkdir()

    def raced(directory):
        raise FileExistsError(directory / MARKER_NAME)

    monkeypatch.setattr(spool_module, "_create_marker", raced)
    with pytest.raises(SpoolError, match="appeared"):
        prepare_spool(str(target))


def test_startup_cleanup_removes_only_service_directories(tmp_path):
    spool = prepare_spool(str(tmp_path / "spool"))
    (spool / f"admission-{HEX}").mkdir()
    (spool / f"admission-{HEX}" / "file-0").write_text("partial upload")
    (spool / f"job-{HEX}").mkdir()
    (spool / "notes.txt").write_text("keep me")
    (spool / "job-not-hex").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious").write_text("keep")
    os.symlink(outside, spool / f"job-{'f' * 32}")  # a symlink with a service-like name
    prepare_spool(str(spool))
    remaining = sorted(os.listdir(spool))
    assert remaining == sorted([MARKER_NAME, "notes.txt", "job-not-hex", f"job-{'f' * 32}"])
    assert (outside / "precious").read_text() == "keep"


def test_unmarked_non_empty_directory_is_refused(tmp_path):
    target = tmp_path / "spool"
    target.mkdir()
    (target / "data.bin").write_text("someone else's")
    with pytest.raises(SpoolError, match="not empty"):
        prepare_spool(str(target))
    assert (target / "data.bin").exists()


def test_final_component_symlink_is_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    os.symlink(real, link)
    with pytest.raises(SpoolError, match="symlink"):
        prepare_spool(str(link))


def test_symlinked_parent_is_accepted(tmp_path):
    real_parent = tmp_path / "real-parent"
    real_parent.mkdir()
    os.symlink(real_parent, tmp_path / "linked-parent")
    spool = prepare_spool(str(tmp_path / "linked-parent" / "spool"))
    assert spool == (real_parent / "spool").resolve()
    assert (real_parent / "spool" / MARKER_NAME).exists()


@pytest.mark.parametrize("which", ["root", "home", "tmp", "cwd", "cwd_parent"])
def test_dangerous_locations_are_refused(tmp_path, monkeypatch, which):
    import tempfile

    work = tmp_path / "work" / "dir"
    work.mkdir(parents=True)
    monkeypatch.chdir(work)
    target = {
        "root": "/",
        "home": str(Path.home()),
        "tmp": tempfile.gettempdir(),
        "cwd": str(work),
        "cwd_parent": str(work.parent),
    }[which]
    with pytest.raises(SpoolError):
        prepare_spool(target)


def test_parent_writable_by_others_is_refused(tmp_path):
    parent = tmp_path / "shared"
    parent.mkdir()
    os.chmod(parent, 0o777)
    with pytest.raises(SpoolError, match="writable by other users"):
        prepare_spool(str(parent / "spool"))
    os.chmod(parent, 0o1777)  # sticky: allowed
    assert prepare_spool(str(parent / "spool")).exists()


def _marked(tmp_path: Path) -> Path:
    return prepare_spool(str(tmp_path / "spool"))


def test_symlinked_marker_is_refused(tmp_path):
    spool = _marked(tmp_path)
    (spool / MARKER_NAME).unlink()
    elsewhere = tmp_path / "fake-marker"
    elsewhere.write_bytes(MARKER_CONTENT)
    os.symlink(elsewhere, spool / MARKER_NAME)
    with pytest.raises(SpoolError, match="not a regular file"):
        prepare_spool(str(spool))


@pytest.mark.parametrize("content", [b"rag-service-spool v2\n", b"garbage", b"rag-service-spool v1"])
def test_malformed_or_unknown_marker_is_refused(tmp_path, content):
    spool = _marked(tmp_path)
    (spool / f"job-{HEX}").mkdir()
    (spool / MARKER_NAME).write_bytes(content)
    with pytest.raises(SpoolError, match="malformed or has an unknown version"):
        prepare_spool(str(spool))
    assert (spool / f"job-{HEX}").exists()  # no cleanup ran


def test_wrong_marker_mode_is_refused(tmp_path):
    spool = _marked(tmp_path)
    os.chmod(spool / MARKER_NAME, 0o644)
    with pytest.raises(SpoolError, match="mode"):
        prepare_spool(str(spool))


def test_group_or_world_writable_spool_is_refused(tmp_path):
    spool = _marked(tmp_path)
    os.chmod(spool, 0o770)
    with pytest.raises(SpoolError, match="writable"):
        prepare_spool(str(spool))
    os.chmod(spool, 0o750)  # other modes are fine
    assert prepare_spool(str(spool)) == spool


def test_foreign_owner_is_refused(tmp_path, monkeypatch):
    spool = _marked(tmp_path)
    other_uid = os.geteuid() + 4242
    monkeypatch.setattr(spool_module.os, "geteuid", lambda: other_uid)
    with pytest.raises(SpoolError, match="another user"):
        prepare_spool(str(spool))


def test_missing_parent_is_refused(tmp_path):
    with pytest.raises(SpoolError, match="parent"):
        prepare_spool(str(tmp_path / "no" / "such" / "spool"))


def test_a_regular_file_is_refused(tmp_path):
    target = tmp_path / "spool"
    target.write_text("not a directory")
    with pytest.raises(SpoolError, match="not a real directory"):
        prepare_spool(str(target))
