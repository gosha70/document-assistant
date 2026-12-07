"""Transactional publication of a scaffold (spec R3.1; SC10, SC17)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from src.cli.scaffold import publish as publish_module
from src.cli.scaffold.publish import STAGING_PREFIX, OutputFile, PublishError, publish

FILES = {
    "README.md": OutputFile(b"# readme\n", 0o644),
    "config/service.yaml": OutputFile(b"a: 1\n", 0o644),
    "examples/curl.sh": OutputFile(b"#!/bin/sh\n", 0o755),
    "deep/nested/dir/file.txt": OutputFile(b"x", 0o644),
}


def snapshot(root: Path) -> dict[str, tuple[str, bytes, int]]:
    """Every entry under root: kind, content (files) and mode."""
    entries: dict[str, tuple[str, bytes, int]] = {}
    if not root.exists():
        return entries
    for path in sorted(root.rglob("*")):
        st = os.lstat(path)
        rel = path.relative_to(root).as_posix()
        if stat.S_ISLNK(st.st_mode):
            entries[rel] = ("link", os.readlink(path).encode(), 0)
        elif stat.S_ISDIR(st.st_mode):
            entries[rel] = ("dir", b"", stat.S_IMODE(st.st_mode))
        else:
            entries[rel] = ("file", path.read_bytes(), stat.S_IMODE(st.st_mode))
    return entries


@pytest.fixture(autouse=True)
def outside_any_repo(tmp_path, monkeypatch):
    """Run from a directory that is not a git work tree, with a fake home."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()


def test_fresh_target(tmp_path):
    target = tmp_path / "svc"
    report = publish(target, FILES, force=False)
    assert sorted(report.created) == sorted(FILES) and report.overwritten == [] and report.not_managed == []
    for rel, out in FILES.items():
        assert (target / rel).read_bytes() == out.content
        assert stat.S_IMODE((target / rel).stat().st_mode) == out.mode
    assert not [p for p in target.iterdir() if p.name.startswith(STAGING_PREFIX)]


def test_empty_existing_target_needs_no_force(tmp_path):
    target = tmp_path / "svc"
    target.mkdir()
    assert sorted(publish(target, FILES, force=False).created) == sorted(FILES)


def test_non_empty_target_needs_force(tmp_path):
    target = tmp_path / "svc"
    target.mkdir()
    (target / "mine.txt").write_text("keep")
    before = snapshot(target)
    with pytest.raises(PublishError, match="not empty"):
        publish(target, FILES, force=False)
    assert snapshot(target) == before


def test_force_writes_only_manifest_files_and_reports(tmp_path):
    target = tmp_path / "svc"
    (target / "config").mkdir(parents=True)
    (target / "README.md").write_text("old readme")
    (target / "config" / "local.yaml").write_text("mine")
    (target / "notes.txt").write_text("mine too")
    report = publish(target, FILES, force=True)
    assert report.overwritten == ["README.md"]
    assert sorted(report.created) == sorted(set(FILES) - {"README.md"})
    assert report.not_managed == ["config/local.yaml", "notes.txt"]
    assert (target / "README.md").read_bytes() == FILES["README.md"].content
    assert (target / "notes.txt").read_text() == "mine too" and (target / "config" / "local.yaml").read_text() == "mine"


@pytest.mark.parametrize("which", ["root", "home", "repo"])
def test_dangerous_targets_are_refused(tmp_path, monkeypatch, which):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "sub").mkdir()
    monkeypatch.chdir(repo / "sub")
    target = {"root": Path("/"), "home": Path(os.environ["HOME"]), "repo": repo}[which]
    with pytest.raises(PublishError, match="refusing to scaffold"):
        publish(target, FILES, force=True)


def test_symlinked_target_is_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    os.symlink(real, tmp_path / "link")
    with pytest.raises(PublishError, match="symlink"):
        publish(tmp_path / "link", FILES, force=True)
    assert list(real.iterdir()) == []


def test_symlink_inside_the_target_is_refused(tmp_path):
    target = tmp_path / "svc"
    target.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, target / "config")
    before_target, before_outside = snapshot(target), snapshot(outside)
    with pytest.raises(PublishError, match="symlink"):
        publish(target, FILES, force=True)
    assert snapshot(target) == before_target and snapshot(outside) == before_outside


def test_symlinked_file_is_refused(tmp_path):
    target = tmp_path / "svc"
    target.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("do not overwrite")
    os.symlink(victim, target / "README.md")
    with pytest.raises(PublishError, match="symlink"):
        publish(target, FILES, force=True)
    assert victim.read_text() == "do not overwrite"


def test_type_conflicts_are_refused(tmp_path):
    target = tmp_path / "svc"
    target.mkdir()
    (target / "config").write_text("a file where a directory belongs")
    with pytest.raises(PublishError, match="is a file"):
        publish(target, FILES, force=True)
    (target / "config").unlink()
    (target / "README.md").mkdir()
    with pytest.raises(PublishError, match="is a directory"):
        publish(target, FILES, force=True)


@pytest.mark.parametrize("rel", ["../escape.txt", "/abs.txt", "a/../b.txt", "./x.txt", ""])
def test_invalid_manifest_paths(tmp_path, rel):
    with pytest.raises(PublishError, match="invalid manifest path"):
        publish(tmp_path / "svc", {rel: OutputFile(b"x", 0o644)}, force=False)
    assert not (tmp_path / "svc").exists()


def test_leftover_staging_directory_stops_the_run(tmp_path):
    target = tmp_path / "svc"
    (target / f"{STAGING_PREFIX}abc123" / "backup").mkdir(parents=True)
    (target / "README.md").write_text("old")
    before = snapshot(target)
    with pytest.raises(PublishError, match="left over from an interrupted scaffold run"):
        publish(target, FILES, force=True)
    assert snapshot(target) == before


def failing_after(count: int, exc: BaseException):
    calls = {"n": 0}
    real = os.replace

    def replace(src, dst):
        calls["n"] += 1
        if calls["n"] > count:
            raise exc
        return real(src, dst)

    return replace


@pytest.mark.parametrize("exc", [OSError("disk full"), KeyboardInterrupt()])
@pytest.mark.parametrize("fail_after", [0, 1, 3, 5])
def test_failure_midway_restores_an_existing_target(tmp_path, monkeypatch, exc, fail_after):
    target = tmp_path / "svc"
    (target / "config").mkdir(parents=True)
    (target / "README.md").write_text("old readme")
    (target / "config" / "service.yaml").write_text("old: config")
    (target / "notes.txt").write_text("mine")
    before = snapshot(target)
    monkeypatch.setattr(publish_module, "_os_replace", failing_after(fail_after, exc))
    with pytest.raises(type(exc)):
        publish(target, FILES, force=True)
    assert snapshot(target) == before


@pytest.mark.parametrize("fail_after", [0, 2, 3])  # 4 files, no backups: 4 replace calls
def test_failure_midway_leaves_no_target_behind(tmp_path, monkeypatch, fail_after):
    target = tmp_path / "parent" / "child" / "svc"  # three directories this run would create
    monkeypatch.setattr(publish_module, "_os_replace", failing_after(fail_after, OSError("disk full")))
    with pytest.raises(OSError):
        publish(target, FILES, force=False)
    assert not (tmp_path / "parent").exists()


def test_failure_while_staging_leaves_nothing(tmp_path, monkeypatch):
    target = tmp_path / "svc"
    real_chmod = os.chmod

    def failing_chmod(path, mode):
        if STAGING_PREFIX in str(path):
            raise OSError("staging failed")
        return real_chmod(path, mode)

    monkeypatch.setattr(publish_module.os, "chmod", failing_chmod)
    with pytest.raises(OSError, match="staging failed"):
        publish(target, FILES, force=False)
    assert not target.exists()


def interrupt_after_move(count: int):
    """Perform the ``count``-th move, then raise KeyboardInterrupt before any bookkeeping."""
    calls = {"n": 0}
    real = os.replace

    def replace(src, dst):
        calls["n"] += 1
        real(src, dst)
        if calls["n"] == count:
            raise KeyboardInterrupt

    return replace


@pytest.mark.parametrize("move", range(1, 7))
def test_interrupt_right_after_a_move_loses_nothing(tmp_path, monkeypatch, move):
    """Six moves: two back up existing files (README.md, config/service.yaml), four place files."""
    target = tmp_path / "svc"
    (target / "config").mkdir(parents=True)
    (target / "README.md").write_text("old readme")
    (target / "config" / "service.yaml").write_text("old: config")
    (target / "notes.txt").write_text("mine")
    before = snapshot(target)
    monkeypatch.setattr(publish_module, "_os_replace", interrupt_after_move(move))
    with pytest.raises(KeyboardInterrupt):
        publish(target, FILES, force=True)
    assert snapshot(target) == before


def test_interrupt_during_final_cleanup_keeps_the_published_files(tmp_path, monkeypatch):
    target = tmp_path / "svc"
    real_rmtree = publish_module.shutil.rmtree

    def interrupted_rmtree(path, *args, **kwargs):
        if STAGING_PREFIX in str(path):
            raise KeyboardInterrupt
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(publish_module.shutil, "rmtree", interrupted_rmtree)
    with pytest.raises(PublishError, match="was written, but its staging directory"):
        publish(target, FILES, force=False)
    for rel, out in FILES.items():
        assert (target / rel).read_bytes() == out.content
    assert [p.name for p in target.iterdir() if p.name.startswith(STAGING_PREFIX)]
