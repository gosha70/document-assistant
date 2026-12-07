"""Engine ref → commit SHA resolution and the Git command lifecycle (spec R3.1; SC16, SC17).

Uses a local repository over a file:// URL with annotated and lightweight tags, a branch,
a tag/branch name collision, and commits that are not at any tip.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from src.cli.scaffold import provenance
from src.cli.scaffold.provenance import RefResolutionError, resolve_ref

TIMEOUT = 30
GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.invalid",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.invalid",
}


def git(repo: Path, *args: str) -> str:
    env = {**os.environ, **GIT_ENV}
    return subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture(scope="module")
def remote(tmp_path_factory):
    """A repository: commits A (old), B, C (main tip); tags: annotated v1 → B, lightweight light → A,
    `both` as a tag (→ A) and a branch (→ C)."""
    repo = tmp_path_factory.mktemp("engine-repo")
    git(repo, "init", "-q", "-b", "main")
    shas = {}
    for name in ("A", "B", "C"):
        git(repo, "commit", "-q", "--allow-empty", "-m", name)
        shas[name] = git(repo, "rev-parse", "HEAD")
    git(repo, "tag", "-a", "v1", shas["B"], "-m", "release v1")
    git(repo, "tag", "light", shas["A"])
    git(repo, "tag", "both", shas["A"])
    git(repo, "branch", "both", shas["C"])
    git(repo, "branch", "feature", shas["B"])
    return {"url": f"file://{repo}", "shas": shas, "v1_object": git(repo, "rev-parse", "v1")}


def resolve(remote, ref, **kwargs):
    return resolve_ref(remote["url"], ref, allow_unverified_sha=kwargs.get("unverified", False), timeout=TIMEOUT)


def test_annotated_tag_is_peeled_to_its_commit(remote):
    resolved = resolve(remote, "refs/tags/v1")
    assert resolved.resolved_sha == remote["shas"]["B"] != remote["v1_object"]
    assert (resolved.ref_kind, resolved.verification) == ("tag", "ls-remote")


def test_lightweight_tag_uses_its_own_sha(remote):
    assert resolve(remote, "refs/tags/light").resolved_sha == remote["shas"]["A"]


def test_qualified_branch(remote):
    resolved = resolve(remote, "refs/heads/feature")
    assert (resolved.resolved_sha, resolved.ref_kind) == (remote["shas"]["B"], "branch")


def test_bare_names_resolve_in_their_one_namespace(remote):
    assert (resolve(remote, "v1").ref_kind, resolve(remote, "v1").resolved_sha) == ("tag", remote["shas"]["B"])
    assert (resolve(remote, "main").ref_kind, resolve(remote, "main").resolved_sha) == ("branch", remote["shas"]["C"])


def test_name_in_both_namespaces_is_rejected(remote):
    with pytest.raises(RefResolutionError, match="both a tag and a branch.*refs/tags/both.*refs/heads/both"):
        resolve(remote, "both")
    assert resolve(remote, "refs/tags/both").resolved_sha == remote["shas"]["A"]
    assert resolve(remote, "refs/heads/both").resolved_sha == remote["shas"]["C"]


@pytest.mark.parametrize("ref", ["nope", "refs/tags/nope", "refs/heads/nope"])
def test_unknown_refs_are_rejected(remote, ref):
    with pytest.raises(RefResolutionError, match="not found|neither"):
        resolve(remote, ref)


def test_fetchable_sha_is_verified(remote):
    resolved = resolve(remote, remote["shas"]["A"])  # not the tip of anything but a tag
    assert (resolved.ref_kind, resolved.verification, resolved.resolved_sha) == (
        "commit",
        "fetched",
        remote["shas"]["A"],
    )
    upper = resolve(remote, remote["shas"]["B"].upper())
    assert upper.resolved_sha == remote["shas"]["B"]


def test_unknown_sha_fails_unless_unverified_is_allowed(remote):
    unknown = "0" * 40
    with pytest.raises(RefResolutionError, match="could not be fetched.*--allow-unverified-sha"):
        resolve(remote, unknown)
    resolved = resolve(remote, unknown, unverified=True)
    assert (resolved.verification, resolved.resolved_sha, resolved.ref_kind) == ("unverified", unknown, "commit")


@pytest.mark.parametrize(
    "ref", ["abc1234", "refs/remotes/origin/main", "-upload-pack=evil", "a..b", "refs/tags/", "HEAD~1", "x y"]
)
def test_unsupported_refs_are_rejected(remote, ref):
    with pytest.raises(RefResolutionError, match="unsupported --engine-ref|not found|neither"):
        resolve(remote, ref)


def test_resolution_metadata(remote):
    resolved = resolve(remote, "v1")
    assert resolved.requested_ref == "v1" and resolved.resolved_at.endswith("+00:00")


# -- Git command lifecycle (SC17) ------------------------------------------------


@pytest.fixture
def isolated_tmp(tmp_path, monkeypatch):
    """Temporary directories go under tmp_path/tmp so the test can see leftovers."""
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


def leftovers(scratch: Path) -> list[str]:
    return sorted(p.name for p in scratch.iterdir())


def test_git_runs_without_prompts_or_inherited_git_variables(remote, monkeypatch, isolated_tmp):
    seen = []
    real_run = provenance._run

    def spy(argv, timeout, cwd, env):
        seen.append((argv[1], env, timeout))
        return real_run(argv, timeout, cwd, env)

    monkeypatch.setattr(provenance, "_run", spy)
    monkeypatch.setenv("GIT_DIR", "/somewhere/else/.git")
    monkeypatch.setenv("GIT_WORK_TREE", "/somewhere/else")
    resolve(remote, remote["shas"]["A"])
    resolve(remote, "v1")
    assert [s[0] for s in seen] == ["init", "fetch", "cat-file", "ls-remote"]
    for _, env, timeout in seen:
        assert env["GIT_TERMINAL_PROMPT"] == "0" and "BatchMode=yes" in env["GIT_SSH_COMMAND"]
        assert "GIT_DIR" not in env and "GIT_WORK_TREE" not in env
        assert timeout == TIMEOUT
    assert leftovers(isolated_tmp) == []


def test_a_callers_git_dir_is_never_written(remote, tmp_path, monkeypatch):
    """Inside a git hook GIT_DIR points at the user's repository; verification must not touch it."""
    user_repo = tmp_path / "user-repo"
    git(user_repo.parent, "init", "-q", str(user_repo))
    before = sorted(p.relative_to(user_repo).as_posix() for p in (user_repo / ".git").rglob("*"))
    monkeypatch.setenv("GIT_DIR", str(user_repo / ".git"))
    assert resolve(remote, remote["shas"]["A"]).verification == "fetched"
    after = sorted(p.relative_to(user_repo).as_posix() for p in (user_repo / ".git").rglob("*"))
    assert after == before and not (user_repo / ".git" / "shallow").exists()


def test_a_sha_that_is_not_a_commit_is_refused(remote, tmp_path):
    repo = Path(remote["url"].removeprefix("file://"))
    tree = git(repo, "rev-parse", "HEAD^{tree}")
    for sha in (remote["v1_object"], tree):  # an annotated tag object and a tree
        with pytest.raises(RefResolutionError, match="not a commit"):
            resolve(remote, sha)


@pytest.mark.parametrize("ref", ["v1\n", "main\n", "refs/tags/v1\n", "0" * 40 + "\n"])
def test_refs_with_a_trailing_newline_are_rejected(remote, ref):
    with pytest.raises(RefResolutionError):
        resolve(remote, ref)


def test_failing_fetch_leaves_no_temporary_repository(remote, isolated_tmp):
    with pytest.raises(RefResolutionError):
        resolve(remote, "1" * 40)
    assert leftovers(isolated_tmp) == []


def test_unreachable_repository(isolated_tmp, tmp_path):
    with pytest.raises(RefResolutionError, match="git ls-remote failed"):
        resolve_ref(f"file://{tmp_path / 'missing'}", "v1", allow_unverified_sha=False, timeout=TIMEOUT)


def test_hanging_git_is_killed_and_cleaned_up(tmp_path, monkeypatch, isolated_tmp):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "git"
    real_git = shutil.which("git")
    # A git that works for `init` but hangs for everything else.
    fake.write_text(f'#!/bin/sh\nif [ "$1" = "init" ]; then exec "{real_git}" "$@"; fi\nexec sleep 30\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(RefResolutionError, match="timed out"):
        resolve_ref("file:///nowhere", "f" * 40, allow_unverified_sha=False, timeout=0.5)
    assert leftovers(isolated_tmp) == []
    with pytest.raises(RefResolutionError, match="timed out"):
        resolve_ref("file:///nowhere", "v1", allow_unverified_sha=False, timeout=0.5)


def test_interruption_leaves_no_temporary_repository(remote, monkeypatch, isolated_tmp):
    real_run = provenance._run

    def interrupted(argv, timeout, cwd, env):
        if argv[1] == "fetch":
            raise KeyboardInterrupt
        return real_run(argv, timeout, cwd, env)

    monkeypatch.setattr(provenance, "_run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        resolve(remote, remote["shas"]["A"])
    assert leftovers(isolated_tmp) == []


def test_timeout_kills_git_helper_processes(tmp_path, monkeypatch):
    """git's helpers (ssh, remote-https) share its process group and die with it."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pid_file = tmp_path / "helper.pid"
    (bin_dir / "git").write_text(f'#!/bin/sh\nsleep 30 &\necho $! > "{pid_file}"\nwait\n')
    (bin_dir / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(RefResolutionError, match="timed out"):
        resolve_ref("file:///nowhere", "v1", allow_unverified_sha=False, timeout=0.5)
    helper = int(pid_file.read_text())
    for _ in range(50):
        try:
            os.kill(helper, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the git helper process outlived the timeout")
