"""Engine provenance: resolve ``--engine-ref`` to a full commit SHA (spec R3.1).

Every Git call runs with ``GIT_TERMINAL_PROMPT=0`` (never waits for credentials) and a
timeout; on timeout the process is killed. SHA verification fetches into a temporary bare
repository owned by the resolution step and removed on every exit path.
"""

from __future__ import annotations

import os
import re
import signal

# git is run with an argument list, never through a shell.
import subprocess  # nosec B404
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone

TAG_PREFIX = "refs/tags/"
HEAD_PREFIX = "refs/heads/"
PEEL_SUFFIX = "^{}"

KIND_TAG = "tag"
KIND_BRANCH = "branch"
KIND_COMMIT = "commit"

VERIFIED_LS_REMOTE = "ls-remote"
VERIFIED_FETCHED = "fetched"
UNVERIFIED = "unverified"

_SHA_RE = re.compile(r"[0-9a-fA-F]{40}")
# A conservative ref-name shape: no leading dash (never parsed as an option), no "..",
# no empty components, no characters git forbids in ref names.
_NAME_RE = re.compile(r"(?!-)(?!.*\.\.)(?!.*//)(?!.*/$)(?!/)[A-Za-z0-9._/+-]+")


class RefResolutionError(Exception):
    """The ref could not be resolved to a commit SHA."""


@dataclass(frozen=True)
class ResolvedRef:
    requested_ref: str
    ref_kind: str
    resolved_sha: str
    verification: str
    resolved_at: str


def _git_env() -> dict[str, str]:
    """The environment for git: no inherited GIT_* variables (a caller's GIT_DIR must never
    redirect the fetch into their own repository), no terminal or ssh password prompts."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_SSH_COMMAND"] = "ssh -o BatchMode=yes"
    return env


def _run(argv: list[str], timeout: float, cwd: str | None, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run ``argv`` in its own process group; on timeout or interruption kill the whole group
    (git spawns helpers such as ssh and remote-https)."""
    # Fixed git argv, no shell.
    process = subprocess.Popen(  # nosec B603
        argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd, env=env, start_new_session=True
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()
        raise
    return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def _git(args: list[str], timeout: float, cwd: str | None = None) -> str:
    """Run ``git <args>``; return stdout. Raises RefResolutionError on failure or timeout."""
    try:
        result = _run(["git", *args], timeout, cwd, _git_env())
    except subprocess.TimeoutExpired as e:
        raise RefResolutionError(f"git {args[0]} timed out after {timeout:g}s") from e
    except OSError as e:
        raise RefResolutionError(f"could not run git: {e}") from e
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        raise RefResolutionError(f"git {args[0]} failed: {detail[-1] if detail else result.returncode}")
    return result.stdout


def _ls_remote(url: str, refs: list[str], timeout: float) -> dict[str, str]:
    """Map each exactly matching ref name to its SHA (ls-remote matches ref tails, so filter)."""
    wanted = set(refs)
    found: dict[str, str] = {}
    for line in _git(["ls-remote", url, *refs], timeout).splitlines():
        sha, _, name = line.partition("\t")
        if name in wanted:
            found[name] = sha.lower()
    return found


def _tag_sha(found: dict[str, str], tag_ref: str) -> str | None:
    """A peeled annotated tag (``^{}``) wins over the tag object; a lightweight tag is its own SHA."""
    return found.get(tag_ref + PEEL_SUFFIX) or found.get(tag_ref)


def _verify_sha(url: str, sha: str, timeout: float) -> None:
    """Fetch ``sha`` into a temporary bare repository and check that it names a commit."""
    with tempfile.TemporaryDirectory(prefix="scaffold-sha-") as repo:
        _git(["init", "--bare", "--quiet", repo], timeout)
        _git(["fetch", "--quiet", "--depth", "1", url, sha], timeout, cwd=repo)
        kind = _git(["cat-file", "-t", sha], timeout, cwd=repo).strip()
        if kind != "commit":
            raise RefResolutionError(f"{sha} is a {kind}, not a commit")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def resolve_ref(url: str, ref: str, *, allow_unverified_sha: bool, timeout: float) -> ResolvedRef:
    """Resolve ``ref`` against ``url`` per the R3.1 table."""
    if _SHA_RE.fullmatch(ref):
        sha = ref.lower()
        if allow_unverified_sha:
            return ResolvedRef(ref, KIND_COMMIT, sha, UNVERIFIED, _now())
        try:
            _verify_sha(url, sha, timeout)
        except RefResolutionError as e:
            raise RefResolutionError(
                f"commit {sha} could not be fetched from {url} ({e}); "
                "check the SHA, or pass --allow-unverified-sha to use it without verification"
            ) from e
        return ResolvedRef(ref, KIND_COMMIT, sha, VERIFIED_FETCHED, _now())

    if ref.startswith(TAG_PREFIX) and _NAME_RE.fullmatch(ref[len(TAG_PREFIX) :]):
        found = _ls_remote(url, [ref, ref + PEEL_SUFFIX], timeout)
        peeled = _tag_sha(found, ref)
        if peeled is None:
            raise RefResolutionError(f"tag {ref} not found in {url}")
        return ResolvedRef(ref, KIND_TAG, peeled, VERIFIED_LS_REMOTE, _now())

    if ref.startswith(HEAD_PREFIX) and _NAME_RE.fullmatch(ref[len(HEAD_PREFIX) :]):
        found = _ls_remote(url, [ref], timeout)
        if ref not in found:
            raise RefResolutionError(f"branch {ref} not found in {url}")
        return ResolvedRef(ref, KIND_BRANCH, found[ref], VERIFIED_LS_REMOTE, _now())

    if not ref.startswith("refs/") and _NAME_RE.fullmatch(ref):
        tag_ref, head_ref = TAG_PREFIX + ref, HEAD_PREFIX + ref
        found = _ls_remote(url, [tag_ref, tag_ref + PEEL_SUFFIX, head_ref], timeout)
        tag_sha, head_sha = _tag_sha(found, tag_ref), found.get(head_ref)
        if tag_sha and head_sha:
            raise RefResolutionError(f"{ref!r} is both a tag and a branch in {url}; use {tag_ref} or {head_ref}")
        if tag_sha:
            return ResolvedRef(ref, KIND_TAG, tag_sha, VERIFIED_LS_REMOTE, _now())
        if head_sha:
            return ResolvedRef(ref, KIND_BRANCH, head_sha, VERIFIED_LS_REMOTE, _now())
        raise RefResolutionError(f"{ref!r} is neither a tag nor a branch in {url}")

    raise RefResolutionError(
        f"unsupported --engine-ref {ref!r}: use a tag or branch name, refs/tags/<name>, "
        "refs/heads/<name>, or a full 40-character commit SHA"
    )
