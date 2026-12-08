"""``document-assistant scaffold NAME``: generate a deployable RAG service project (spec R3)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from src.cli.main import EXIT_USAGE, distribution_version
from src.cli.scaffold.provenance import KIND_BRANCH, UNVERIFIED, RefResolutionError, ResolvedRef, resolve_ref
from src.cli.scaffold.publish import OutputFile, PublishError, publish
from src.cli.scaffold.render import FILE_MODE, render_project

DEFAULTS_PATH = Path(__file__).resolve().parent / "defaults.yaml"
NAME_RE = re.compile(r"[a-z][a-z0-9-]{0,62}")
SCAFFOLD_RECORD = "scaffold.json"
EXIT_FAILURE = 1
EXIT_INTERRUPTED = 130


def load_defaults() -> dict[str, Any]:
    with open(DEFAULTS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = load_defaults()
    parser.add_argument("name", help="service name: lowercase letters, digits and dashes, starting with a letter")
    parser.add_argument("--out", type=Path, help="target directory (default: ./NAME)")
    parser.add_argument("--vector-store", choices=defaults["vector_stores"], default=defaults["vector_store"])
    parser.add_argument("--llm", choices=defaults["llms"], default=defaults["llm"])
    parser.add_argument(
        "--engine-ref",
        default=defaults["engine"]["default_ref"],
        help="engine tag, branch or full commit SHA; resolved to a SHA now (default: %(default)s)",
    )
    parser.add_argument(
        "--allow-unverified-sha", action="store_true", help="use a 40-character --engine-ref SHA without fetching it"
    )
    parser.add_argument(
        "--force", action="store_true", help="write into a non-empty directory (only the scaffold's own files)"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="then prove the project end to end: start a stub LLM, the engine and the gateway, ingest the "
        "sample corpus and assert a cited answer (an existing scaffold in --out is tested as it is, "
        "unless --force)",
    )


def _record(args: argparse.Namespace, ref: ResolvedRef, repo_url: str) -> dict[str, Any]:
    return {
        "name": args.name,
        "vector_store": args.vector_store,
        "llm": args.llm,
        "engine_repo_url": repo_url,
        "requested_ref": ref.requested_ref,
        "ref_kind": ref.ref_kind,
        "resolved_sha": ref.resolved_sha,
        "verification": ref.verification,
        "resolved_at": ref.resolved_at,
        "scaffolder_version": distribution_version(),
    }


def build_files(args: argparse.Namespace, ref: ResolvedRef, defaults: dict[str, Any]) -> dict[str, OutputFile]:
    """Render the project and add ``scaffold.json``."""
    engine = defaults["engine"]
    record = _record(args, ref, engine["repo_url"])
    values = {key: str(value) for key, value in record.items()}
    values["min_contract_version"] = str(engine["min_contract_version"])
    files = render_project(values, defaults["fragments"])
    files[SCAFFOLD_RECORD] = OutputFile((json.dumps(record, indent=2, sort_keys=True) + "\n").encode(), FILE_MODE)
    return files


def handler(args: argparse.Namespace) -> int:
    if not NAME_RE.fullmatch(args.name):
        print(f"scaffold: error: invalid NAME {args.name!r}: use ^[a-z][a-z0-9-]{{0,62}}$", file=sys.stderr)
        return EXIT_USAGE
    defaults = load_defaults()
    target: Path = args.out if args.out is not None else Path(args.name)
    if args.smoke and (target / SCAFFOLD_RECORD).is_file() and not args.force:
        print(f"Smoke-testing the existing scaffold in {target} (pass --force to rewrite it first)")
        return _smoke(target, defaults)
    code = _scaffold(args, target, defaults)
    if code != 0 or not args.smoke:
        return code
    return _smoke(target, defaults)


def _smoke(target: Path, defaults: dict[str, Any]) -> int:
    from src.cli.scaffold.smoke.runner import SmokeError, run_smoke

    try:
        return run_smoke(target, defaults["smoke"])
    except SmokeError as e:
        print(f"scaffold: error: {e}", file=sys.stderr)
        return EXIT_FAILURE
    except KeyboardInterrupt:
        print("scaffold: smoke interrupted; its processes were stopped", file=sys.stderr)
        return EXIT_INTERRUPTED


def _scaffold(args: argparse.Namespace, target: Path, defaults: dict[str, Any]) -> int:
    try:
        ref = resolve_ref(
            defaults["engine"]["repo_url"],
            args.engine_ref,
            allow_unverified_sha=args.allow_unverified_sha,
            timeout=defaults["git"]["timeout_seconds"],
        )
        report = publish(target, build_files(args, ref, defaults), force=args.force)
    except (RefResolutionError, PublishError) as e:
        print(f"scaffold: error: {e}", file=sys.stderr)
        return EXIT_FAILURE
    except OSError as e:
        print(f"scaffold: error: {e.strerror or e} ({e.filename or target}); nothing was written", file=sys.stderr)
        return EXIT_FAILURE
    except KeyboardInterrupt:
        print("scaffold: interrupted; nothing was written", file=sys.stderr)
        return EXIT_INTERRUPTED

    if ref.ref_kind == KIND_BRANCH:
        print(
            f"scaffold: warning: {ref.requested_ref} is a branch; the recorded commit {ref.resolved_sha} "
            "is what will be built, not the branch's future commits",
            file=sys.stderr,
        )
    if ref.verification == UNVERIFIED:
        print(f"scaffold: warning: commit {ref.resolved_sha} was not verified against the repository", file=sys.stderr)
    print(f"Scaffolded {args.name} in {target} (engine {ref.requested_ref} -> {ref.resolved_sha})")
    for label, paths in (("created", report.created), ("overwritten", report.overwritten)):
        for rel in paths:
            print(f"  {label}: {rel}")
    for rel in report.not_managed:
        print(f"  not managed: {rel}")
    return 0
