"""Entry point for the ``document-assistant`` console script."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib import metadata

from src.cli.registry import REGISTRY, Subcommand

PROG = "document-assistant"
DISTRIBUTION = "document-assistant"
DESCRIPTION = "Document Assistant command-line tools."
EXIT_USAGE = 2


def distribution_version() -> str:
    """Installed version of the distribution, or a marker when running from an uninstalled tree."""
    try:
        return metadata.version(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return "unknown (not installed)"


def build_parser(commands: Sequence[Subcommand]) -> argparse.ArgumentParser:
    """Top-level parser with ``--version`` and one sub-parser per subcommand."""
    parser = argparse.ArgumentParser(prog=PROG, description=DESCRIPTION)
    parser.add_argument("--version", action="version", version=f"%(prog)s {distribution_version()}")
    subparsers = parser.add_subparsers(title="commands", metavar="<command>")
    for command in commands:
        sub = subparsers.add_parser(command.name, help=command.help, description=command.help)
        command.add_arguments(sub)
        sub.set_defaults(handler=command.handler)
    return parser


def main(argv: Sequence[str] | None = None, commands: Sequence[Subcommand] | None = None) -> int:
    """Parse ``argv`` and run the chosen subcommand; returns the exit code.

    With no subcommand, prints help to stderr and returns :data:`EXIT_USAGE`.
    ``commands`` defaults to the registered subcommands (tests pass their own).
    """
    if commands is None:
        import src.cli.commands  # noqa: F401 - registers the subcommands (imported here: they import this module)

        commands = REGISTRY.commands()
    parser = build_parser(commands)
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help(sys.stderr)
        return EXIT_USAGE
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
