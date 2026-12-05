"""Subcommand registry for the ``document-assistant`` CLI.

A subcommand registers itself with :data:`REGISTRY`; :mod:`src.cli.main` builds one
argparse sub-parser per registered subcommand and dispatches to its handler.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Subcommand:
    """One ``document-assistant <name>`` command.

    ``add_arguments`` adds the command's options to its sub-parser; ``handler``
    receives the parsed namespace and returns the process exit code.
    """

    name: str
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    handler: Callable[[argparse.Namespace], int]


class SubcommandRegistry:
    """Holds the registered subcommands, keyed by name."""

    def __init__(self) -> None:
        self._commands: dict[str, Subcommand] = {}

    def register(self, command: Subcommand) -> Subcommand:
        """Add ``command``; a second command with the same name is an error."""
        if command.name in self._commands:
            raise ValueError(f"subcommand already registered: {command.name!r}")
        self._commands[command.name] = command
        return command

    def commands(self) -> list[Subcommand]:
        """Registered subcommands, sorted by name."""
        return sorted(self._commands.values(), key=lambda command: command.name)


REGISTRY = SubcommandRegistry()
