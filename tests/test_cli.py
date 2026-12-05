"""Tests for the ``document-assistant`` console-script entry point and subcommand registry."""

from __future__ import annotations

import argparse
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

from src.cli import main as cli
from src.cli.registry import SubcommandRegistry, Subcommand

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
ENTRY_POINT = "src.cli.main:main"


def _fake_command(name: str = "fake", exit_code: int = 0, seen: list | None = None) -> Subcommand:
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--flag", required=True)

    def handler(args: argparse.Namespace) -> int:
        if seen is not None:
            seen.append(args.flag)
        return exit_code

    return Subcommand(name=name, help=f"{name} help", add_arguments=add_arguments, handler=handler)


def test_help_exits_zero_and_names_the_program(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"], commands=[])
    assert exc.value.code == 0
    assert cli.PROG in capsys.readouterr().out


def test_version_prints_program_and_version(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"], commands=[])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"{cli.PROG} {cli.distribution_version()}"


def test_version_without_installed_distribution(monkeypatch):
    def missing(_name):
        raise metadata.PackageNotFoundError(_name)

    monkeypatch.setattr(cli.metadata, "version", missing)
    assert cli.distribution_version() == "unknown (not installed)"


def test_no_command_prints_help_and_returns_usage_error(capsys):
    assert cli.main([], commands=[]) == cli.EXIT_USAGE
    assert cli.PROG in capsys.readouterr().err


def test_unknown_command_exits_non_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["no-such-command"], commands=[_fake_command()])
    assert exc.value.code == cli.EXIT_USAGE
    assert "no-such-command" in capsys.readouterr().err


def test_registered_command_is_dispatched_with_its_arguments():
    seen: list[str] = []
    assert cli.main(["fake", "--flag", "value"], commands=[_fake_command(seen=seen)]) == 0
    assert seen == ["value"]


def test_handler_exit_code_is_returned():
    assert cli.main(["fake", "--flag", "x"], commands=[_fake_command(exit_code=3)]) == 3


def test_command_arguments_are_parsed_by_its_own_subparser(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["fake"], commands=[_fake_command()])  # --flag is required by the subcommand
    assert exc.value.code == cli.EXIT_USAGE
    assert "--flag" in capsys.readouterr().err


def test_registry_rejects_duplicate_names_and_sorts():
    registry = SubcommandRegistry()
    registry.register(_fake_command("zeta"))
    registry.register(_fake_command("alpha"))
    with pytest.raises(ValueError, match="already registered"):
        registry.register(_fake_command("alpha"))
    assert [command.name for command in registry.commands()] == ["alpha", "zeta"]


def test_pyproject_declares_the_console_script():
    poetry = tomllib.loads(PYPROJECT.read_text())["tool"]["poetry"]
    assert poetry["scripts"][cli.PROG] == ENTRY_POINT
    assert {"include": "src"} in poetry["packages"]
    assert "package-mode" not in poetry or poetry["package-mode"] is True


def test_installed_console_script_points_at_main():
    try:
        metadata.distribution(cli.DISTRIBUTION)
    except metadata.PackageNotFoundError:
        pytest.skip("document-assistant is not installed in this environment (run `poetry install`)")
    (entry,) = metadata.entry_points(group="console_scripts", name=cli.PROG)
    assert entry.value == ENTRY_POINT
    assert entry.load() is cli.main
