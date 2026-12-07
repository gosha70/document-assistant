"""The ``scaffold`` subcommand: generate a deployable RAG service project (spec R3)."""

from src.cli.registry import REGISTRY, Subcommand
from src.cli.scaffold import command

REGISTRY.register(
    Subcommand(
        name="scaffold",
        help="generate a FastAPI RAG service project around the document-assistant engine",
        add_arguments=command.add_arguments,
        handler=command.handler,
    )
)
