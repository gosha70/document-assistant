"""Structured chat history: the ``use_history`` decision, bounds and prompt formatting.

Turns are ``(role, content)`` pairs, oldest first. Formatting uses the versioned
turn template in ``prompts/history.yaml``; the result fills the ``{history}`` slot of
the ``*_history`` qa templates.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"
HISTORY_PROMPT_NAME = "history"

Turn = tuple[str, str]


class ConflictingHistoryError(ValueError):
    """``use_history`` is explicitly false while history turns were sent."""


def resolve_use_history(use_history: bool | None, turns: Sequence[Turn]) -> bool:
    """Apply the six-row table: omitted follows the presence of turns; explicit false with turns conflicts."""
    if use_history is None:
        return bool(turns)
    if use_history is False and turns:
        raise ConflictingHistoryError("use_history is false but history was provided")
    return use_history


def bound_turns(turns: Sequence[Turn], max_turns: int, max_chars: int) -> list[Turn]:
    """Keep the newest turns within ``max_turns`` and ``max_chars`` of content, oldest dropped first.

    A newest turn that alone exceeds ``max_chars`` is truncated to it.
    """
    if max_turns <= 0 or max_chars <= 0:
        return []
    kept: list[Turn] = []
    used = 0
    for role, content in reversed(list(turns)[-max_turns:]):
        if used + len(content) <= max_chars:
            kept.append((role, content))
            used += len(content)
            continue
        if not kept:
            kept.append((role, content[:max_chars]))
        break
    kept.reverse()
    return kept


@lru_cache(maxsize=1)
def _load_history_prompt() -> dict:
    with open(_PROMPTS_DIR / f"{HISTORY_PROMPT_NAME}.yaml") as f:
        return yaml.safe_load(f)


def format_history(turns: Sequence[Turn]) -> str:
    """Render turns with the versioned turn template, oldest first."""
    prompt = _load_history_prompt()
    labels = prompt["role_labels"]
    template = prompt["turn_template"]
    return prompt["separator"].join(template.format(role=labels[role], content=content) for role, content in turns)
