"""Tests for structured chat history: the use_history table, bounds and the versioned turn template."""

import pytest
import yaml

from src.rag import history
from src.rag.history import ConflictingHistoryError, bound_turns, format_history, resolve_use_history

TURNS = [("user", "first question"), ("assistant", "first answer")]


@pytest.mark.parametrize(
    "use_history, turns, expected",
    [
        (None, [], False),  # omitted, no history: plain variant (today's default)
        (None, TURNS, True),  # omitted, history: history variant
        (True, [], True),  # true, no history: history variant, empty history (today)
        (True, TURNS, True),  # true, history: history variant
        (False, [], False),  # false, no history: plain variant (today)
    ],
)
def test_resolve_use_history_table(use_history, turns, expected):
    assert resolve_use_history(use_history, turns) is expected


def test_explicit_false_with_history_conflicts():
    with pytest.raises(ConflictingHistoryError):
        resolve_use_history(False, TURNS)


def test_bound_turns_keeps_newest_turns_first():
    turns = [("user", f"q{i}") for i in range(5)]
    assert bound_turns(turns, max_turns=2, max_chars=100) == [("user", "q3"), ("user", "q4")]


def test_bound_turns_drops_oldest_to_fit_characters():
    turns = [("user", "aaaa"), ("assistant", "bbbb"), ("user", "cccc")]
    assert bound_turns(turns, max_turns=10, max_chars=9) == [("assistant", "bbbb"), ("user", "cccc")]


def test_bound_turns_truncates_a_single_newest_turn_over_the_limit():
    turns = [("user", "old"), ("assistant", "x" * 50)]
    assert bound_turns(turns, max_turns=10, max_chars=10) == [("assistant", "x" * 10)]


@pytest.mark.parametrize("max_turns, max_chars", [(0, 100), (10, 0)])
def test_bound_turns_zero_limits_keep_nothing(max_turns, max_chars):
    assert bound_turns(TURNS, max_turns=max_turns, max_chars=max_chars) == []


def test_format_history_uses_the_versioned_template():
    prompt = yaml.safe_load((history._PROMPTS_DIR / "history.yaml").read_text())
    expected = prompt["separator"].join(
        prompt["turn_template"].format(role=prompt["role_labels"][role], content=content) for role, content in TURNS
    )
    assert format_history(TURNS) == expected
    assert format_history(TURNS) == "User: first question\nAssistant: first answer"


def test_format_history_keeps_braces_in_content_literal():
    assert format_history([("user", "what is {x}?")]) == "User: what is {x}?"


def test_format_history_of_no_turns_is_empty():
    assert format_history([]) == ""
