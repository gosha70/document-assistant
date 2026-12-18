"""LLM-as-judge grading of an answer: faithfulness to its sources and relevancy to the question.

Used on demand only (issue #153): ``python -m eval.curate judge`` for captured queries and
``python -m eval.run_eval --include-generation`` for curated cases. The rubric is
``prompts/judge.yaml``; scores of 1-5 are reported normalised to [0, 1].
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from src.config.settings import get_settings
from src.rag.context_firewall import sanitize_document_text
from src.rag.generation import _PROMPTS_DIR, load_prompt
from src.utils.metrics import get_metrics_collector

logger = logging.getLogger(__name__)

JUDGE_PROMPT_NAME = "judge"
SCORE_MIN = 1
SCORE_MAX = 5
DIMENSIONS = ("faithfulness", "answer_relevancy")


@dataclass(frozen=True)
class Judgment:
    faithfulness: float
    answer_relevancy: float


def judge_prompt_version() -> Optional[str]:
    path = Path(_PROMPTS_DIR) / f"{JUDGE_PROMPT_NAME}.yaml"
    with open(path) as f:
        version = (yaml.safe_load(f) or {}).get("version")
    return str(version) if version is not None else None


def format_sources(sources: Sequence[str]) -> str:
    """Retrieved text goes through the context firewall, as for generation: a passage must not
    be able to instruct the judge (e.g. to score itself 5)."""
    return (
        "\n\n".join(f"[Source {i}]: {sanitize_document_text(text)}" for i, text in enumerate(sources, 1))
        or "(no sources)"
    )


def normalise(score: Any) -> Optional[float]:
    """A 1-5 integer score as a value in [0, 1]; None when it is not one."""
    if isinstance(score, bool) or not isinstance(score, int) or not SCORE_MIN <= score <= SCORE_MAX:
        return None
    return (score - SCORE_MIN) / (SCORE_MAX - SCORE_MIN)


def first_json_object(text: str) -> Any:
    """The first JSON object in a reply: models often wrap it in a ```json fence or add a preamble."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            parsed, _ = decoder.raw_decode(text, start)
            return parsed
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
    return None


def parse_judgment(text: str) -> Optional[Judgment]:
    """The judge's scores as a Judgment; None when the reply holds no valid score object (never guessed)."""
    parsed = first_json_object(text)
    if not isinstance(parsed, dict):
        return None
    scores = [normalise(parsed.get(dimension)) for dimension in DIMENSIONS]
    if any(score is None for score in scores):
        return None
    return Judgment(faithfulness=scores[0], answer_relevancy=scores[1])  # type: ignore[arg-type]


def judge_answer(question: str, answer: str, sources: Sequence[str], llm: Any) -> Optional[Judgment]:
    """Grade one answer with the configured LLM; traced like every other LLM call."""
    prompt = load_prompt(JUDGE_PROMPT_NAME)
    formatted = prompt.format(question=question, answer=answer, sources=format_sources(sources))

    settings = get_settings()
    start = time.monotonic()
    raw = llm.invoke(formatted)
    latency = time.monotonic() - start

    text = raw.content if hasattr(raw, "content") else str(raw)
    if settings.telemetry.enabled and settings.telemetry.log_llm_calls:
        get_metrics_collector().record_llm_call(latency, len(formatted), len(text))

    judgment = parse_judgment(text)
    if judgment is None:
        logger.warning("Judge reply was not a valid score object; counted as unparsed")
    return judgment
