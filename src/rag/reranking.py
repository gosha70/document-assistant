import logging
import math
from abc import ABC, abstractmethod
from typing import Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Document metadata written by a scoring reranker.
# The model's output with its configured activation, as before scores were exposed;
# ranking and corrective-retrieval confidence read this value, so it must not change.
RERANKER_SCORE_KEY = "reranker_score"
RERANKER_LOGIT_KEY = "reranker_logit"  # raw cross-encoder output, the basis of source relevance
RERANKER_QUERY_KEY = "reranker_query"  # the query both values were computed for
# Written by QueryOrchestrator on its final documents and read by Generator.extract_sources.
SOURCE_SCORE_KEY = "source_score"  # relevance in [0, 1], or None
SCORE_TYPE_RERANKER = "reranker"


class Reranker(ABC):
    """Interface for reranking retrieved documents."""

    @property
    def can_score(self) -> bool:
        """Whether :meth:`score` computes relevance (False for pass-through rerankers)."""
        return False

    @abstractmethod
    def rerank(self, query: str, documents: list[Document], top_k: int = 5) -> list[Document]:
        """Rerank documents by relevance to query and return top_k."""

    def score(self, query: str, documents: list[Document]) -> None:
        """Annotate ``documents`` in place with their score for ``query``, without reordering."""
        raise NotImplementedError(f"{type(self).__name__} does not score documents")


def relevance(doc: Document, query: str) -> Optional[float]:
    """Reranker relevance in [0, 1] (sigmoid of the raw logit) if ``doc`` was scored for ``query``."""
    if doc.metadata.get(RERANKER_QUERY_KEY) != query or RERANKER_LOGIT_KEY not in doc.metadata:
        return None
    raw = doc.metadata[RERANKER_LOGIT_KEY]
    if raw >= 0:
        return 1.0 / (1.0 + math.exp(-raw))
    exp_raw = math.exp(raw)  # stable form for negative logits (no overflow)
    return exp_raw / (1.0 + exp_raw)


class NoOpReranker(Reranker):
    """Pass-through reranker that simply truncates to top_k."""

    def rerank(self, query: str, documents: list[Document], top_k: int = 5) -> list[Document]:
        return documents[:top_k]


class CrossEncoderReranker(Reranker):
    """Reranker using a sentence-transformers CrossEncoder model.

    Scores each (query, document) pair and returns the top_k by descending score.
    One prediction is requested with an identity activation. The raw logit is the
    basis of source relevance, so relevance does not depend on the model's configured
    activation. The model's own activation applied to that logit reproduces the score
    the model reports by default, which ranking and confidence keep using.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self._model_name = model_name
        self._model = CrossEncoder(model_name)
        logger.info(f"Loaded CrossEncoder reranker: {model_name}")

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def can_score(self) -> bool:
        return True

    def score(self, query: str, documents: list[Document]) -> None:
        if not documents:
            return
        import numpy as np
        import torch

        pairs = [(query, doc.page_content) for doc in documents]
        raw = self._model.predict(pairs, activation_fn=torch.nn.Identity())
        logits = torch.as_tensor(np.asarray(raw)).flatten()  # keeps predict()'s dtype, so values match it
        activation = getattr(self._model, "activation_fn", None)
        scores = activation(logits) if activation is not None else logits

        # Store reranker scores in document metadata for confidence scoring and source relevance
        for logit, score, doc in zip(logits.tolist(), scores.tolist(), documents, strict=True):
            doc.metadata[RERANKER_LOGIT_KEY] = logit
            doc.metadata[RERANKER_SCORE_KEY] = score
            doc.metadata[RERANKER_QUERY_KEY] = query

    def rerank(self, query: str, documents: list[Document], top_k: int = 5) -> list[Document]:
        if not documents:
            return []

        self.score(query, documents)

        scored_docs = sorted(
            documents,
            key=lambda doc: doc.metadata[RERANKER_SCORE_KEY],
            reverse=True,
        )

        reranked = scored_docs[:top_k]
        logger.debug(
            f"Reranked {len(documents)} docs to {len(reranked)}, "
            f"score range: {scored_docs[0].metadata[RERANKER_SCORE_KEY]:.3f} - "
            f"{scored_docs[-1].metadata[RERANKER_SCORE_KEY]:.3f}"
        )
        return reranked
