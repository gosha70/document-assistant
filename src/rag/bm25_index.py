"""BM25 side-index for Chroma hybrid search.

Operates in two modes based on persist_path:
- persist_path is not None: disk-backed, saves/loads pickle file
- persist_path is None: in-memory only, state lives for process lifetime
"""

import logging
import pickle  # nosec B403
from pathlib import Path
from typing import Optional

from src.rag.sparse import BM25SparseEncoder

logger = logging.getLogger(__name__)


def _unique(ids: list[str], texts: list[str]) -> tuple[list[str], list[str]]:
    """Each id once, at its first position, with its last text."""
    latest: dict[str, str] = {}
    for doc_id, text in zip(ids, texts):
        latest[doc_id] = text
    return list(latest), list(latest.values())


class BM25Index:
    """BM25 side-index keyed by Chroma document ID; each id appears at most once."""

    def __init__(self, persist_path: Optional[str] = None):
        self._persist_path = persist_path
        self._doc_ids: list[str] = []
        self._doc_texts: list[str] = []
        self._encoder = BM25SparseEncoder()
        self._fitted = False

    @property
    def size(self) -> int:
        return len(self._doc_ids)

    def add(self, ids: list[str], texts: list[str]) -> None:
        """Add documents to the index, or replace the text of ids it already holds. Rebuilds BM25 model.

        Upsert, never append: Chroma rejects a lookup with repeated ids, so an id must appear
        at most once (a first store can rebuild the index from Chroma *after* the new chunks
        were written there, and then add the same ids again).
        """
        position = {doc_id: index for index, doc_id in enumerate(self._doc_ids)}
        for doc_id, text in zip(ids, texts):
            if doc_id in position:
                self._doc_texts[position[doc_id]] = text
            else:
                position[doc_id] = len(self._doc_ids)
                self._doc_ids.append(doc_id)
                self._doc_texts.append(text)
        self._rebuild_model()

    def search(self, query: str, k: int = 10, allowed_ids: Optional[set[str]] = None) -> list[tuple[str, float]]:
        """Return top-k (doc_id, score) pairs for the query, among ``allowed_ids`` when given."""
        if not self._fitted or not self._doc_ids:
            return []

        scores = self._encoder.get_scores(query)
        scored = [
            (doc_id, score)
            for doc_id, score in zip(self._doc_ids, scores)
            if allowed_ids is None or doc_id in allowed_ids
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def delete(self, ids: list[str]) -> None:
        """Remove documents by ID and rebuild."""
        id_set = set(ids)
        pairs = [(did, txt) for did, txt in zip(self._doc_ids, self._doc_texts) if did not in id_set]
        if pairs:
            doc_ids, doc_texts = zip(*pairs)
            self._doc_ids = list(doc_ids)
            self._doc_texts = list(doc_texts)
        else:
            self._doc_ids = []
            self._doc_texts = []
        self._rebuild_model()

    def save(self) -> None:
        """Persist to disk. No-op when persist_path is None."""
        if self._persist_path is None:
            return
        data = {"doc_ids": self._doc_ids, "doc_texts": self._doc_texts}
        Path(self._persist_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self._persist_path, "wb") as f:
            pickle.dump(data, f)
        logger.debug(f"BM25 index saved ({len(self._doc_ids)} docs) to {self._persist_path}")

    @classmethod
    def load(cls, persist_path: str) -> "BM25Index":
        """Load a disk-backed index from a pickle file."""
        idx = cls(persist_path=persist_path)
        path = Path(persist_path)
        if path.exists():
            with open(path, "rb") as f:
                data = pickle.load(f)  # nosec B301
            # Files written before ids were unique may hold duplicates: keep the last text.
            idx._doc_ids, idx._doc_texts = _unique(data.get("doc_ids", []), data.get("doc_texts", []))
            if idx._doc_ids:
                idx._rebuild_model()
            logger.debug(f"BM25 index loaded ({len(idx._doc_ids)} docs) from {persist_path}")
        return idx

    def rebuild(self, ids: list[str], texts: list[str]) -> None:
        """Rebuild from external data (e.g., Chroma collection contents)."""
        self._doc_ids, self._doc_texts = _unique(ids, texts)
        self._rebuild_model()
        logger.info(f"BM25 index rebuilt with {len(self._doc_ids)} documents")

    def _rebuild_model(self) -> None:
        """Refit the BM25 model on current corpus."""
        if self._doc_texts:
            self._encoder.fit(self._doc_texts)
            self._fitted = True
        else:
            self._encoder = BM25SparseEncoder()
            self._fitted = False
