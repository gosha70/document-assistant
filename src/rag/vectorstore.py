from abc import ABC, abstractmethod
from typing import Optional
from langchain_core.documents import Document


class VectorStoreBackend(ABC):
    """Interface for vector store backends (Chroma, Qdrant, etc.).

    Every search method takes an optional ``source``: only chunks of the document with that
    ``source`` metadata (its file name) are candidates. The filter is part of the search, never
    applied to its results, so better matches in other documents cannot crowd the document out.
    """

    @abstractmethod
    def store(self, documents: list[Document], collection_name: str) -> list[str]:
        """Add documents to the store. Returns list of document IDs."""

    @abstractmethod
    def search(
        self,
        query: str,
        collection_name: str,
        k: int = 5,
        source: Optional[str] = None,
    ) -> list[Document]:
        """Dense vector similarity search."""

    @abstractmethod
    def hybrid_search(
        self,
        query: str,
        collection_name: str,
        k: int = 5,
        source: Optional[str] = None,
    ) -> list[Document]:
        """Combined dense + sparse search. Falls back to dense-only if not supported."""

    def search_by_vector(
        self,
        embedding: list[float],
        collection_name: str,
        k: int = 5,
        source: Optional[str] = None,
    ) -> list[Document]:
        """Dense-only search using a pre-computed embedding vector."""
        raise NotImplementedError("search_by_vector not implemented for this backend")

    def hybrid_search_by_vector(
        self,
        dense_embedding: list[float],
        query_text: str,
        collection_name: str,
        k: int = 5,
        source: Optional[str] = None,
    ) -> list[Document]:
        """Hybrid search: dense uses pre-computed vector, sparse uses query_text.

        Falls back to search_by_vector if not overridden.
        """
        return self.search_by_vector(embedding=dense_embedding, collection_name=collection_name, k=k, source=source)

    @abstractmethod
    def ping(self) -> None:
        """Check that the store is reachable; raise on failure.

        Must not swallow exceptions and must never create or modify a collection.
        """

    @abstractmethod
    def collection_exists(self, collection_name: str) -> bool:
        """Whether ``collection_name`` exists; raise if the store cannot be queried. Never creates it."""

    @abstractmethod
    def delete(self, ids: list[str], collection_name: str) -> None:
        """Delete documents by ID."""

    @abstractmethod
    def get_collection_info(self, collection_name: str) -> dict:
        """Return metadata about a collection: doc count, embedding model, etc."""

    @abstractmethod
    def list_collections(self) -> list[dict]:
        """List all collections with basic metadata."""

    @abstractmethod
    def count(self, collection_name: str) -> int:
        """Return number of documents in a collection."""

    @abstractmethod
    def find_by_source(self, source_name: str, collection_name: str) -> list[str]:
        """Return document IDs whose 'source' metadata matches the given filename.

        Used for duplicate detection and replacement at ingest time.
        """

    def get_embedding_provenance(self, collection_name: str) -> Optional[dict]:
        """Return the embedding model/type that was used to build a collection.

        Returns a dict with 'model_name' and 'type' keys, or None if provenance
        is unknown (e.g. collections created before provenance tracking).
        """
        return None

    @abstractmethod
    def sample_chunks(self, collection_name: str, limit: int = 10) -> dict:
        """Return a sample of chunks from a collection.

        Returns a dict with 'total_count' (int) and 'chunks' (list of dicts with
        'id', 'text', and 'metadata' keys). Text is truncated to 500 characters.
        Offset-based pagination is intentionally omitted: Qdrant uses cursor-based
        pagination (point-ID offsets), making a numeric 'skip N' offset
        unimplementable uniformly across backends. This endpoint is for sampling only.
        """

    @abstractmethod
    def list_sources(self, collection_name: str) -> dict:
        """Return unique source filenames and their chunk counts.

        Returns a dict with:
          - 'sources': list of dicts with 'filename' and 'chunk_count' keys
          - 'scanned_chunks': number of chunks actually scanned
          - 'truncated': True if the scan hit the 10k limit before reading all chunks
        """
