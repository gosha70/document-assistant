"""Limiting retrieval to one document (specs/document-filter).

The chosen document is always the worse match: ``other.txt`` fills every candidate window, so a
search path that ignores the filter, or applies it after the cut, fails these tests.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.rag.bm25_index import BM25Index
from src.rag.chroma_backend import ChromaBackend
from src.rag.orchestrator import QueryOrchestrator
from src.rag.retrieval import Retriever
from src.rag.vectorstore import VectorStoreBackend
from tests.test_orchestrator import _make_settings

COLLECTION = "docs"
QUERY = "alpha"
WANTED = "notes.txt"
OTHER = "other.txt"
HYBRID = {"enabled": True, "rrf_k": 60}
SEARCHES = ["search", "hybrid_search", "search_by_vector", "hybrid_search_by_vector"]
LATE_CHUNKING = {"model_name": "m", "embedding_strategy": "late_chunking"}

TEXTS = (
    [(WANTED, f"beta beta alpha mentioned once among many unrelated words {i}") for i in range(2)]
    + [(OTHER, f"alpha alpha {i}") for i in range(6)]
    + [("filler.txt", f"nothing relevant here number {i}") for i in range(30)]
)


def embed(text: str) -> list[float]:
    has_alpha = 1.0 if "alpha" in text else 0.0
    return [has_alpha, text.count("beta") + 0.1, 1.0, 1.0 - has_alpha]


def make_embedding():
    lc = MagicMock()
    lc.embed_query.side_effect = embed
    lc.embed_documents.side_effect = lambda texts: [embed(t) for t in texts]
    embedding = MagicMock()
    embedding.model_name = "test-model"
    embedding.embed_query.side_effect = embed
    embedding.embed_documents.side_effect = lambda texts: [embed(t) for t in texts]
    embedding.get_langchain_embeddings.return_value = lc
    return embedding


def make_chroma(path) -> ChromaBackend:
    return ChromaBackend(embedding=make_embedding(), persist_directory=str(path), hybrid_settings=HYBRID)


def make_qdrant(_path):
    from qdrant_client import QdrantClient

    from src.rag.qdrant_backend import QdrantBackend

    with patch("qdrant_client.QdrantClient", return_value=QdrantClient(location=":memory:")):
        return QdrantBackend(embedding=make_embedding(), url="http://localhost:6333", hybrid_settings=HYBRID)


@pytest.fixture(params=[make_chroma, make_qdrant], ids=["chroma", "qdrant"])
def backend(request, tmp_path):
    backend = request.param(tmp_path)
    backend.store([Document(page_content=text, metadata={"source": name}) for name, text in TEXTS], COLLECTION)
    return backend


def run_search(backend, method: str, k: int, **kwargs) -> list[str]:
    """The source of every result."""
    args = {
        "search": {"query": QUERY},
        "hybrid_search": {"query": QUERY},
        "search_by_vector": {"embedding": embed(QUERY)},
        "hybrid_search_by_vector": {"dense_embedding": embed(QUERY), "query_text": QUERY},
    }[method]
    docs = getattr(backend, method)(collection_name=COLLECTION, k=k, **args, **kwargs)
    return [doc.metadata["source"] for doc in docs]


# ----------------------------------------------------------------------------- backends


@pytest.mark.parametrize("method", SEARCHES)
def test_without_a_filter_the_better_document_wins(backend, method):
    assert run_search(backend, method, k=2) == [OTHER, OTHER]


@pytest.mark.parametrize("method", SEARCHES)
def test_only_the_chosen_document_is_returned(backend, method, caplog):
    with caplog.at_level("WARNING"):
        assert run_search(backend, method, k=2, source=WANTED) == [WANTED, WANTED]
        # Room for more results than the document has chunks: still nothing from the others.
        assert run_search(backend, method, k=5, source=WANTED) == [WANTED, WANTED]
    assert "falling back" not in caplog.text


@pytest.mark.parametrize("method", SEARCHES)
def test_an_unknown_document_returns_nothing(backend, method):
    assert run_search(backend, method, k=5, source="missing.txt") == []


@pytest.mark.parametrize("method", ["search", "hybrid_search"])
def test_late_chunking_collections_keep_the_filter(backend, method, monkeypatch):
    monkeypatch.setattr(backend, "get_embedding_provenance", lambda _collection: LATE_CHUNKING)
    monkeypatch.setattr(backend, "_get_lc_query_embedding", lambda _model, query: embed(query))
    validate = "_validate_embedding" if isinstance(backend, ChromaBackend) else "_validate_collection"
    monkeypatch.setattr(backend, validate, lambda _collection: None)
    assert run_search(backend, method, k=5, source=WANTED) == [WANTED, WANTED]


@pytest.mark.parametrize("method", ["hybrid_search", "hybrid_search_by_vector"])
def test_qdrant_dense_fallback_keeps_the_filter(tmp_path, method, monkeypatch, caplog):
    backend = make_qdrant(tmp_path)
    backend.store([Document(page_content=text, metadata={"source": name}) for name, text in TEXTS], COLLECTION)
    query_points = backend._client.query_points

    def fail_on_fusion(**kwargs):
        if kwargs.get("prefetch"):
            raise RuntimeError("fusion unavailable")
        return query_points(**kwargs)

    monkeypatch.setattr(backend._client, "query_points", fail_on_fusion)
    with caplog.at_level("WARNING"):
        assert run_search(backend, method, k=5, source=WANTED) == [WANTED, WANTED]
    assert "falling back" in caplog.text


def test_default_hybrid_search_by_vector_keeps_the_filter():
    """The interface's own fallback, for a backend that does not override it."""
    backend = MagicMock(spec=VectorStoreBackend)
    VectorStoreBackend.hybrid_search_by_vector(backend, [0.1], QUERY, COLLECTION, k=3, source=WANTED)
    assert backend.search_by_vector.call_args.kwargs["source"] == WANTED


def test_bm25_applies_the_allowed_ids_before_the_cut():
    index = BM25Index()
    index.add([f"{name}-{i}" for i, (name, _) in enumerate(TEXTS)], [text for _, text in TEXTS])
    allowed = {f"{WANTED}-0", f"{WANTED}-1"}
    assert not allowed & {doc_id for doc_id, _ in index.search(QUERY, k=2)}
    assert {doc_id for doc_id, _ in index.search(QUERY, k=2, allowed_ids=allowed)} == allowed
    assert index.search(QUERY, k=2, allowed_ids=set()) == []


# ----------------------------------------------------------------------------- query pipeline


@pytest.mark.parametrize(
    "stages, ran",
    [
        ({}, None),
        ({"decomposition_enabled": True}, "decomposed_queries"),
        ({"hyde_enabled": True}, "hyde_used"),
        ({"decomposition_enabled": True, "hyde_enabled": True}, "hyde_used"),
        # A threshold no confidence reaches, so the corrective pass always runs.
        ({"corrective_retrieval_enabled": True, "corrective_retrieval_threshold": 2.0}, "corrective_triggered"),
    ],
)
@pytest.mark.parametrize("use_hybrid", [True, False])
def test_every_pipeline_stage_stays_in_the_document(backend, stages, ran, use_hybrid):
    llm = MagicMock()
    llm.invoke.return_value = '["alpha one", "alpha two"]'
    generator = MagicMock()
    generator.generate.return_value = {"answer": "a", "sources": []}
    orchestrator = QueryOrchestrator(
        retriever=Retriever(backend=backend, collection_name=COLLECTION, use_hybrid=use_hybrid, source=WANTED),
        generator=generator,
        llm=llm,
        embedding=make_embedding(),
        settings=_make_settings(**stages),
    )
    result = orchestrator.run(QUERY)
    assert {doc.metadata["source"] for doc in generator.generate.call_args.kwargs["documents"]} == {WANTED}
    if ran:
        assert result["metadata"][ran]
