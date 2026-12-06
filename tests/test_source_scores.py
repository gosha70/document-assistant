"""Reranker relevance on sources (R2.4) and min_score (R2.3) across every retrieval path.

The reranker is the real CrossEncoderReranker with a counting fake model, so the
tests exercise its scoring code and can assert how many model calls a request makes.
"""

import math
from unittest.mock import MagicMock, patch

import chromadb
import pytest
import torch
from langchain_core.documents import Document

from src.config.settings import get_settings
from src.rag.chroma_backend import CHROMA_SETTINGS, ChromaBackend
from src.rag.generation import Generator
from src.rag.orchestrator import QueryOrchestrator
from src.rag.reranking import (
    RERANKER_LOGIT_KEY,
    RERANKER_QUERY_KEY,
    RERANKER_SCORE_KEY,
    CrossEncoderReranker,
    NoOpReranker,
    relevance,
)
from src.rag.retrieval import Retriever
from src.rag.vectorstore import VectorStoreBackend

QUERY = "what is the main topic"
FINAL_K = 3
COLLECTION = "scores"
# Raw cross-encoder output per text for QUERY; any other query scores RAW_OTHER.
RAW = {"alpha": 2.0, "beta": -1.0, "gamma": 4.0, "delta": 0.5, "epsilon": -3.0}
RAW_OTHER = 9.0
MANY = ["alpha", "beta", "gamma", "delta", "epsilon"]  # more than FINAL_K: the path reranks
FEW = ["beta", "alpha", "delta"]  # FINAL_K or fewer: the path does not rerank


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CountingModel:
    """Stands in for sentence_transformers.CrossEncoder; records every predict call.

    ``predict`` applies ``activation_fn`` (default: the model's own) like the real one.
    """

    def __init__(self, activation_fn=None):
        self.calls: list[tuple[list[tuple[str, str]], object]] = []
        self.activation_fn = activation_fn or torch.nn.Identity()

    def predict(self, pairs, activation_fn=None):
        pairs = list(pairs)
        self.calls.append((pairs, activation_fn))
        raw = torch.tensor([RAW[text] if query == QUERY else RAW_OTHER for query, text in pairs])
        return (activation_fn or self.activation_fn)(raw).numpy()


def make_reranker(activation_fn=None) -> CrossEncoderReranker:
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker._model_name = "fake-cross-encoder"
    reranker._model = CountingModel(activation_fn)
    return reranker


def docs(texts: list[str]) -> list[Document]:
    return [Document(page_content=t, metadata={"id": t, "source": f"{t}.txt"}) for t in texts]


def make_orchestrator(backend, reranker, *, use_hybrid=True, query_pipeline=None) -> QueryOrchestrator:
    settings = get_settings()
    settings.query_pipeline = settings.query_pipeline.model_copy(update=query_pipeline or {})
    llm = MagicMock()
    llm.invoke.return_value = "an answer"
    retriever = Retriever(
        backend=backend,
        collection_name=COLLECTION,
        reranker=reranker,
        initial_k=20,
        final_k=FINAL_K,
        use_hybrid=use_hybrid,
    )
    embedding = MagicMock()
    embedding.embed_documents.return_value = [[0.1, 0.2]]
    return QueryOrchestrator(
        retriever=retriever,
        generator=Generator(llm=llm, prompt_name="qa"),
        llm=llm,
        embedding=embedding,
        settings=settings,
    )


# ----------------------------------------------------------------------
# Retrieval paths. Each builds an orchestrator whose retrieval yields `texts`.
# ----------------------------------------------------------------------


def dense_path(texts, reranker, tmp_dir):
    backend = MagicMock(spec=VectorStoreBackend)
    backend.search.side_effect = lambda **kw: docs(texts)
    return make_orchestrator(backend, reranker, use_hybrid=False)


def chroma_hybrid_path(texts, reranker, tmp_dir):
    client = chromadb.PersistentClient(path=tmp_dir, settings=CHROMA_SETTINGS)
    collection = client.create_collection(COLLECTION)
    collection.add(
        ids=texts,
        documents=texts,
        embeddings=[[0.1 * (i + 1)] * 8 for i in range(len(texts))],
        metadatas=[{"source": f"{t}.txt"} for t in texts],
    )
    del client
    embedding = MagicMock()
    embedding.model_name = "test"
    lc_embedding = MagicMock()
    lc_embedding.embed_query.return_value = [0.1] * 8
    embedding.get_langchain_embeddings.return_value = lc_embedding
    backend = ChromaBackend(
        embedding=embedding,
        persist_directory=tmp_dir,
        allow_legacy_collections=True,
        hybrid_settings={"enabled": True, "rrf_k": 60},
    )
    return make_orchestrator(backend, reranker, use_hybrid=True)


def qdrant_hybrid_path(texts, reranker, tmp_dir):
    client = MagicMock()
    client.collection_exists.return_value = True
    info = MagicMock()
    info.config.params.vectors = {"dense": MagicMock(size=4)}  # named vectors: the fused path
    client.get_collection.return_value = info
    client.retrieve.return_value = []

    def query_points(**kwargs):
        points = []
        for text in texts:
            point = MagicMock()
            point.id = text
            point.payload = {"page_content": text, "metadata": {"source": f"{text}.txt"}}
            points.append(point)
        result = MagicMock()
        result.points = points
        return result

    client.query_points.side_effect = query_points
    embedding = MagicMock()
    embedding.model_name = "test-model"
    embedding.embed_query.return_value = [0.1] * 4
    with patch("qdrant_client.QdrantClient", return_value=client):
        from src.rag.qdrant_backend import QdrantBackend

        backend = QdrantBackend(
            embedding=embedding,
            url="http://localhost:6333",
            allow_legacy_collections=True,
            hybrid_settings={"enabled": True, "rrf_k": 60},
        )
    orchestrator = make_orchestrator(backend, reranker, use_hybrid=True)
    orchestrator.qdrant_client = client  # for the fused-path assertion
    return orchestrator


def hyde_path(texts, reranker, tmp_dir):
    backend = MagicMock(spec=VectorStoreBackend)
    backend.hybrid_search_by_vector.side_effect = lambda **kw: docs(texts)
    orchestrator = make_orchestrator(backend, reranker, query_pipeline={"hyde_enabled": True})
    return orchestrator


def decomposition_path(texts, reranker, tmp_dir):
    """Two sub-queries each retrieve half of `texts`; the merged list is reranked against QUERY."""
    halves = {"sub one": texts[: (len(texts) + 1) // 2], "sub two": texts[(len(texts) + 1) // 2 :]}
    backend = MagicMock(spec=VectorStoreBackend)
    backend.hybrid_search.side_effect = lambda query, **kw: docs(halves[query])
    return make_orchestrator(backend, reranker, query_pipeline={"decomposition_enabled": True})


PATHS = {
    "dense": dense_path,
    "chroma_hybrid": chroma_hybrid_path,
    "qdrant_hybrid": qdrant_hybrid_path,
    "hyde": hyde_path,
    "decomposition": decomposition_path,
}


@pytest.fixture(autouse=True)
def _patch_llm_query_transforms():
    with (
        patch("src.rag.query_transform.decompose_query", return_value=["sub one", "sub two"]),
        patch("src.rag.query_transform.generate_hypothetical_document", return_value="hypothetical"),
    ):
        yield


def run(orchestrator, **kwargs) -> dict:
    return orchestrator.run(QUERY, **kwargs)


def model_calls(reranker) -> list:
    return reranker._model.calls


@pytest.mark.parametrize("path", PATHS)
def test_default_reports_the_scores_reranking_computed(path, tmp_dir):
    reranker = make_reranker()
    result = run(PATHS[path](MANY, reranker, tmp_dir))

    expected = sorted(MANY, key=lambda t: RAW[t], reverse=True)[:FINAL_K]
    assert [s["file"] for s in result["sources"]] == [f"{t}.txt" for t in expected]
    for source, text in zip(result["sources"], expected):
        assert source["score"] == pytest.approx(sigmoid(RAW[text]))
        assert source["score_type"] == "reranker"


@pytest.mark.parametrize("path", PATHS)
def test_default_without_reranking_makes_no_reranker_call(path, tmp_dir):
    reranker = make_reranker()
    result = run(PATHS[path](FEW, reranker, tmp_dir))

    assert model_calls(reranker) == []
    assert len(result["sources"]) == len(FEW)
    assert all(s["score"] is None and s["score_type"] is None for s in result["sources"])


@pytest.mark.parametrize("path", PATHS)
def test_opt_in_scores_every_source_in_one_call_without_reordering(path, tmp_dir):
    baseline = run(PATHS[path](FEW, make_reranker(), tmp_dir + "/a"))
    reranker = make_reranker()
    result = run(PATHS[path](FEW, reranker, tmp_dir + "/b"), score_sources=True)

    assert [s["file"] for s in result["sources"]] == [s["file"] for s in baseline["sources"]]
    assert len(model_calls(reranker)) == 1
    for source in result["sources"]:
        text = source["file"].removesuffix(".txt")
        assert source["score"] == pytest.approx(sigmoid(RAW[text]))
        assert source["score_type"] == "reranker"


@pytest.mark.parametrize("path", PATHS)
def test_opt_in_after_reranking_adds_no_call(path, tmp_dir):
    default = make_reranker()
    run(PATHS[path](MANY, default, tmp_dir + "/a"))
    opted_in = make_reranker()
    run(PATHS[path](MANY, opted_in, tmp_dir + "/b"), score_sources=True)
    assert len(model_calls(opted_in)) == len(model_calls(default))


def test_qdrant_path_used_server_side_fusion(tmp_dir):
    orchestrator = qdrant_hybrid_path(MANY, make_reranker(), tmp_dir)
    run(orchestrator)
    kwargs = orchestrator.qdrant_client.query_points.call_args.kwargs
    assert type(kwargs["query"]).__name__ == "FusionQuery"


def test_decomposition_sub_query_scores_are_not_reported_for_the_question(tmp_dir):
    """Each sub-query reranks its own candidates; those scores are not relevance to QUERY."""
    backend = MagicMock(spec=VectorStoreBackend)
    backend.hybrid_search.side_effect = lambda query, **kw: docs(["alpha", "beta", "gamma", "delta"])
    reranker = make_reranker()
    orchestrator = make_orchestrator(backend, reranker, query_pipeline={"decomposition_enabled": True})

    default = run(orchestrator)
    assert len(default["sources"]) == FINAL_K  # merged set is FINAL_K: not reranked against QUERY
    assert all(s["score"] is None for s in default["sources"])

    opted_in = run(orchestrator, score_sources=True)
    assert [s["file"] for s in opted_in["sources"]] == [s["file"] for s in default["sources"]]
    for source in opted_in["sources"]:
        assert source["score"] == pytest.approx(sigmoid(RAW[source["file"].removesuffix(".txt")]))


def test_noop_reranker_reports_null_scores_even_when_asked(tmp_dir):
    result = run(dense_path(MANY, NoOpReranker(), tmp_dir), score_sources=True)
    assert result["sources"]
    assert all(s["score"] is None and s["score_type"] is None for s in result["sources"])


def test_min_score_without_a_scoring_reranker_is_refused(tmp_dir):
    with pytest.raises(ValueError, match="min_score"):
        run(dense_path(MANY, NoOpReranker(), tmp_dir), min_score=0.5)


def test_min_score_scores_and_drops_sources_below_it_keeping_order(tmp_dir):
    reranker = make_reranker()
    threshold = sigmoid(0.0)  # keeps alpha (2.0) and delta (0.5), drops beta (-1.0)
    result = run(dense_path(FEW, reranker, tmp_dir), min_score=threshold)

    assert [s["file"] for s in result["sources"]] == ["alpha.txt", "delta.txt"]
    assert all(s["score"] >= threshold for s in result["sources"])
    assert len(model_calls(reranker)) == 1


def test_min_score_that_drops_everything_takes_the_no_documents_path(tmp_dir):
    result = run(dense_path(FEW, make_reranker(), tmp_dir), min_score=0.999)
    assert result["sources"] == []
    assert result["answer"] == "No relevant documents found for your question."


def test_min_score_applies_to_the_stream(tmp_dir):
    orchestrator = dense_path(FEW, make_reranker(), tmp_dir)
    documents, _, get_sources, _ = orchestrator.run_stream(QUERY, min_score=sigmoid(0.0))
    assert [s["file"] for s in get_sources()] == ["alpha.txt", "delta.txt"]
    assert orchestrator.run_stream(QUERY, min_score=0.999)[0] is None


def test_stream_sources_carry_scores(tmp_dir):
    orchestrator = dense_path(FEW, make_reranker(), tmp_dir)
    _, _, get_sources, _ = orchestrator.run_stream(QUERY, score_sources=True)
    assert all(s["score_type"] == "reranker" for s in get_sources())


def test_cross_encoder_requests_raw_scores_with_identity_activation():
    reranker = make_reranker()
    reranker.rerank(QUERY, docs(MANY), top_k=FINAL_K)
    ((_, activation),) = model_calls(reranker)
    assert isinstance(activation, torch.nn.Identity)


def test_a_sigmoid_model_keeps_its_reported_scores_for_confidence_and_ranking():
    """reranker_score stays the model's default output; only relevance uses the raw logit."""
    from src.rag.query_transform import compute_retrieval_confidence

    reranker = make_reranker(torch.nn.Sigmoid())
    documents = docs(MANY)
    reranked = reranker.rerank(QUERY, documents, top_k=FINAL_K)

    for doc in documents:
        assert doc.metadata[RERANKER_SCORE_KEY] == pytest.approx(sigmoid(RAW[doc.page_content]))
        assert doc.metadata[RERANKER_LOGIT_KEY] == pytest.approx(RAW[doc.page_content])
        assert relevance(doc, QUERY) == pytest.approx(sigmoid(RAW[doc.page_content]))
    assert [d.page_content for d in reranked] == sorted(MANY, key=lambda t: RAW[t], reverse=True)[:FINAL_K]

    # The reviewer's case: a Sigmoid-default model with raw output -2.
    single = Document(page_content="beta")
    single.metadata[RERANKER_SCORE_KEY] = float(torch.nn.Sigmoid()(torch.tensor(-2.0)))
    assert compute_retrieval_confidence([single]) == pytest.approx(0.529765, abs=1e-6)


def test_a_sigmoid_model_does_not_change_corrective_retrieval():
    """Corrective retrieval reads reranker_score; with a Sigmoid model it must behave as before."""
    with patch("src.rag.query_transform.generate_hypothetical_document", return_value="hypothetical") as hyde:
        backend = MagicMock(spec=VectorStoreBackend)
        backend.hybrid_search.side_effect = lambda **kw: docs(["epsilon", "beta", "alpha", "delta", "gamma"])
        orchestrator = make_orchestrator(
            backend,
            make_reranker(torch.nn.Sigmoid()),
            query_pipeline={"corrective_retrieval_enabled": True, "corrective_retrieval_threshold": 0.4},
        )
        result = orchestrator.run(QUERY)

    top = sorted(RAW, key=RAW.get, reverse=True)[:FINAL_K]
    expected_confidence = sigmoid(sum(sigmoid(RAW[t]) for t in top) / FINAL_K)
    assert result["metadata"]["retrieval_confidence"] == pytest.approx(expected_confidence)
    assert expected_confidence >= 0.4
    hyde.assert_not_called()


def test_score_annotates_in_place_without_reordering():
    reranker = make_reranker()
    documents = docs(FEW)
    reranker.score(QUERY, documents)
    assert [d.page_content for d in documents] == FEW
    assert [d.metadata[RERANKER_SCORE_KEY] for d in documents] == [RAW[t] for t in FEW]
    assert all(d.metadata[RERANKER_QUERY_KEY] == QUERY for d in documents)


def test_relevance_is_the_sigmoid_for_the_same_query_only():
    doc = Document(page_content="x", metadata={RERANKER_LOGIT_KEY: 2.0, RERANKER_QUERY_KEY: QUERY})
    assert relevance(doc, QUERY) == pytest.approx(sigmoid(2.0))
    assert relevance(doc, "another question") is None
    assert relevance(Document(page_content="x"), QUERY) is None


@pytest.mark.parametrize("raw, expected", [(-1000.0, 0.0), (1000.0, 1.0), (0.0, 0.5)])
def test_relevance_is_stable_at_extreme_logits(raw, expected):
    doc = Document(page_content="x", metadata={RERANKER_LOGIT_KEY: raw, RERANKER_QUERY_KEY: QUERY})
    assert relevance(doc, QUERY) == pytest.approx(expected)


def test_noop_reranker_cannot_score():
    assert NoOpReranker().can_score is False
    with pytest.raises(NotImplementedError):
        NoOpReranker().score(QUERY, docs(FEW))
