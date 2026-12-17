"""run_eval gate and dataset checks (specs/rag-feedback-loop R8, AC 9)."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from langchain_core.documents import Document

from eval import curate, run_eval
from eval.run_eval import GATE_FAIL, GATE_INACTIVE, GATE_PASS, evaluate_gate, load_dataset, run_retrieval_eval
from src.utils import feedback_store as fs
from src.utils.feedback_store import FeedbackStore

METRICS = {"recall@5": 0.8, "precision@5": 0.4, "mrr": 0.7, "num_positive_samples": 3}
BASELINE = Path(run_eval.__file__).parent / "baseline_dataset.json"
FEEDBACK_THRESHOLDS = Path(run_eval.__file__).parent / "feedback_thresholds.yaml"


# ----------------------------------------------------------------------------- R8.4 rule order


@pytest.mark.parametrize("thresholds", [{}, None, [], {"retrieval": None}, {"retrieval": {}}, {"other": 1}])
def test_no_thresholds_fails(thresholds):
    gate, lines = evaluate_gate(METRICS, thresholds, 5)
    assert gate == GATE_FAIL and "NO_THRESHOLDS" in lines[0]


@pytest.mark.parametrize("value", ["high", None, True, [0.5]])
def test_non_numeric_threshold_is_invalid(value):
    gate, lines = evaluate_gate(METRICS, {"retrieval": {"mrr": value}}, 5)
    assert gate == GATE_FAIL and "INVALID" in lines[0]


def test_absent_metric_at_zero_is_unavailable_not_inactive():
    gate, lines = evaluate_gate(METRICS, {"retrieval": {"recall@5": 0.0, "negative_rejection_rate": 0.0}}, 5)
    assert gate == GATE_FAIL
    assert lines == ["  UNAVAILABLE  negative_rejection_rate: not reported for this dataset (threshold: 0.0)"]


def test_invalid_is_checked_before_unavailable():
    gate, lines = evaluate_gate(METRICS, {"retrieval": {"nope": "x", "missing": 0.0}}, 5)
    assert gate == GATE_FAIL and lines[0].startswith("  INVALID")


def test_valid_all_zero_is_inactive():
    gate, lines = evaluate_gate(METRICS, {"retrieval": {"recall@5": 0.0, "precision@5": 0, "mrr": 0.0}}, 5)
    assert gate == GATE_INACTIVE and "INACTIVE" in lines[0]


def test_compare_passes_and_fails_per_metric():
    assert evaluate_gate(METRICS, {"retrieval": {"recall@5": 0.5, "mrr": 0.5}}, 5)[0] == GATE_PASS
    gate, lines = evaluate_gate(METRICS, {"retrieval": {"recall@5": 0.5, "mrr": 0.9}}, 5)
    assert gate == GATE_FAIL
    assert lines == ["  PASS  recall@5: 0.8000 (threshold: 0.5)", "  FAIL  mrr: 0.7000 (threshold: 0.9)"]


def test_threshold_keys_follow_the_k_in_use():
    metrics = {"recall@3": 0.9, "precision@3": 0.9, "mrr": 0.9}
    assert evaluate_gate(metrics, {"retrieval": {"recall@5": 0.5, "precision@5": 0.5}}, 3)[0] == GATE_PASS


def test_shipped_threshold_files_are_inactive_templates():
    for path in (FEEDBACK_THRESHOLDS, Path(run_eval.__file__).parent / "thresholds.yaml"):
        assert evaluate_gate(METRICS, yaml.safe_load(path.read_text()), 5)[0] == GATE_INACTIVE


def test_empty_threshold_file_fails(tmp_path):
    empty = tmp_path / "t.yaml"
    empty.write_text("")
    assert evaluate_gate(METRICS, run_eval.load_thresholds(empty), 5)[0] == GATE_FAIL


# ----------------------------------------------------------------------------- degraded retrieval fails


class FixedRetriever:
    def __init__(self, texts):
        self.texts = texts

    def retrieve(self, question):
        return [Document(page_content=t) for t in self.texts]


SAMPLES = [
    {"question": "what is alpha", "contexts": ["alpha is the first letter"], "type": "factual"},
    {"question": "what is beta", "contexts": ["beta is the second letter"], "type": "factual"},
    {"question": "what is omega", "contexts": ["omega is a watch brand"], "type": "negative"},
]
CONFIGURED = {"retrieval": {"recall@5": 0.5, "mrr": 0.5, "negative_rejection_rate": 0.5}}


def test_good_retrieval_passes_configured_thresholds():
    good = FixedRetriever(["alpha is the first letter", "beta is the second letter"])
    assert evaluate_gate(run_retrieval_eval(SAMPLES, good, k=5), CONFIGURED, 5)[0] == GATE_PASS


def test_degraded_retrieval_fails_configured_thresholds():
    degraded = FixedRetriever(["unrelated text about cooking", "omega is a watch brand"])
    metrics = run_retrieval_eval(SAMPLES, degraded, k=5)
    gate, lines = evaluate_gate(metrics, CONFIGURED, 5)
    assert gate == GATE_FAIL
    assert sum(line.startswith("  FAIL") for line in lines) == 3


# ----------------------------------------------------------------------------- R8.2 negative samples


def write_dataset(path, samples, metadata=None):
    path.write_text(json.dumps({"version": "1", "metadata": metadata or {}, "samples": samples}))
    return path


def test_negative_sample_without_distractors_is_rejected(tmp_path, caplog):
    path = write_dataset(
        tmp_path / "d.json", [*SAMPLES, {"question": "what is psi", "contexts": [], "type": "negative"}]
    )
    with pytest.raises(SystemExit) as exc:
        load_dataset(path)
    assert exc.value.code == 1
    assert "Sample 4 ('what is psi') is negative but has no distractor contexts" in caplog.text


def test_baseline_dataset_still_loads():
    data = load_dataset(BASELINE)
    assert all(s["contexts"] for s in data["samples"] if s.get("type") == "negative")


# ----------------------------------------------------------------------------- main(): collection, gate, ephemeral, live


def deterministic_embedding(dim=16):
    """Bag-of-words hashing embedding: texts that share words get similar vectors."""
    import hashlib

    def embed(text):
        vec = [0.0] * dim
        for word in text.lower().split():
            vec[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dim] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    lc = MagicMock()
    lc.embed_documents = lambda texts: [embed(t) for t in texts]
    lc.embed_query = embed
    emb = MagicMock()
    emb.model_name = "hash-test"
    emb.embed_documents = lc.embed_documents
    emb.embed_query = embed
    emb.get_langchain_embeddings.return_value = lc
    return emb


@pytest.fixture
def exported(tmp_path):
    """A real curate export of two reviewed cases for collection ``docs``."""
    db = tmp_path / "feedback.sqlite3"
    store = FeedbackStore(db, timeout=1.0, queue_size=10, retention_days=0)
    provenance = {
        "collection_embedding": {
            "status": "observed",
            "value": {"model_name": "hash-test", "type": "huggingface", "embedding_strategy": "standard"},
        }
    }
    for qid, question, passage in [
        ("q1", "what is alpha", "alpha is the first letter of the greek alphabet"),
        ("q2", "what is beta", "beta is the second letter of the greek alphabet"),
    ]:
        store.insert_query(
            {
                "query_id": qid,
                "created_at": fs.utc_now(),
                "endpoint": "chat",
                "collection_name": "docs",
                "question": question,
                "history_used": False,
                "outcome": "answered",
                "sources": [{"file": "greek.txt", "excerpt": passage}],
                "pipeline": {},
                "provenance": provenance,
            }
        )
        store.set_feedback(qid, "up", None)
    store.close(5.0)
    out = tmp_path / "feedback-docs.json"
    assert curate.main(["--db", str(db), "promote", "q1"]) == 0
    assert curate.main(["--db", str(db), "promote", "q2"]) == 0
    assert curate.main(["--db", str(db), "export", "--collection", "docs", "--out", str(out)]) == 0
    return out


def run_main(argv, tmp_path):
    results = tmp_path / "results"
    with patch.object(sys, "argv", ["run_eval", *argv, "--results-dir", str(results)]):
        try:
            run_eval.main()
            code = 0
        except SystemExit as exc:
            code = exc.code
    files = sorted(results.glob("*.json")) if results.exists() else []
    return code, (json.loads(files[-1].read_text()) if files else None)


@pytest.fixture
def offline_models(monkeypatch, tmp_path):
    """Deterministic embedding, no reranker, Chroma under tmp_path: no model downloads."""
    override = tmp_path / "eval.yaml"
    override.write_text(
        yaml.safe_dump(
            {
                "reranker": {"enabled": False},
                "vectorstore": {"backend": "chroma", "persist_directory": str(tmp_path / "chroma")},
            }
        )
    )
    monkeypatch.setenv("DOT_CONFIG_PATH", str(override))
    emb = deterministic_embedding()
    monkeypatch.setattr(run_eval, "_create_embedding", lambda settings: emb)
    return emb


def test_collection_mismatch_is_refused_before_retrieval(exported, tmp_path):
    with patch.object(run_eval, "build_live_retriever") as build:
        code, results = run_main(["--dataset", str(exported), "--collection", "other"], tmp_path)
    assert code == 1 and results is None
    build.assert_not_called()


def test_sample_collection_mismatch_is_refused(tmp_path):
    path = write_dataset(tmp_path / "d.json", [{**SAMPLES[0], "collection_name": "docs"}])
    with patch.object(run_eval, "build_live_retriever") as build:
        code, _ = run_main(["--dataset", str(path), "--collection", "other"], tmp_path)
    assert code == 1
    build.assert_not_called()


def test_exported_dataset_runs_ephemeral_and_records_the_gate(exported, tmp_path, offline_models, monkeypatch):
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    used = []
    real_build = run_eval.build_ephemeral_collection
    monkeypatch.setattr(
        run_eval, "build_ephemeral_collection", lambda samples, d: used.append(d) or real_build(samples, d)
    )
    code, results = run_main(
        ["--dataset", str(exported), "--thresholds-file", str(FEEDBACK_THRESHOLDS), "--check-thresholds"], tmp_path
    )
    assert code == 0
    assert (results["ephemeral"], results["dataset_collection"], results["gate"]) == (True, "docs", GATE_INACTIVE)
    assert results["retrieval"]["recall@5"] == 1.0
    # Issue #155: the dataset's contexts never land in ./chroma, and the run's own directory is gone.
    assert not (workdir / "chroma").exists()
    assert len(used) == 1 and not Path(used[0]).exists()


def test_exported_dataset_runs_against_its_live_collection(exported, tmp_path, offline_models):
    from src.rag.chroma_backend import ChromaBackend

    backend = ChromaBackend(embedding=offline_models, persist_directory=str(tmp_path / "chroma"))
    backend.store(
        [
            Document(page_content="alpha is the first letter of the greek alphabet", metadata={"source": "greek.txt"}),
            Document(page_content="beta is the second letter of the greek alphabet", metadata={"source": "greek.txt"}),
            Document(page_content="bread is baked in an oven", metadata={"source": "bakery.txt"}),
        ],
        "docs",
    )
    thresholds = tmp_path / "t.yaml"
    thresholds.write_text(yaml.safe_dump({"retrieval": {"recall@5": 0.9}}))
    code, results = run_main(
        [
            "--dataset",
            str(exported),
            "--collection",
            "docs",
            "--thresholds-file",
            str(thresholds),
            "--check-thresholds",
        ],
        tmp_path,
    )
    assert code == 0
    assert (results["ephemeral"], results["collection"], results["gate"]) == (False, "docs", GATE_PASS)

    strict = tmp_path / "strict.yaml"
    strict.write_text(yaml.safe_dump({"retrieval": {"recall@5": 0.9, "negative_rejection_rate": 0.0}}))
    code, results = run_main(
        ["--dataset", str(exported), "--collection", "docs", "--thresholds-file", str(strict), "--check-thresholds"],
        tmp_path,
    )
    assert code == 1 and results["gate"] == GATE_FAIL


def test_include_generation_generates_and_judges_with_the_configured_llm(exported, tmp_path, offline_models, monkeypatch):
    """Issue #153: --include-generation fills results["generation"] from the judge, offline."""
    from types import SimpleNamespace

    prompts = []

    class FakeLLM:
        def invoke(self, prompt):
            prompts.append(prompt)
            if "Score two things" in prompt:
                return SimpleNamespace(content='{"faithfulness": 5, "answer_relevancy": 4}')
            return SimpleNamespace(content="alpha is the first letter")

    monkeypatch.setattr(run_eval, "_create_llm", lambda settings: FakeLLM())
    code, results = run_main(["--dataset", str(exported), "--include-generation"], tmp_path)
    assert code == 0
    generation = results["generation"]
    assert (generation["faithfulness"], generation["answer_relevancy"]) == (1.0, 0.75)
    assert generation["judged"] == generation["num_samples"] - generation["skipped_negative"] > 0
    assert generation["unparsed"] == 0 and generation["judge_prompt_version"] == "1.0"
    assert len(prompts) == 2 * generation["judged"]
