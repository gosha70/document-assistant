"""Eval CLI — retrieval metrics on baseline or live collections.

Builds an ephemeral in-memory Chroma collection from the dataset contexts
(default) or evaluates against a pre-ingested collection (--collection).

Usage:
    poetry run python -m eval.run_eval
    poetry run python -m eval.run_eval --collection my_collection
    poetry run python -m eval.run_eval --include-generation
"""

import argparse
import json
import logging
import sys
import tempfile
import time
import yaml

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from langchain_core.documents import Document

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

_EVAL_DIR = Path(__file__).resolve().parent
_DEFAULT_DATASET = _EVAL_DIR / "baseline_dataset.json"
_DEFAULT_RESULTS_DIR = _EVAL_DIR / "results"
_DEFAULT_THRESHOLDS = _EVAL_DIR / "thresholds.yaml"


def load_thresholds(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


GATE_PASS = "pass"
GATE_FAIL = "fail"
GATE_INACTIVE = "inactive"


def _metric_key(key: str, k: int) -> str:
    """Normalise "recall@5" / "precision@5" to the k actually used."""
    if key.startswith("recall@"):
        return f"recall@{k}"
    if key.startswith("precision@"):
        return f"precision@{k}"
    return key


def evaluate_gate(metrics: dict, thresholds: Any, k: int) -> tuple[str, list[str]]:
    """Apply the threshold gate; returns ``(gate, report lines)``.

    The first rule that applies decides (specs/rag-feedback-loop R8.4):
    no thresholds -> fail; a non-numeric threshold -> fail; a configured metric the run did
    not report -> fail, whatever its threshold; every threshold 0.0 -> inactive; else compare.
    """
    retrieval = thresholds.get("retrieval") if isinstance(thresholds, dict) else None
    if not isinstance(retrieval, dict) or not retrieval:
        return GATE_FAIL, ["  NO_THRESHOLDS  no retrieval thresholds configured: a gate that measures nothing fails"]

    invalid = [key for key, value in retrieval.items() if isinstance(value, bool) or not isinstance(value, (int, float))]
    if invalid:
        return GATE_FAIL, [f"  INVALID  {key}: {retrieval[key]!r} is not a number" for key in invalid]

    unavailable = [key for key in retrieval if metrics.get(_metric_key(key, k)) is None]
    if unavailable:
        return GATE_FAIL, [
            f"  UNAVAILABLE  {_metric_key(key, k)}: not reported for this dataset (threshold: {retrieval[key]})"
            for key in unavailable
        ]

    if all(value == 0 for value in retrieval.values()):
        return GATE_INACTIVE, [
            f"  INACTIVE  every threshold is 0.0 ({', '.join(_metric_key(key, k) for key in retrieval)}): "
            "nothing is gated until the thresholds are raised"
        ]

    lines = []
    passed = True
    for key, minimum in retrieval.items():
        actual_key = _metric_key(key, k)
        value = metrics[actual_key]
        ok = value >= minimum
        passed = passed and ok
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {actual_key}: {value:.4f} (threshold: {minimum})")
    return (GATE_PASS if passed else GATE_FAIL), lines


def load_dataset(path: Path) -> dict:
    with open(path) as f:
        data = json.load(f)
    samples = data.get("samples", [])
    if not samples:
        logger.error("Dataset has no samples")
        sys.exit(1)
    # A negative sample scores as "rejected" when none of its distractors is retrieved, so one
    # without distractors would always pass: refuse it (specs/rag-feedback-loop R8.2).
    for i, sample in enumerate(samples, 1):
        if sample.get("type") == "negative" and not sample.get("contexts"):
            logger.error(f"Sample {i} ({sample.get('question', '')[:60]!r}) is negative but has no distractor contexts")
            sys.exit(1)
    logger.info(f"Loaded {len(samples)} samples from {path.name}")
    return data


def _recall_at_k(retrieved_texts: list[str], relevant_texts: list[str], k: int) -> float:
    """Fraction of relevant texts found in top-k retrieved results."""
    if not relevant_texts:
        return 0.0
    top_k = retrieved_texts[:k]
    hits = sum(1 for r in relevant_texts if any(r in t or t in r for t in top_k))
    return hits / len(relevant_texts)


def _precision_at_k(retrieved_texts: list[str], relevant_texts: list[str], k: int) -> float:
    """Fraction of top-k retrieved results that are relevant."""
    top_k = retrieved_texts[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for t in top_k if any(r in t or t in r for r in relevant_texts))
    return hits / len(top_k)


def _mrr(retrieved_texts: list[str], relevant_texts: list[str]) -> float:
    """Mean Reciprocal Rank — 1/(rank of first relevant result)."""
    for i, t in enumerate(retrieved_texts):
        if any(r in t or t in r for r in relevant_texts):
            return 1.0 / (i + 1)
    return 0.0


def _create_embedding(settings):
    """Create embedding adapter from settings (same logic as src.api.main)."""
    embedding_type = settings.embedding.type
    if embedding_type == "instructor":
        from src.rag.embeddings import InstructorEmbeddingAdapter

        return InstructorEmbeddingAdapter(
            model_name=settings.embedding.model_name,
            embed_instruction=settings.embedding.embed_instruction,
            query_instruction=settings.embedding.query_instruction,
            device=settings.embedding.device,
            normalize_embeddings=settings.embedding.normalize_embeddings,
        )
    elif embedding_type == "huggingface":
        from src.rag.embeddings import HuggingFaceEmbeddingAdapter

        return HuggingFaceEmbeddingAdapter(
            model_name=settings.embedding.model_name,
            device=settings.embedding.device,
            normalize_embeddings=settings.embedding.normalize_embeddings,
        )
    else:
        raise ValueError(f"Unknown embedding type: '{embedding_type}'")


def _create_backend(settings, embedding):
    """Create vectorstore backend from settings (same logic as src.api.main)."""
    backend_type = settings.vectorstore.backend
    hybrid_cfg = {
        "enabled": settings.vectorstore.hybrid.enabled,
        "sparse_encoder": settings.vectorstore.hybrid.sparse_encoder,
        "rrf_k": settings.vectorstore.hybrid.rrf_k,
    }

    if backend_type == "chroma":
        from src.rag.chroma_backend import ChromaBackend

        return ChromaBackend(
            embedding=embedding,
            persist_directory=settings.vectorstore.persist_directory,
            embedding_type=settings.embedding.type,
            allow_legacy_collections=settings.vectorstore.allow_legacy_collections,
            hybrid_settings=hybrid_cfg,
        )
    elif backend_type == "qdrant":
        from src.rag.qdrant_backend import QdrantBackend

        return QdrantBackend(
            embedding=embedding,
            url=settings.vectorstore.qdrant_url,
            api_key=settings.vectorstore.qdrant_api_key,
            prefer_grpc=settings.vectorstore.qdrant_prefer_grpc,
            embedding_type=settings.embedding.type,
            allow_legacy_collections=settings.vectorstore.allow_legacy_collections,
            hybrid_settings=hybrid_cfg,
        )
    else:
        raise ValueError(f"Unknown vectorstore backend: '{backend_type}'")


def _create_reranker(settings):
    """Create the reranker based on config (same logic as src.api.main)."""
    if not settings.reranker.enabled:
        return None
    from src.rag.reranking import CrossEncoderReranker

    return CrossEncoderReranker(model_name=settings.reranker.model_name)


def _migrate_legacy_collections(backend, settings):
    """Stamp provenance on legacy collections (same logic as lifespan in main.py)."""
    try:
        for col in backend.list_collections():
            name = col["name"]
            if backend.get_embedding_provenance(name) is None:
                backend._set_provenance(name)
                logger.info(f"Migrated legacy collection '{name}' — stamped provenance")
    except Exception as e:
        logger.warning(f"Legacy collection migration check failed: {e}")


def build_ephemeral_collection(samples: list[dict], persist_directory: str) -> tuple:
    """Build a throwaway Chroma collection from dataset contexts under ``persist_directory``.

    The caller owns the directory and removes it after the run. Without an explicit directory
    Chroma would persist under ./chroma, the engine's default store, and keep the dataset's
    contexts (real excerpts, for a feedback dataset) after the run (issue #155).

    Returns (backend, collection_name, retriever).
    """
    from src.config.settings import get_settings
    from src.rag.chroma_backend import ChromaBackend
    from src.rag.reranking import NoOpReranker
    from src.rag.retrieval import Retriever

    settings = get_settings()
    embedding = _create_embedding(settings)
    reranker = _create_reranker(settings) or NoOpReranker()
    collection_name = f"eval_ephemeral_{int(time.time())}"

    backend = ChromaBackend(
        embedding=embedding,
        persist_directory=persist_directory,
    )

    # Collect unique context chunks across all samples
    chunks: list[Document] = []
    seen: set[str] = set()
    for sample in samples:
        for ctx in sample.get("contexts", []):
            if ctx not in seen:
                seen.add(ctx)
                chunks.append(Document(page_content=ctx, metadata={"source": "eval_dataset"}))

    logger.info(f"Ingesting {len(chunks)} unique context chunks into ephemeral collection '{collection_name}'")
    backend.store(chunks, collection_name)

    retriever = Retriever(
        backend=backend,
        collection_name=collection_name,
        reranker=reranker,
        initial_k=20,
        final_k=settings.reranker.top_k,
        use_hybrid=False,  # ephemeral Chroma — dense only
    )
    return backend, collection_name, retriever


def build_live_retriever(collection_name: str) -> tuple:
    """Build a retriever against an existing collection.

    Creates the backend directly from settings, then runs the same legacy
    collection migration that the app lifespan performs at startup.
    """
    from src.config.settings import get_settings
    from src.rag.reranking import NoOpReranker
    from src.rag.retrieval import Retriever

    settings = get_settings()
    embedding = _create_embedding(settings)
    backend = _create_backend(settings, embedding)
    reranker = _create_reranker(settings) or NoOpReranker()

    # Mirror the app lifespan: auto-migrate legacy collections
    _migrate_legacy_collections(backend, settings)

    retriever = Retriever(
        backend=backend,
        collection_name=collection_name,
        reranker=reranker,
        initial_k=20,
        final_k=settings.reranker.top_k,
        use_hybrid=settings.vectorstore.hybrid.enabled,
    )
    return backend, collection_name, retriever


def run_retrieval_eval(
    samples: list[dict],
    retriever,
    k: int = 5,
    orchestrator=None,
) -> dict:
    """Run retrieval metrics across all samples.

    When an orchestrator is provided, retrieval goes through the orchestrator's
    pipeline (decomposition, HyDE, corrective) instead of the raw retriever.

    Negative samples (type="negative") are excluded from recall/precision/MRR
    because their contexts are intentional distractors with no correct answer.
    They are scored separately: a negative sample is "rejected" correctly when
    none of its distractor contexts appear in the top-k results.
    """
    recalls = []
    precisions = []
    mrrs = []
    negative_total = 0
    negative_rejected = 0
    orchestrator_metadata = []

    for i, sample in enumerate(samples):
        question = sample["question"]
        is_negative = sample.get("type") == "negative"

        if orchestrator is not None:
            meta: dict = {}
            docs = orchestrator._retrieve(question, meta)
            orchestrator_metadata.append(meta)
        else:
            docs = retriever.retrieve(question)
        retrieved_texts = [doc.page_content for doc in docs]

        if is_negative:
            # For negatives, success = NOT retrieving the distractor contexts
            negative_total += 1
            distractors = sample.get("contexts", [])
            hit = any(any(d in t or t in d for d in distractors) for t in retrieved_texts[:k])
            if not hit:
                negative_rejected += 1
            logger.debug(f"  [{i + 1}/{len(samples)}] negative — rejected={not hit}")
        else:
            relevant = sample.get("contexts", [])
            r = _recall_at_k(retrieved_texts, relevant, k)
            p = _precision_at_k(retrieved_texts, relevant, k)
            m = _mrr(retrieved_texts, relevant)

            recalls.append(r)
            precisions.append(p)
            mrrs.append(m)

            logger.debug(f"  [{i + 1}/{len(samples)}] recall@{k}={r:.2f} precision@{k}={p:.2f} mrr={m:.2f}")

    result: dict[str, Any] = {
        f"recall@{k}": sum(recalls) / len(recalls) if recalls else 0,
        f"precision@{k}": sum(precisions) / len(precisions) if precisions else 0,
        "mrr": sum(mrrs) / len(mrrs) if mrrs else 0,
        "num_positive_samples": len(recalls),
    }
    if negative_total > 0:
        result["negative_rejection_rate"] = negative_rejected / negative_total
        result["num_negative_samples"] = negative_total

    # Summarise orchestrator pipeline usage across samples
    if orchestrator_metadata:
        result["orchestrator_stats"] = {
            "decomposition_count": sum(1 for m in orchestrator_metadata if len(m.get("decomposed_queries", [])) > 1),
            "hyde_used_count": sum(1 for m in orchestrator_metadata if m.get("hyde_used")),
            "corrective_triggered_count": sum(1 for m in orchestrator_metadata if m.get("corrective_triggered")),
        }

    return result


def run_generation_eval(
    samples: list[dict],
    retriever,
    generator,
    judge_llm,
    *,
    max_samples: int,
    judge_name: str,
) -> dict:
    """Answer quality (issue #153): generate an answer per sample, then grade it with the judge rubric.

    Negative samples are skipped (their contexts are distractors, so no answer is expected to be
    faithful to them), and at most ``max_samples`` (``judge.max_per_run``) are generated and graded:
    each costs two LLM calls. Scores are means of the normalised 1-5 rubric scores, in [0, 1].
    """
    from src.rag.judge import judge_answer, judge_prompt_version

    positives = [s for s in samples if s.get("type") != "negative"]
    chosen = positives[:max_samples]
    if len(positives) > len(chosen):
        logger.warning(f"Generation eval graded {len(chosen)} of {len(positives)} samples (judge.max_per_run)")
    faithfulness: list[float] = []
    relevancy: list[float] = []
    unparsed = failed = 0
    for sample in chosen:
        question = sample["question"]
        try:
            docs = retriever.retrieve(question)
            answer = generator.generate(question, docs)["answer"]
            judgment = judge_answer(question, answer, [doc.page_content for doc in docs], judge_llm)
        except Exception as e:  # one failed call must not discard the run (and its retrieval metrics)
            logger.warning(f"Generation eval failed for one sample ({type(e).__name__}: {e})")
            failed += 1
            continue
        if judgment is None:
            unparsed += 1
            continue
        faithfulness.append(judgment.faithfulness)
        relevancy.append(judgment.answer_relevancy)
    return {
        "faithfulness": sum(faithfulness) / len(faithfulness) if faithfulness else None,
        "answer_relevancy": sum(relevancy) / len(relevancy) if relevancy else None,
        "num_samples": len(samples),
        "judged": len(faithfulness),
        "unparsed": unparsed,
        "failed": failed,
        "skipped_negative": len(samples) - len(positives),
        "skipped_over_cap": len(positives) - len(chosen),
        "max_per_run": max_samples,
        "judge": judge_name,
        "judge_prompt_version": judge_prompt_version(),
    }


def save_results(results: dict, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = results_dir / f"{ts}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {path}")
    return path


def _build_orchestrator(retriever, settings, embedding):
    """Build a QueryOrchestrator wrapping the given retriever."""
    from src.rag.orchestrator import QueryOrchestrator
    from src.rag.generation import Generator

    llm = _create_llm(settings)
    generator = Generator(
        llm=llm,
        system_prompt=settings.system_prompt,
        prompt_name="qa",
    )
    return QueryOrchestrator(
        retriever=retriever,
        generator=generator,
        llm=llm,
        embedding=embedding,
        settings=settings,
    )


def _create_llm(settings):
    """Create LLM from settings (mirrors src.api.main._create_llm)."""
    backend = settings.llm.backend

    if backend == "openai":
        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": settings.llm.model,
            "temperature": settings.llm.temperature,
            "max_tokens": settings.llm.max_tokens,
        }
        if settings.llm.base_url:
            kwargs["base_url"] = settings.llm.base_url
        if settings.llm.api_key:
            kwargs["api_key"] = settings.llm.api_key
        return ChatOpenAI(**kwargs)

    elif backend == "ollama":
        from langchain_openai import ChatOpenAI

        base_url = settings.llm.base_url or "http://localhost:11434/v1"
        model = settings.llm.model or "llama3.2"
        return ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=settings.llm.api_key or "ollama",
            temperature=settings.llm.temperature,
            max_tokens=settings.llm.max_tokens,
        )

    else:
        raise ValueError(f"Orchestrator eval requires 'openai' or 'ollama' LLM backend, got '{backend}'")


def main():
    parser = argparse.ArgumentParser(description="Document Assistant eval harness")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_DEFAULT_DATASET,
        help="Path to evaluation dataset JSON",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Evaluate against a pre-ingested collection (skip ephemeral build)",
    )
    parser.add_argument(
        "--include-generation",
        action="store_true",
        help="Also generate answers and grade them with the LLM judge (faithfulness, answer relevancy); "
        "at most judge.max_per_run samples, two LLM calls each",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_DEFAULT_RESULTS_DIR,
        help="Directory for result JSON files",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="k value for recall@k and precision@k",
    )

    # Orchestrator feature flags
    parser.add_argument(
        "--decomposition",
        action="store_true",
        help="Enable query decomposition",
    )
    parser.add_argument(
        "--hyde",
        action="store_true",
        help="Enable HyDE (Hypothetical Document Embeddings)",
    )
    parser.add_argument(
        "--corrective",
        action="store_true",
        help="Enable corrective re-retrieval on low confidence",
    )
    parser.add_argument(
        "--verification",
        action="store_true",
        help="Enable answer verification against sources",
    )
    parser.add_argument(
        "--full-pipeline",
        action="store_true",
        help="Enable all orchestrator features",
    )
    parser.add_argument(
        "--check-thresholds",
        action="store_true",
        help="Compare metrics against thresholds in eval/thresholds.yaml; exit 1 if any fail",
    )
    parser.add_argument(
        "--thresholds-file",
        type=Path,
        default=_DEFAULT_THRESHOLDS,
        help="Path to thresholds YAML file",
    )

    args = parser.parse_args()

    data = load_dataset(args.dataset)
    samples = data["samples"]
    dataset_collection = (data.get("metadata") or {}).get("collection")

    if args.collection:
        # A dataset exported for one collection is only meaningful against that collection (R8.3).
        mismatched = sorted(
            {s["collection_name"] for s in samples if s.get("collection_name") not in (None, args.collection)}
        )
        if dataset_collection not in (None, args.collection) or mismatched:
            logger.error(
                f"Dataset was built for collection {dataset_collection or mismatched}, not {args.collection!r}"
            )
            sys.exit(1)

        logger.info(f"Evaluating against existing collection: {args.collection}")
        backend, col_name, retriever = build_live_retriever(args.collection)
    else:
        logger.info("Building ephemeral collection from dataset contexts")
        # Removed when this object is cleaned up: at the end of main() or at interpreter exit.
        ephemeral_dir = tempfile.TemporaryDirectory(prefix="eval_ephemeral_")
        backend, col_name, retriever = build_ephemeral_collection(samples, ephemeral_dir.name)

    # Apply orchestrator feature flags to settings
    orchestrator = None
    any_orchestrator_flag = (
        args.decomposition or args.hyde or args.corrective or args.verification or args.full_pipeline
    )

    if any_orchestrator_flag:
        from src.config.settings import get_settings

        settings = get_settings()
        qp = settings.query_pipeline
        if args.full_pipeline or args.decomposition:
            qp.decomposition_enabled = True
        if args.full_pipeline or args.hyde:
            qp.hyde_enabled = True
        if args.full_pipeline or args.corrective:
            qp.corrective_retrieval_enabled = True
        if args.full_pipeline or args.verification:
            qp.verification_enabled = True

        embedding = _create_embedding(settings)
        orchestrator = _build_orchestrator(retriever, settings, embedding)

        enabled = [
            f
            for f, v in [
                ("decomposition", qp.decomposition_enabled),
                ("hyde", qp.hyde_enabled),
                ("corrective", qp.corrective_retrieval_enabled),
                ("verification", qp.verification_enabled),
            ]
            if v
        ]
        logger.info(f"Orchestrator features enabled: {', '.join(enabled)}")

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset),
        "collection": col_name,
        "ephemeral": args.collection is None,
        "dataset_version": data.get("version"),
        "dataset_collection": dataset_collection,
    }

    if any_orchestrator_flag:
        results["orchestrator_features"] = {
            "decomposition": qp.decomposition_enabled,
            "hyde": qp.hyde_enabled,
            "corrective": qp.corrective_retrieval_enabled,
            "verification": qp.verification_enabled,
        }

    logger.info(f"Running retrieval eval (k={args.k})...")
    results["retrieval"] = run_retrieval_eval(
        samples,
        retriever,
        k=args.k,
        orchestrator=orchestrator if any_orchestrator_flag else None,
    )
    logger.info(
        f"Retrieval: recall@{args.k}={results['retrieval'][f'recall@{args.k}']:.3f} "
        f"precision@{args.k}={results['retrieval'][f'precision@{args.k}']:.3f} "
        f"mrr={results['retrieval']['mrr']:.3f}"
    )

    if args.include_generation:
        from src.config.settings import get_settings
        from src.rag.generation import QA_PROMPT_NAME, Generator

        settings = get_settings()
        llm = _create_llm(settings)
        generator = Generator(llm=llm, system_prompt=settings.system_prompt, prompt_name=QA_PROMPT_NAME)
        logger.info(f"Running generation eval (at most {settings.judge.max_per_run} samples, 2 LLM calls each)...")
        results["generation"] = run_generation_eval(
            samples,
            retriever,
            generator,
            llm,
            max_samples=settings.judge.max_per_run,
            judge_name=f"{settings.llm.backend}/{settings.llm.model or 'default'}",
        )
        generation = results["generation"]
        logger.info(
            f"Generation: faithfulness={generation['faithfulness']} answer_relevancy={generation['answer_relevancy']} "
            f"(judged {generation['judged']}, unparsed {generation['unparsed']}, failed {generation['failed']})"
        )

    gate_lines: list[str] = []
    if args.check_thresholds:
        results["gate"], gate_lines = evaluate_gate(
            results["retrieval"], load_thresholds(args.thresholds_file), args.k
        )

    path = save_results(results, args.results_dir)
    print(f"\nResults: {path}")

    if args.check_thresholds:
        print("\nThreshold check:")
        for line in gate_lines:
            print(line)
        if results["gate"] == GATE_FAIL:
            logger.error("Threshold gate failed")
            sys.exit(1)
        if results["gate"] == GATE_INACTIVE:
            print("Gate inactive: no metric is gated.")
        else:
            print("All thresholds passed.")


if __name__ == "__main__":
    main()
