import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field


_CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "config"
_DEFAULT_CONFIG = _CONFIG_DIR / "defaults.yaml"


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, preferring override values."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class EmbeddingSettings(BaseModel):
    model_name: str
    type: str
    device: str
    normalize_embeddings: bool
    embed_instruction: str
    query_instruction: str


class RerankerSettings(BaseModel):
    enabled: bool
    model_name: str
    top_k: int


class RetrievalSettings(BaseModel):
    max_top_k: int = Field(ge=1)
    min_score: Optional[float] = Field(ge=0.0, le=1.0)


class HistorySettings(BaseModel):
    max_turns: int = Field(ge=0)
    max_chars: int = Field(ge=0)


class ContextualChunkSettings(BaseModel):
    enabled: bool = False
    max_context_tokens: int = 128
    document_summary_tokens: int = 256


class LateChunkingSettings(BaseModel):
    enabled: bool = False
    model_name: str = "jinaai/jina-embeddings-v2-base-en"
    max_context_tokens: int = 8192
    pooling_strategy: str = "mean"
    batch_by: str = "page"
    file_types: list[str] = ["pdf", "md", "txt"]


class ChunkingSettings(BaseModel):
    chunk_size: int
    chunk_overlap: int
    tokenizer: str
    batch_size: int
    contextual: ContextualChunkSettings = ContextualChunkSettings()
    late_chunking: LateChunkingSettings = LateChunkingSettings()


class ModelSettings(BaseModel):
    default_model_name: str
    default_model_id: str
    default_model_basename: str
    n_ctx: int
    max_tokens: int
    n_batch: int
    n_gpu_layers: int
    cache_dir: str
    max_context_chars: int = 12000


class LLMSettings(BaseModel):
    backend: str
    model: Optional[str]
    base_url: Optional[str]
    api_key: Optional[str]
    temperature: float
    max_tokens: int


class HybridSearchSettings(BaseModel):
    enabled: bool = True
    sparse_encoder: str = "bm25"
    rrf_k: int = 60


class VectorStoreSettings(BaseModel):
    backend: str
    collection_name: str
    persist_directory: Optional[str]
    chroma_anonymized_telemetry: bool
    qdrant_url: str
    qdrant_api_key: Optional[str]
    qdrant_prefer_grpc: bool
    allow_legacy_collections: bool
    hybrid: HybridSearchSettings = HybridSearchSettings()


class UploadSettings(BaseModel):
    max_file_size_mb: int
    allowed_extensions: list[str]


class AuthSettings(BaseModel):
    enabled: bool
    admin_token: Optional[str]
    user_token: Optional[str]


class RateLimitSettings(BaseModel):
    enabled: bool
    max_requests: int
    window_seconds: int


class TelemetrySettings(BaseModel):
    enabled: bool
    log_llm_calls: bool


class AlertingSettings(BaseModel):
    enabled: bool
    error_rate_threshold: float
    memory_rss_mb_threshold: int
    ingest_error_threshold: int
    retrieval_no_source_threshold: int
    window_seconds: int


class ReportingSettings(BaseModel):
    enabled: bool
    interval_seconds: int
    max_snapshots: int


class FeedbackSettings(BaseModel):
    enabled: bool
    db_path: str
    retention_days: int = Field(ge=0)
    store_answer: bool
    store_history: bool
    max_comment_chars: int = Field(ge=1)
    excerpt_chars: int = Field(ge=1)
    provenance_cache_seconds: float = Field(ge=0)
    db_timeout_seconds: float = Field(gt=0)
    writer_queue_size: int = Field(ge=1)
    writer_shutdown_grace_seconds: float = Field(ge=0)
    curation_list_limit: int = Field(ge=1)
    curation_list_max: int = Field(ge=1)


class JudgeSettings(BaseModel):
    max_per_run: int = Field(ge=1)


class AppSettings(BaseModel):
    name: str
    host: str
    port: int
    debug: bool


class QueryPipelineSettings(BaseModel):
    decomposition_enabled: bool = False
    hyde_enabled: bool = False
    corrective_retrieval_enabled: bool = False
    corrective_retrieval_threshold: float = 0.4
    verification_enabled: bool = False
    hyde_cache_size: int = 100
    max_sub_queries: int = 5


class Settings(BaseModel):
    app: AppSettings
    embedding: EmbeddingSettings
    reranker: RerankerSettings
    retrieval: RetrievalSettings
    history: HistorySettings
    chunking: ChunkingSettings
    model: ModelSettings
    llm: LLMSettings
    vectorstore: VectorStoreSettings
    upload: UploadSettings
    auth: AuthSettings
    rate_limit: RateLimitSettings
    telemetry: TelemetrySettings
    alerting: AlertingSettings
    reporting: ReportingSettings
    feedback: FeedbackSettings
    judge: JudgeSettings
    system_prompt: str
    query_pipeline: QueryPipelineSettings = QueryPipelineSettings()


def get_settings(override_path: Optional[str] = None) -> Settings:
    """Load settings from config/defaults.yaml, optionally merged with an override file.

    Override file path can also be set via the DOT_CONFIG_PATH environment variable.
    """
    data = _load_yaml(_DEFAULT_CONFIG)

    override_path = override_path or os.environ.get("DOT_CONFIG_PATH")
    if override_path:
        override_data = _load_yaml(Path(override_path))
        data = _deep_merge(data, override_data)

    return Settings(**data)
