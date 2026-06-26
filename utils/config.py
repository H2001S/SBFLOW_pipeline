from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    extraction_provider: str = "mineru"
    llm_provider: str = "openrouter"  # "anthropic" or "openrouter"
    anthropic_key: str = ""
    anthropic_api_url: str = "https://api.anthropic.com/v1/messages"
    anthropic_summary_model: str = "claude-sonnet-4-5-20241022"
    anthropic_strategy_model: str = "claude-sonnet-4-5-20241022"
    anthropic_timeout_seconds: int = 120
    openrouter_api_key: str = ""
    openrouter_api_url: str = "https://openrouter.ai/api/v1/chat/completions"
    openrouter_summary_model: str = "anthropic/claude-sonnet-4.5"
    openrouter_strategy_model: str = "anthropic/claude-sonnet-4.5"
    cohere_key: str = ""
    qdrant_url: str = ""
    qdrant_key: str = ""
    supabase_url: str = ""
    supabase_key: str = ""
    mineru_api_url: str = ""
    mineru_backend: str = "pipeline"
    mineru_parse_method: str = "auto"
    mineru_langs: str = "en"
    mineru_formula_enable: bool = True
    mineru_table_enable: bool = True
    mineru_timeout_seconds: int = 300
    mineru_poll_interval_seconds: float = 1.5
    llamaparse_key: str = ""
    supabase_storage_bucket: str = "documents"
    qdrant_vector_size: int = 1024
    supabase_signed_url_ttl: int = 604800
    document_context_chars: int = 18000
    document_relevance_proceed_threshold: float = 75.0
    document_relevance_warn_threshold: float = 45.0
    vision_enabled: bool = True
    anthropic_vision_model: str = "claude-sonnet-4-5-20241022"
    openrouter_vision_model: str = "anthropic/claude-sonnet-4.5"
    vision_max_concurrency: int = 5
    vision_min_image_bytes: int = 1024
    contextual_prefix_enabled: bool = True
    contextual_prefix_max_concurrency: int = 5
    embedding_enabled: bool = True
    cohere_embed_model: str = "embed-v4.0"
    cohere_embed_dimensions: int = 1024
    cohere_embed_batch_size: int = 96
    cohere_api_url: str = "https://api.cohere.com/v2/embed"
    cohere_timeout_seconds: int = 60
    cohere_rerank_model: str = "rerank-v3.5"
    cohere_rerank_api_url: str = "https://api.cohere.com/v2/rerank"
    sparse_embed_model: str = "prithivida/Splade_PP_en_v1"
    sparse_embed_batch_size: int = 32
    eval_enabled: bool = True
    eval_max_attempts: int = 3
    eval_quality_threshold: float = 70.0
    eval_sample_count: int = 10
    eval_min_chunk_chars: int = 50
    anthropic_evaluation_model: str = "claude-haiku-4-5-20251001"
    openrouter_evaluation_model: str = "anthropic/claude-haiku-4.5"
    anthropic_reformulation_model: str = "claude-haiku-4-5-20251001"
    openrouter_reformulation_model: str = "anthropic/claude-haiku-4.5"
    anthropic_routing_model: str = "claude-haiku-4-5-20251001"
    openrouter_routing_model: str = "anthropic/claude-haiku-4.5"
    anthropic_generation_model: str = "claude-sonnet-4-5-20241022"
    openrouter_generation_model: str = "anthropic/claude-sonnet-4.5"
    anthropic_grounding_model: str = "claude-haiku-4-5-20251001"
    openrouter_grounding_model: str = "anthropic/claude-haiku-4.5"
    run_trace_enabled: bool = True
    run_trace_dir: str = "run_traces"
    query_trace_enabled: bool = True
    query_trace_dir: str = "query_traces"
    supabase_jwt_audience: str = "authenticated"

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
