"""Runtime settings, read from environment variables only.

Secrets (database password, AWS keys) arrive through docker compose `env_file`
at run time. Nothing here has a secret default, so a missing secret fails at
startup instead of silently connecting with a baked-in value.

Two model providers, picked with LLM_PROVIDER:
  bedrock (default)  Amazon Nova Lite + Titan embeddings on AWS Bedrock (needs AWS keys)
  ollama             a local model served by Ollama, e.g. on your Mac (no AWS account needed)
"""
import re
from functools import lru_cache
from typing import Literal

from psycopg.conninfo import make_conninfo
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False)

    # PostgreSQL (service name, container port)
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "invoice_auditor"
    postgres_user: str
    postgres_password: str

    # Other services, addressed by compose service name
    redis_url: str = "redis://redis:6379/0"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "invoice_chunks"
    erp_base_url: str = "http://mock-erp:8000"  # container port, NOT host port 8001
    erp_timeout_seconds: float = 10.0

    # Files
    incoming_dir: str = "/app/data/incoming"
    reports_dir: str = "/app/data/reports"
    rules_path: str = "/app/config/rules.yaml"
    prompts_path: str = "/app/config/prompts.yaml"

    # Watcher
    enable_watcher: bool = True
    poll_interval_seconds: float = 5.0
    file_settle_seconds: float = 2.0  # ignore files still being copied

    # Models, called through LiteLLM. LLM_MODEL is the one LLM used for everything (translation, field
    # parsing, report summaries, RAG); the three overrides below default to it.
    llm_provider: Literal["bedrock", "ollama"] = "bedrock"
    llm_model: str | None = None          # bedrock: amazon.nova-lite-v1:0   ollama: qwen2.5:7b
    reasoning_model: str | None = None    # optional override for parsing + summaries
    translation_model: str | None = None  # optional override for translation
    rag_model: str | None = None          # optional override for RAG answers
    embedding_model: str | None = None    # bedrock: amazon.titan-embed-text-v2:0   ollama: bge-m3
    embedding_dim: int | None = None      # 1024 for both defaults; must match the embedding model
    llm_timeout_seconds: float | None = None  # bedrock 90 s; ollama 300 s (a laptop is slower, first call loads the model)
    llm_cache_ttl_seconds: int = 7 * 24 * 3600

    # Ollama only. From a container, the Mac itself is host.docker.internal (Docker Desktop).
    ollama_base_url: str = "http://host.docker.internal:11434"
    ollama_num_ctx: int = 8192            # Ollama's default window is small and silently cuts long invoices
    ollama_keep_alive: str = "30m"        # keep the model in memory between invoices

    # OCR
    ocr_languages: str = "eng+spa+deu"
    ocr_dpi: int = 300
    pdf_min_text_chars: int = 30  # below this a PDF is treated as scanned

    # Translation / chunking for the index node
    translation_chunk_chars: int = 2500
    rag_chunk_chars: int = 800
    rag_chunk_overlap: int = 100

    # RAG question answering
    rag_top_k: int = 6
    rag_score_threshold: float = 0.7   # show the answer only if the RAG triad average is above this
    rag_max_retries: int = 3           # extra retrieve/generate rounds after the first
    embedding_cache_ttl_seconds: int = 30 * 24 * 3600

    startup_dependency_timeout: int = 60
    log_level: str = "INFO"

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _provider_lowercase(cls, value: str) -> str:
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _resolve_models(self) -> "Settings":
        """Fill provider defaults and make sure LiteLLM routes every model to the chosen provider."""
        defaults = PROVIDER_DEFAULTS[self.llm_provider]
        chat = CHAT_PREFIX[self.llm_provider]

        self.llm_model = with_prefix(self.llm_model or defaults["llm_model"], chat)
        self.reasoning_model = with_prefix(self.reasoning_model or self.llm_model, chat)
        self.translation_model = with_prefix(self.translation_model or self.llm_model, chat)
        self.rag_model = with_prefix(self.rag_model or self.llm_model, chat)
        self.embedding_model = with_prefix(self.embedding_model or defaults["embedding_model"],
                                           EMBEDDING_PREFIX[self.llm_provider])
        self.embedding_dim = self.embedding_dim or defaults["embedding_dim"]
        self.llm_timeout_seconds = self.llm_timeout_seconds or defaults["llm_timeout_seconds"]
        self.ollama_base_url = self.ollama_base_url.rstrip("/")
        return self

    @property
    def collection_name(self) -> str:
        """Qdrant collection for the current embedding model, e.g. invoice_chunks__bge-m3.

        Vectors from different embedding models cannot be compared, so switching models (Bedrock <-> Ollama)
        switches to that model's own collection instead of mixing vectors in one.
        """
        model = self.embedding_model.split("/", 1)[-1].removesuffix(":latest")
        return f"{self.qdrant_collection}__{re.sub(r'[^A-Za-z0-9.-]+', '-', model).strip('-')}"

    @property
    def postgres_conninfo(self) -> str:
        return make_conninfo(
            host=self.postgres_host,
            port=self.postgres_port,
            dbname=self.postgres_db,
            user=self.postgres_user,
            password=self.postgres_password,
        )


PROVIDER_DEFAULTS = {
    "bedrock": {"llm_model": "amazon.nova-lite-v1:0", "embedding_model": "amazon.titan-embed-text-v2:0",
                "embedding_dim": 1024, "llm_timeout_seconds": 90.0},
    "ollama": {"llm_model": "qwen2.5:7b", "embedding_model": "bge-m3",
               "embedding_dim": 1024, "llm_timeout_seconds": 300.0},
}
# LiteLLM routes on the prefix: bedrock/... -> AWS Bedrock, ollama_chat/... -> Ollama /api/chat,
# ollama/... -> Ollama /api/embed for embeddings.
CHAT_PREFIX = {"bedrock": "bedrock/", "ollama": "ollama_chat/"}
EMBEDDING_PREFIX = {"bedrock": "bedrock/", "ollama": "ollama/"}
KNOWN_PREFIXES = ("bedrock/", "ollama/", "ollama_chat/")


def with_prefix(model: str, prefix: str) -> str:
    """'qwen2.5:7b' -> 'ollama_chat/qwen2.5:7b'; 'amazon.nova-lite-v1:0' -> 'bedrock/amazon.nova-lite-v1:0'.

    A model that already names a provider is left alone, so LLM_MODEL=bedrock/... or ollama_chat/... also works.
    """
    model = model.strip()
    if model.startswith(KNOWN_PREFIXES):
        return model
    if prefix == "bedrock/" and "/" in model:  # e.g. bedrock/converse/..., or another LiteLLM provider on purpose
        return model
    return prefix + model


def ollama_name(model: str) -> str:
    """LiteLLM model id -> the name Ollama knows ('ollama_chat/qwen2.5:7b' -> 'qwen2.5:7b')."""
    for prefix in ("ollama_chat/", "ollama/"):
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


@lru_cache
def get_settings() -> Settings:
    return Settings()
