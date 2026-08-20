"""Environment-driven settings for the Audio RAG pipeline.

Every external service is configured through environment variables so that
no secret ever lives in code. Copy `.env.example` to `.env` and fill it in.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # optional: load a local .env file if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str | None = None, required: bool = False) -> str | None:
    value = os.getenv(name, default)
    if required and not value:
        raise RuntimeError(
            f"Missing required environment variable {name!r}. "
            "See .env.example for the full list."
        )
    return value


@dataclass
class Settings:
    """Central configuration object. Values resolve lazily from the environment."""

    # Speechmatics (batch transcription)
    speechmatics_api_key: str | None = field(
        default_factory=lambda: _env("SPEECHMATICS_API_KEY")
    )
    speechmatics_url: str = field(
        default_factory=lambda: _env(
            "SPEECHMATICS_URL", "https://asr.api.speechmatics.com/v2"
        )
    )
    transcription_language: str = field(
        default_factory=lambda: _env("TRANSCRIPTION_LANGUAGE", "en")
    )

    # Voyage AI (contextualized chunk embeddings)
    voyage_api_key: str | None = field(default_factory=lambda: _env("VOYAGE_API_KEY"))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "voyage-context-3")
    )
    embedding_dimension: int = field(
        default_factory=lambda: int(_env("EMBEDDING_DIMENSION", "1024"))
    )

    # MongoDB Atlas (vector store)
    mongodb_uri: str | None = field(default_factory=lambda: _env("MONGODB_URI"))
    mongodb_db: str = field(default_factory=lambda: _env("MONGODB_DB", "audio_rag"))
    mongodb_collection: str = field(
        default_factory=lambda: _env("MONGODB_COLLECTION", "transcript_chunks")
    )
    vector_index_name: str = field(
        default_factory=lambda: _env("VECTOR_INDEX_NAME", "vector_index")
    )

    # OpenRouter (LLM serving)
    openrouter_api_key: str | None = field(
        default_factory=lambda: _env("OPENROUTER_API_KEY")
    )
    openrouter_base_url: str = field(
        default_factory=lambda: _env(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        )
    )
    llm_model: str = field(
        default_factory=lambda: _env("LLM_MODEL", "deepseek/deepseek-v3.2")
    )

    # Retrieval behaviour
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    num_candidates: int = field(
        default_factory=lambda: int(_env("NUM_CANDIDATES", "100"))
    )

    # Chunking behaviour
    max_chunk_chars: int = field(
        default_factory=lambda: int(_env("MAX_CHUNK_CHARS", "1200"))
    )


def get_settings() -> Settings:
    return Settings()
