"""Orchestration: ingest an audio file, then answer questions about it.

Components (embedder / store / llm / transcriber) are injected, so the
pipeline can run against fakes in tests and against real services in the
app. `ingest` and `ask` are the only two entry points the UIs need.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Protocol

from .chunking import Chunk, chunk_turns
from .config import Settings
from .transcribe import SpeakerTurn


class Embedder(Protocol):
    def embed_document_chunks(self, chunks: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class VectorStore(Protocol):
    def ensure_search_index(self) -> None: ...

    def upsert_chunks(
        self, audio_id: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> int: ...

    def search(
        self, query_embedding: list[float], top_k: int, audio_id: str | None = None
    ) -> list[dict]: ...


class LLM(Protocol):
    def answer(self, question: str, contexts: list[dict]) -> str: ...


Transcriber = Callable[[str], list[SpeakerTurn]]


@dataclass
class IngestResult:
    audio_id: str
    num_turns: int
    num_chunks: int
    turns: list[SpeakerTurn]


@dataclass
class Answer:
    text: str
    contexts: list[dict]


class AudioRAGPipeline:
    def __init__(
        self,
        transcriber: Transcriber,
        embedder: Embedder,
        store: VectorStore,
        llm: LLM,
        settings: Settings,
    ):
        self._transcriber = transcriber
        self._embedder = embedder
        self._store = store
        self._llm = llm
        self._settings = settings

    # -- ingest -----------------------------------------------------------

    def ingest(self, audio_path: str) -> IngestResult:
        audio_id = file_fingerprint(audio_path)
        turns = self._transcriber(audio_path)
        chunks = chunk_turns(turns, self._settings.max_chunk_chars)
        embeddings = self._embedder.embed_document_chunks([c.text for c in chunks])
        self._store.ensure_search_index()
        self._store.upsert_chunks(audio_id, chunks, embeddings)
        return IngestResult(
            audio_id=audio_id,
            num_turns=len(turns),
            num_chunks=len(chunks),
            turns=turns,
        )

    # -- query ------------------------------------------------------------

    def ask(self, question: str, audio_id: str | None = None) -> Answer:
        query_embedding = self._embedder.embed_query(question)
        contexts = self._store.search(
            query_embedding, top_k=self._settings.top_k, audio_id=audio_id
        )
        text = self._llm.answer(question, contexts)
        return Answer(text=text, contexts=contexts)


def file_fingerprint(path: str) -> str:
    """Stable id for an audio file so re-ingesting replaces, not duplicates."""
    digest = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_default_pipeline(settings: Settings | None = None) -> AudioRAGPipeline:
    """Wire up the real services (requires all API keys to be set)."""
    from .config import get_settings
    from .embeddings import VoyageEmbedder
    from .generate import OpenRouterLLM
    from .transcribe import transcribe_audio
    from .vector_store import AtlasVectorStore

    settings = settings or get_settings()
    return AudioRAGPipeline(
        transcriber=lambda path: transcribe_audio(path, settings),
        embedder=VoyageEmbedder(settings),
        store=AtlasVectorStore(settings),
        llm=OpenRouterLLM(settings),
        settings=settings,
    )
