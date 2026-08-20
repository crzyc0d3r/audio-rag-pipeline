"""Offline smoke test: runs the full pipeline against in-memory fakes.

No API keys, no network. Verifies transcript parsing, chunking, the
ingest -> ask flow, and prompt construction.

Run with:  python -m pytest tests/ -q   (or)   python tests/test_smoke.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from audio_rag.chunking import chunk_turns
from audio_rag.config import Settings
from audio_rag.generate import build_user_prompt
from audio_rag.pipeline import AudioRAGPipeline
from audio_rag.transcribe import SpeakerTurn, parse_json_v2

# --- fakes -----------------------------------------------------------------


class FakeEmbedder:
    """Deterministic bag-of-words-ish embedding, cosine-comparable."""

    DIM = 32

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        for token in text.lower().split():
            vec[hash(token) % self.DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_document_chunks(self, chunks):
        return [self._embed(c) for c in chunks]

    def embed_query(self, query):
        return self._embed(query)


class FakeStore:
    def __init__(self):
        self.docs = []
        self.index_created = False

    def ensure_search_index(self):
        self.index_created = True

    def upsert_chunks(self, audio_id, chunks, embeddings):
        self.docs = [d for d in self.docs if d["audio_id"] != audio_id]
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            self.docs.append(
                {
                    "audio_id": audio_id,
                    "chunk_index": i,
                    "text": chunk.text,
                    "start": chunk.start,
                    "end": chunk.end,
                    "embedding": emb,
                }
            )
        return len(chunks)

    def search(self, query_embedding, top_k, audio_id=None):
        def cosine(a, b):
            return sum(x * y for x, y in zip(a, b))

        candidates = [
            d for d in self.docs if audio_id is None or d["audio_id"] == audio_id
        ]
        ranked = sorted(
            candidates,
            key=lambda d: cosine(d["embedding"], query_embedding),
            reverse=True,
        )
        return [
            {k: v for k, v in d.items() if k != "embedding"}
            | {"score": cosine(d["embedding"], query_embedding)}
            for d in ranked[:top_k]
        ]


class FakeLLM:
    def answer(self, question, contexts):
        assert contexts, "expected retrieved context"
        return f"({len(contexts)} excerpts) answering: {question}"


def fake_transcriber(_path):
    return [
        SpeakerTurn("S1", 0.0, 4.0, "Welcome everyone to the quarterly pricing review."),
        SpeakerTurn("S2", 4.2, 9.5, "Thanks. I think we should raise the pro tier to forty dollars."),
        SpeakerTurn("S1", 9.7, 14.0, "Raising pricing mid-year worries me, churn could spike."),
        SpeakerTurn("S2", 14.2, 20.0, "The data shows churn stayed flat after the last increase."),
    ]


# --- tests -------------------------------------------------------------------


def test_parse_json_v2_groups_speaker_turns():
    payload = {
        "results": [
            {"type": "word", "start_time": 0.0, "end_time": 0.4,
             "alternatives": [{"content": "Hello", "speaker": "S1"}]},
            {"type": "word", "start_time": 0.5, "end_time": 0.9,
             "alternatives": [{"content": "there", "speaker": "S1"}]},
            {"type": "punctuation", "alternatives": [{"content": ".", "speaker": "S1"}]},
            {"type": "word", "start_time": 1.2, "end_time": 1.6,
             "alternatives": [{"content": "Hi", "speaker": "S2"}]},
        ]
    }
    turns = parse_json_v2(payload)
    assert [t.speaker for t in turns] == ["S1", "S2"]
    assert turns[0].text == "Hello there."
    assert turns[1].text == "Hi"


def test_chunking_respects_size_and_keeps_metadata():
    turns = fake_transcriber(None)
    chunks = chunk_turns(turns, max_chunk_chars=80)
    assert len(chunks) >= 2
    assert all(len(c.text) <= 160 for c in chunks)  # soft bound: one turn per chunk max overflow
    assert chunks[0].start == 0.0
    assert all(c.speakers for c in chunks)


def test_ingest_then_ask_end_to_end():
    settings = Settings(top_k=2, max_chunk_chars=120)
    pipeline = AudioRAGPipeline(
        transcriber=fake_transcriber,
        embedder=FakeEmbedder(),
        store=FakeStore(),
        llm=FakeLLM(),
        settings=settings,
    )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(b"fake-audio-bytes")
        path = tmp.name
    try:
        result = pipeline.ingest(path)
        assert result.num_turns == 4
        assert result.num_chunks >= 1
        answer = pipeline.ask("What was said about churn?", audio_id=result.audio_id)
        assert "answering" in answer.text
        assert answer.contexts
        assert any("churn" in c["text"].lower() for c in answer.contexts)
    finally:
        os.unlink(path)


def test_prompt_includes_timestamps_and_question():
    prompt = build_user_prompt(
        "Who spoke first?",
        [{"text": "[S1] Welcome", "start": 0.0, "end": 4.0}],
    )
    assert "00:00-00:04" in prompt
    assert "Who spoke first?" in prompt


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failures else 0)
