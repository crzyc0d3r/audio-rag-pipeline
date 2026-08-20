"""Turn speaker turns into retrieval chunks.

Chunks respect speaker-turn boundaries where possible: consecutive turns are
packed together until `max_chunk_chars` is reached, and an oversized single
turn is split on sentence-ish boundaries. Each chunk keeps speaker and
timestamp metadata so answers can cite who said what, and when.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .transcribe import SpeakerTurn


@dataclass
class Chunk:
    text: str
    speakers: list[str]
    start: float
    end: float

    def as_metadata(self) -> dict:
        return {
            "speakers": self.speakers,
            "start": self.start,
            "end": self.end,
        }


def chunk_turns(turns: list[SpeakerTurn], max_chunk_chars: int = 1200) -> list[Chunk]:
    chunks: list[Chunk] = []
    buffer: list[SpeakerTurn] = []
    size = 0

    def flush() -> None:
        nonlocal buffer, size
        if buffer:
            chunks.append(
                Chunk(
                    text="\n".join(f"[{t.speaker}] {t.text}" for t in buffer),
                    speakers=sorted({t.speaker for t in buffer}),
                    start=buffer[0].start,
                    end=buffer[-1].end,
                )
            )
            buffer, size = [], 0

    for turn in turns:
        pieces = (
            [turn]
            if len(turn.text) <= max_chunk_chars
            else _split_long_turn(turn, max_chunk_chars)
        )
        for piece in pieces:
            if size + len(piece.text) > max_chunk_chars:
                flush()
            buffer.append(piece)
            size += len(piece.text)

    flush()
    return chunks


def _split_long_turn(turn: SpeakerTurn, max_chunk_chars: int) -> list[SpeakerTurn]:
    """Split one very long turn on sentence boundaries, keeping metadata."""
    sentences = re.split(r"(?<=[.!?])\s+", turn.text)
    pieces: list[SpeakerTurn] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chunk_chars:
            pieces.append(
                SpeakerTurn(turn.speaker, turn.start, turn.end, current.strip())
            )
            current = ""
        current += sentence + " "
    if current.strip():
        pieces.append(SpeakerTurn(turn.speaker, turn.start, turn.end, current.strip()))
    return pieces or [turn]
