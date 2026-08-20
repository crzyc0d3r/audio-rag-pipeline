"""Speaker-attributed audio transcription via the Speechmatics batch API.

Speechmatics handles messy real-world audio (accents, noise, overlapping
speakers) and returns word-level results with speaker labels when
diarization is enabled. This module submits a batch job, waits for it to
finish, and normalizes the `json-v2` payload into a list of speaker turns:

    [{"speaker": "S1", "start": 0.42, "end": 7.9, "text": "..."}, ...]
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings


@dataclass
class SpeakerTurn:
    speaker: str
    start: float
    end: float
    text: str

    def as_dict(self) -> dict:
        return {
            "speaker": self.speaker,
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }


def transcribe_audio(audio_path: str, settings: Settings) -> list[SpeakerTurn]:
    """Submit `audio_path` to Speechmatics and return speaker turns.

    Requires SPEECHMATICS_API_KEY. Network call — not exercised by the
    offline smoke tests.
    """
    from speechmatics.batch_client import BatchClient
    from speechmatics.models import ConnectionSettings

    if not settings.speechmatics_api_key:
        raise RuntimeError("SPEECHMATICS_API_KEY is not set.")

    connection = ConnectionSettings(
        url=settings.speechmatics_url,
        auth_token=settings.speechmatics_api_key,
    )
    job_config = {
        "type": "transcription",
        "transcription_config": {
            "language": settings.transcription_language,
            "diarization": "speaker",
            "operating_point": "enhanced",
        },
    }

    with BatchClient(connection) as client:
        job_id = client.submit_job(audio=audio_path, transcription_config=job_config)
        payload = client.wait_for_completion(job_id, transcription_format="json-v2")

    return parse_json_v2(payload)


def parse_json_v2(payload: dict) -> list[SpeakerTurn]:
    """Convert a Speechmatics `json-v2` payload into consolidated speaker turns.

    Pure function (no network) so it can be unit-tested with a canned payload.
    """
    turns: list[SpeakerTurn] = []
    current_speaker: str | None = None
    words: list[str] = []
    start = 0.0
    end = 0.0

    def flush() -> None:
        nonlocal words
        if words:
            turns.append(
                SpeakerTurn(
                    speaker=current_speaker or "UU",
                    start=start,
                    end=end,
                    text=_join_tokens(words),
                )
            )
            words = []

    for item in payload.get("results", []):
        alternatives = item.get("alternatives") or [{}]
        best = alternatives[0]
        token = best.get("content", "")
        speaker = best.get("speaker", "UU")
        is_punct = item.get("type") == "punctuation"

        if not is_punct and speaker != current_speaker:
            flush()
            current_speaker = speaker
            start = item.get("start_time", end)

        if token:
            words.append(token if not is_punct else f"\x00{token}")
            end = item.get("end_time", end)

    flush()
    return turns


def _join_tokens(tokens: list[str]) -> str:
    """Join word tokens with spaces; punctuation (\\x00-prefixed) attaches directly."""
    out: list[str] = []
    for tok in tokens:
        if tok.startswith("\x00"):
            out.append(tok[1:])
        else:
            if out:
                out.append(" ")
            out.append(tok)
    return "".join(out)
