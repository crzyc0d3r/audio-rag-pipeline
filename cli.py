"""Headless CLI for the same pipeline the Streamlit app uses.

Examples:
    python cli.py ingest path/to/meeting.mp3
    python cli.py ask "What did the speakers decide about pricing?"
    python cli.py ask --audio-id <sha1> "Who pushed back, and when?"
"""

from __future__ import annotations

import argparse
import sys

from audio_rag.config import get_settings
from audio_rag.pipeline import build_default_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audio RAG command line")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Transcribe, embed, and index an audio file")
    p_ingest.add_argument("audio_path")

    p_ask = sub.add_parser("ask", help="Ask a question over indexed audio")
    p_ask.add_argument("question")
    p_ask.add_argument(
        "--audio-id",
        default=None,
        help="Restrict retrieval to one audio file (sha1 printed by `ingest`)",
    )

    args = parser.parse_args(argv)
    pipeline = build_default_pipeline(get_settings())

    if args.command == "ingest":
        result = pipeline.ingest(args.audio_path)
        print(f"audio_id:  {result.audio_id}")
        print(f"turns:     {result.num_turns}")
        print(f"chunks:    {result.num_chunks}")
        return 0

    if args.command == "ask":
        answer = pipeline.ask(args.question, audio_id=args.audio_id)
        print(answer.text)
        print("\n--- retrieved context ---")
        for ctx in answer.contexts:
            print(
                f"[{ctx.get('start', 0):>6.1f}s – {ctx.get('end', 0):>6.1f}s] "
                f"score={ctx.get('score', 0):.3f}"
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
