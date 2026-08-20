# Audio RAG Pipeline

Chat with audio files. Upload a recording (a meeting, an interview, a podcast), and this app transcribes it with speaker labels, indexes it in a vector database, and answers your questions about it — citing who said what, and when.

## Why this stack

Classic RAG embeds text chunks **independently**, so each chunk vector loses the surrounding document context ("the second option" embeds poorly when the options were defined two chunks earlier). This project uses [voyage-context-3](https://docs.voyageai.com/docs/contextualized-chunk-embeddings), a **contextualized chunk embedding** model: all chunks of a document are embedded in a single call, so every chunk vector carries full-document context with no manual context-stuffing. It also supports reduced output dimensions and quantized dtypes, which can cut vector storage costs by orders of magnitude versus full-precision, full-dimension embeddings.

The rest of the pipeline:

- [Speechmatics](https://www.speechmatics.com/) batch API for speaker-attributed transcription — robust to accents, noise, and overlapping speakers.
- [MongoDB Atlas Vector Search](https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-overview/) as the vector database (`$vectorSearch` aggregation).
- DeepSeek V3.2 served via [OpenRouter](https://openrouter.ai/docs/quickstart) for answer generation (any OpenAI-compatible model slug works).
- [Streamlit](https://streamlit.io/) for the upload-and-chat UI.

## Architecture

```mermaid
flowchart TD
    subgraph Ingest
        A[Audio file upload] --> B[Speechmatics batch API<br/>speaker diarization]
        B --> C[Speaker turns<br/>who / when / what]
        C --> D[Chunker<br/>packs turns, keeps timestamps]
        D --> E[voyage-context-3<br/>contextualized chunk embeddings]
        E --> F[(MongoDB Atlas<br/>Vector Search index)]
    end
    subgraph Query
        G[User question] --> H[voyage-context-3<br/>query embedding]
        H --> I[$vectorSearch<br/>top-k chunks]
        F --> I
        I --> J[Prompt builder<br/>excerpts + timestamps]
        J --> K[DeepSeek V3.2<br/>via OpenRouter]
        K --> L[Answer with<br/>speaker/time citations]
    end
    M[Streamlit app] --> A
    M --> G
```

## Code map

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI: upload → ingest in the sidebar, chat in the main pane, retrieved-context inspector. |
| `cli.py` | Same pipeline headless: `ingest <audio>` and `ask "<question>"` commands. |
| `audio_rag/config.py` | All settings from environment variables (`Settings` dataclass); loads `.env`. |
| `audio_rag/transcribe.py` | Speechmatics batch job submission + `parse_json_v2()` normalizing word-level output into speaker turns. |
| `audio_rag/chunking.py` | Packs speaker turns into ~1200-char chunks; splits oversized turns on sentence boundaries; keeps speaker/timestamp metadata. |
| `audio_rag/embeddings.py` | `VoyageEmbedder`: contextualized document-chunk embeddings + query embeddings (`voyage-context-3`). |
| `audio_rag/vector_store.py` | `AtlasVectorStore`: creates the `vectorSearch` index programmatically, upserts chunk docs, runs `$vectorSearch`. |
| `audio_rag/generate.py` | Prompt construction (excerpts with `mm:ss` ranges) + `OpenRouterLLM` chat call. |
| `audio_rag/pipeline.py` | `AudioRAGPipeline` orchestrator with injected components; `build_default_pipeline()` wires the real services. |
| `tests/test_smoke.py` | Offline end-to-end test using in-memory fakes — no API keys or network needed. |

How the pieces fit: both UIs (`app.py`, `cli.py`) only talk to `AudioRAGPipeline.ingest()` and `.ask()`. The pipeline depends on small protocols (`Embedder`, `VectorStore`, `LLM`, `Transcriber`), so every service is swappable — the smoke tests swap all four for fakes.

## Setup

1. Python 3.10+.

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure credentials (all four services have free tiers or credits):

   ```bash
   cp .env.example .env
   # then fill in:
   # SPEECHMATICS_API_KEY  — https://portal.speechmatics.com/
   # VOYAGE_API_KEY        — https://dashboard.voyageai.com/
   # MONGODB_URI           — an Atlas cluster connection string
   # OPENROUTER_API_KEY    — https://openrouter.ai/keys
   ```

   The MongoDB user needs read/write on the target database. The vector search index is created automatically on first ingest (initial build takes ~a minute).

## Run

Streamlit UI:

```bash
streamlit run app.py
```

Upload an audio file in the sidebar, click **Transcribe & index**, then chat.

CLI:

```bash
python cli.py ingest path/to/meeting.mp3
python cli.py ask "What did the speakers decide about pricing?"
python cli.py ask --audio-id <sha1-from-ingest> "Who pushed back, and when?"
```

Offline smoke tests (no keys required):

```bash
python tests/test_smoke.py
# or: python -m pytest tests/ -q
```

## Notes

- Re-ingesting the same file replaces its chunks (documents are keyed by a SHA-1 of the audio bytes), so indexing is idempotent.
- `LLM_MODEL` defaults to `deepseek/deepseek-v3.2`; set any other OpenRouter slug in `.env` if you prefer a different model.
- `EMBEDDING_DIMENSION` defaults to 1024. voyage-context-3 also supports 256/512/2048 — smaller dimensions cut Atlas storage further at a small quality cost. If you change it after creating the index, drop and recreate the index (its `numDimensions` must match).
