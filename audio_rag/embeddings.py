"""Contextualized chunk embeddings with Voyage AI's voyage-context-3.

Most embedding models embed each chunk independently, losing the surrounding
document context. `voyage-context-3` embeds all chunks of a document in one
call so every chunk vector carries full-document context — better retrieval
without manual context-stuffing tricks. It also supports shorter output
dimensions and quantized dtypes, which is what makes very cheap vector
storage possible (fewer dims x int8/binary = a fraction of float32 cost).

Docs: https://docs.voyageai.com/docs/contextualized-chunk-embeddings
"""

from __future__ import annotations

from .config import Settings


class VoyageEmbedder:
    """Thin wrapper over the Voyage client for document- and query-time embeddings."""

    def __init__(self, settings: Settings):
        import voyageai

        if not settings.voyage_api_key:
            raise RuntimeError("VOYAGE_API_KEY is not set.")
        self._client = voyageai.Client(api_key=settings.voyage_api_key)
        self._model = settings.embedding_model
        self._dimension = settings.embedding_dimension

    def embed_document_chunks(self, chunks: list[str]) -> list[list[float]]:
        """Embed all chunks of ONE document together (contextualized)."""
        result = self._client.contextualized_embed(
            inputs=[chunks],  # one document -> its list of chunks
            model=self._model,
            input_type="document",
            output_dimension=self._dimension,
        )
        return [emb for emb in result.results[0].embeddings]

    def embed_query(self, query: str) -> list[float]:
        result = self._client.contextualized_embed(
            inputs=[[query]],
            model=self._model,
            input_type="query",
            output_dimension=self._dimension,
        )
        return result.results[0].embeddings[0]
