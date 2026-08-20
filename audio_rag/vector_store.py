"""MongoDB Atlas Vector Search storage and retrieval.

One document per transcript chunk:

    {
        "audio_id": "<sha1 of the audio file>",
        "chunk_index": 3,
        "text": "[S1] ...",
        "speakers": ["S1"],
        "start": 12.3,
        "end": 31.9,
        "embedding": [0.01, ...],
    }

Retrieval uses the `$vectorSearch` aggregation stage against a
`vectorSearch`-type search index created programmatically on first use.

Docs: https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-overview/
"""

from __future__ import annotations

import time

from .chunking import Chunk
from .config import Settings


class AtlasVectorStore:
    def __init__(self, settings: Settings):
        from pymongo import MongoClient

        if not settings.mongodb_uri:
            raise RuntimeError("MONGODB_URI is not set.")
        self._client = MongoClient(settings.mongodb_uri)
        self._collection = self._client[settings.mongodb_db][
            settings.mongodb_collection
        ]
        self._index_name = settings.vector_index_name
        self._dimension = settings.embedding_dimension
        self._num_candidates = settings.num_candidates

    # -- indexing ---------------------------------------------------------

    def ensure_search_index(self, wait: bool = True, timeout_s: float = 300.0) -> None:
        """Create the vector search index if it does not exist yet."""
        from pymongo.operations import SearchIndexModel

        existing = {idx["name"] for idx in self._collection.list_search_indexes()}
        if self._index_name in existing:
            return

        model = SearchIndexModel(
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": self._dimension,
                        "similarity": "cosine",
                    },
                    {"type": "filter", "path": "audio_id"},
                ]
            },
            name=self._index_name,
            type="vectorSearch",
        )
        self._collection.create_search_index(model=model)

        if wait:  # index builds are async; poll until queryable
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                info = next(
                    (
                        idx
                        for idx in self._collection.list_search_indexes()
                        if idx["name"] == self._index_name
                    ),
                    None,
                )
                if info and info.get("queryable"):
                    return
                time.sleep(3)
            raise TimeoutError(
                f"Search index {self._index_name!r} not queryable after {timeout_s}s"
            )

    def upsert_chunks(
        self,
        audio_id: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> int:
        """Replace any previous chunks for this audio file, then insert."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        self._collection.delete_many({"audio_id": audio_id})
        docs = [
            {
                "audio_id": audio_id,
                "chunk_index": i,
                "text": chunk.text,
                **chunk.as_metadata(),
                "embedding": embedding,
            }
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        if docs:
            self._collection.insert_many(docs)
        return len(docs)

    # -- retrieval --------------------------------------------------------

    def search(
        self, query_embedding: list[float], top_k: int, audio_id: str | None = None
    ) -> list[dict]:
        stage: dict = {
            "index": self._index_name,
            "path": "embedding",
            "queryVector": query_embedding,
            "numCandidates": max(self._num_candidates, top_k * 10),
            "limit": top_k,
        }
        if audio_id:
            stage["filter"] = {"audio_id": audio_id}

        pipeline = [
            {"$vectorSearch": stage},
            {
                "$project": {
                    "_id": 0,
                    "text": 1,
                    "speakers": 1,
                    "start": 1,
                    "end": 1,
                    "chunk_index": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]
        return list(self._collection.aggregate(pipeline))
