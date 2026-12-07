import asyncio
from datetime import datetime

from pinecone import Pinecone, ServerlessSpec

from app.adapters.vector_store.base import VectorMatch, VectorStoreAdapter


class PineconeVectorStore(VectorStoreAdapter):
    """Managed cloud vector DB -- bring your own account, no local emulator.
    Client is synchronous, so every call is offloaded via asyncio.to_thread."""

    def __init__(self, api_key: str | None, index_name: str, cloud: str, region: str) -> None:
        if not api_key:
            raise ValueError("PINECONE_API_KEY is required when VECTOR_STORE_PROVIDER=pinecone")
        self._client = Pinecone(api_key=api_key)
        self._index_name = index_name
        self._cloud = cloud
        self._region = region
        self._index = None

    async def ensure_ready(self, dimension: int) -> None:
        def _ensure():
            if not self._client.has_index(self._index_name):
                self._client.create_index(
                    name=self._index_name,
                    dimension=dimension,
                    metric="cosine",
                    spec=ServerlessSpec(cloud=self._cloud, region=self._region),
                )
            else:
                existing_dim = self._client.describe_index(self._index_name).dimension
                if existing_dim != dimension:
                    raise ValueError(
                        f"Pinecone index '{self._index_name}' was built with dimension "
                        f"{existing_dim}, but the active embedding provider produces "
                        f"{dimension}. Pinecone index dimension is immutable -- use a "
                        "different PINECONE_INDEX_NAME or delete and recreate the index."
                    )
            return self._client.index(self._index_name)

        self._index = await asyncio.to_thread(_ensure)

    async def upsert(
        self, id: str, embedding: list[float], metadata: dict, namespace: str | None = None
    ) -> None:
        await asyncio.to_thread(
            self._index.upsert, vectors=[{"id": id, "values": embedding, "metadata": metadata}],
            **({"namespace": namespace} if namespace is not None else {}),
        )

    async def query(
        self, embedding: list[float], top_k: int = 3, namespace: str | None = None
    ) -> list[VectorMatch]:
        result = await asyncio.to_thread(
            self._index.query, vector=embedding, top_k=top_k, include_metadata=True,
            **({"namespace": namespace} if namespace is not None else {}),
        )
        return [
            VectorMatch(id=match.id, score=match.score, metadata=dict(match.metadata or {}))
            for match in result.matches
        ]

    async def delete_batch(self, ids: list[str], namespace: str | None = None) -> None:
        if not ids:
            return
        await asyncio.to_thread(
            self._index.delete, ids=ids,
            **({"namespace": namespace} if namespace is not None else {}),
        )

    async def delete_older_than(self, cutoff: datetime) -> int:
        # Serverless indexes have limited filtered-delete support -- skip the
        # sweep and rely on the Redis validity-key mechanism (added in M5)
        # as the real source of truth for staleness on this backend.
        return 0

    async def health_check(self) -> bool:
        try:
            await asyncio.to_thread(self._client.describe_index, self._index_name)
            return True
        except Exception:
            return False
