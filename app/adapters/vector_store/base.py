from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime


@dataclass
class VectorMatch:
    id: str
    score: float  # cosine similarity, higher = better — every adapter must normalize to this
    metadata: dict


class VectorStoreAdapter(ABC):
    @abstractmethod
    async def ensure_ready(self, dimension: int) -> None:
        """Create/validate the collection/index/table for this dimension.
        Must fail fast (not silently corrupt data) if an existing store was
        built with a different embedding dimension."""
        ...

    @abstractmethod
    async def upsert(
        self, id: str, embedding: list[float], metadata: dict, namespace: str | None = None
    ) -> None: ...

    @abstractmethod
    async def query(
        self, embedding: list[float], top_k: int = 3, namespace: str | None = None
    ) -> list[VectorMatch]: ...

    @abstractmethod
    async def delete_batch(self, ids: list[str], namespace: str | None = None) -> None: ...

    @abstractmethod
    async def delete_older_than(self, cutoff: datetime) -> int:
        """Best-effort sweep for the TTL pruner. Backends without efficient
        filtered delete may no-op (return 0) — that's acceptable as long as
        Redis validity keys remain the real source of truth for staleness."""
        ...

    @abstractmethod
    async def health_check(self) -> bool: ...
