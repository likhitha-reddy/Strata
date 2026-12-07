import time
from datetime import datetime

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from app.adapters.vector_store.base import VectorMatch, VectorStoreAdapter


class PgVectorStore(VectorStoreAdapter):
    """Postgres + pgvector -- hybrid SQL/vector store. A tiny `<table>_meta`
    row tracks the dimension the table was built with, so ensure_ready()
    fails fast if the active embedding provider's dimension doesn't match,
    instead of surfacing a cryptic error on the first insert."""

    def __init__(self, dsn: str, table_name: str) -> None:
        self._dsn = dsn
        self._table_name = table_name
        self._pool: AsyncConnectionPool | None = None

    async def ensure_ready(self, dimension: int) -> None:
        # The pool's `configure` callback below registers the pgvector type
        # adapter on every new connection, which requires the `vector` type
        # to already exist -- so the extension must be created via a plain,
        # unpooled connection first, before the pool ever opens.
        async with await psycopg.AsyncConnection.connect(self._dsn) as bootstrap_conn:
            await bootstrap_conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await bootstrap_conn.commit()

        async def _configure(conn):
            await register_vector_async(conn)

        self._pool = AsyncConnectionPool(
            self._dsn, min_size=1, max_size=5, configure=_configure, open=False
        )
        await self._pool.open(wait=True)

        meta_table = f"{self._table_name}_meta"
        async with self._pool.connection() as conn:
            await conn.execute(
                f"CREATE TABLE IF NOT EXISTS {meta_table} (dimension INTEGER NOT NULL)"
            )
            cur = await conn.execute(f"SELECT dimension FROM {meta_table} LIMIT 1")
            row = await cur.fetchone()
            if row is None:
                await conn.execute(
                    f"INSERT INTO {meta_table} (dimension) VALUES (%s)", (dimension,)
                )
            elif row[0] != dimension:
                raise ValueError(
                    f"pgvector table '{self._table_name}' was built with dimension {row[0]}, "
                    f"but the active embedding provider produces {dimension}. Use a different "
                    "PGVECTOR_TABLE name or reindex."
                )

            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table_name} (
                    id UUID PRIMARY KEY,
                    embedding VECTOR({dimension}) NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    created_at DOUBLE PRECISION NOT NULL
                )
                """
            )
            await conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {self._table_name}_embedding_idx
                ON {self._table_name} USING hnsw (embedding vector_cosine_ops)
                """
            )
            await conn.commit()

    async def upsert(
        self, id: str, embedding: list[float], metadata: dict, namespace: str | None = None
    ) -> None:
        if namespace is not None:
            metadata = {**metadata, "strata_namespace": namespace}
        created_at = metadata.get("created_at", time.time())
        async with self._pool.connection() as conn:
            await conn.execute(
                f"""
                INSERT INTO {self._table_name} (id, embedding, metadata, created_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata,
                    created_at = EXCLUDED.created_at
                """,
                (id, embedding, Jsonb(metadata), created_at),
            )
            await conn.commit()

    async def query(
        self, embedding: list[float], top_k: int = 3, namespace: str | None = None
    ) -> list[VectorMatch]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"""
                SELECT id, metadata, 1 - (embedding <=> %s::vector) AS similarity
                FROM {self._table_name}
                WHERE COALESCE(metadata->>'strata_namespace', '') = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding, namespace or "", embedding, top_k),
            )
            rows = await cur.fetchall()
        return [
            VectorMatch(id=str(id_), score=float(similarity), metadata=metadata or {})
            for id_, metadata, similarity in rows
        ]

    async def delete_batch(self, ids: list[str], namespace: str | None = None) -> None:
        if not ids:
            return
        async with self._pool.connection() as conn:
            await conn.execute(
                f"DELETE FROM {self._table_name} WHERE id = ANY(%s::uuid[])", (ids,)
            )
            await conn.commit()

    async def delete_older_than(self, cutoff: datetime) -> int:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"""DELETE FROM {self._table_name} WHERE created_at < %s
                AND COALESCE(metadata->>'strata_namespace', '') = ''""", (cutoff.timestamp(),)
            )
            deleted = cur.rowcount
            await conn.commit()
        return deleted

    async def health_check(self) -> bool:
        try:
            async with self._pool.connection() as conn:
                await conn.execute("SELECT 1")
            return True
        except Exception:
            return False
