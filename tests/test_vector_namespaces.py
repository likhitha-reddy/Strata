from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from app.adapters.vector_store.chroma_store import ChromaVectorStore
from app.adapters.vector_store.pgvector_store import PgVectorStore
from app.adapters.vector_store.pinecone_store import PineconeVectorStore
from app.adapters.vector_store.qdrant_store import QdrantVectorStore


async def test_chroma_rag_uses_a_separate_collection_from_cache_and_pruning():
    adapter = object.__new__(ChromaVectorStore)
    cache = Mock()
    documents = Mock()
    cache.get.return_value = {"ids": []}
    documents.count.return_value = 1
    documents.query.return_value = {
        "ids": [["doc"]], "distances": [[0.1]], "metadatas": [[{"text": "fact"}]],
    }
    adapter._collection = cache
    adapter._collection_name = "cache"
    adapter._client = Mock()
    adapter._client.get_or_create_collection.return_value = documents
    await adapter.upsert("doc", [1.0, 0.0], {"text": "fact"}, namespace="private")
    result = await adapter.query([1.0, 0.0], top_k=3, namespace="private")
    await adapter.delete_batch(["doc"], namespace="private")
    await adapter.delete_older_than(datetime.now(UTC))
    assert result[0].metadata["text"] == "fact"
    documents.query.assert_called_once()
    assert documents.query.call_args.kwargs["n_results"] == 3
    documents.delete.assert_called_once_with(ids=["doc"])
    cache.get.assert_called_once()
    cache.upsert.assert_not_called()
    assert adapter._client.get_or_create_collection.call_args.kwargs["name"].startswith("strata-rag-")


async def test_qdrant_filters_rag_namespaces_and_excludes_documents_from_cache_pruning():
    adapter = object.__new__(QdrantVectorStore)
    adapter._collection_name = "cache"
    adapter._client = AsyncMock()
    adapter._client.query_points.return_value = SimpleNamespace(points=[])
    adapter._client.count.return_value = SimpleNamespace(count=0)
    await adapter.upsert(
        "00000000-0000-0000-0000-000000000001", [1.0, 0.0], {"text": "fact"}, namespace="private"
    )
    point = adapter._client.upsert.call_args.kwargs["points"][0]
    assert point.payload["strata_namespace"] == "private"
    await adapter.query([1.0, 0.0], top_k=3, namespace="private")
    query = adapter._client.query_points.call_args.kwargs
    assert query["limit"] == 3
    assert query["query_filter"].must[0].match.value == "private"
    await adapter.query([1.0, 0.0])
    assert adapter._client.query_points.call_args.kwargs["query_filter"].must_not[0].match.value == "rag_document"
    await adapter.delete_older_than(datetime.now(UTC))
    assert adapter._client.count.call_args.kwargs["count_filter"].must_not[0].match.value == "rag_document"


async def test_pinecone_uses_native_namespaces_for_every_document_operation():
    adapter = object.__new__(PineconeVectorStore)
    adapter._index = Mock()
    adapter._index.query.return_value = SimpleNamespace(matches=[])
    await adapter.upsert("doc", [1.0, 0.0], {"text": "fact"}, namespace="private")
    await adapter.query([1.0, 0.0], top_k=3, namespace="private")
    await adapter.delete_batch(["doc"], namespace="private")
    assert adapter._index.upsert.call_args.kwargs["namespace"] == "private"
    assert adapter._index.query.call_args.kwargs["namespace"] == "private"
    assert adapter._index.query.call_args.kwargs["top_k"] == 3
    assert adapter._index.delete.call_args.kwargs["namespace"] == "private"
    await adapter.query([1.0, 0.0])
    assert "namespace" not in adapter._index.query.call_args.kwargs


async def test_pgvector_parameterizes_namespaces_and_protects_documents_from_pruning():
    adapter = object.__new__(PgVectorStore)
    adapter._table_name = "cache"
    cursor = Mock()
    cursor.fetchall = AsyncMock(return_value=[])
    cursor.rowcount = 0
    conn = Mock()
    conn.execute = AsyncMock(return_value=cursor)
    conn.commit = AsyncMock()

    @asynccontextmanager
    async def connection():
        yield conn

    adapter._pool = Mock(connection=connection)
    await adapter.upsert(
        "00000000-0000-0000-0000-000000000001", [1.0, 0.0], {"text": "fact"}, namespace="private"
    )
    assert conn.execute.call_args.args[1][2].obj["strata_namespace"] == "private"
    await adapter.query([1.0, 0.0], top_k=3, namespace="private")
    sql, args = conn.execute.call_args.args
    assert "COALESCE(metadata->>'strata_namespace', '') = %s" in sql
    assert args == ([1.0, 0.0], "private", [1.0, 0.0], 3)
    await adapter.query([1.0, 0.0])
    assert conn.execute.call_args.args[1][1] == ""
    await adapter.delete_older_than(datetime.now(UTC))
    assert "COALESCE(metadata->>'strata_namespace', '') = ''" in conn.execute.call_args.args[0]
