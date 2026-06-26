from qdrant_client import QdrantClient
from qdrant_client.http import models

from utils.config import get_settings


def get_qdrant_client() -> QdrantClient:
    settings = get_settings()
    if not settings.qdrant_url:
        raise RuntimeError("QDRANT_URL must be set before using Qdrant")
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_key or None)


def copilot_collection_name(copilot_id: str) -> str:
    """Return the Qdrant collection name for a given copilot."""
    return f"copilot_{copilot_id}"


def ensure_collection(collection_name: str) -> None:
    """Ensure a Qdrant collection exists with the correct vector config."""
    settings = get_settings()
    client = get_qdrant_client()
    collections = client.get_collections().collections
    already_exists = any(
        collection.name == collection_name for collection in collections
    )

    if not already_exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=settings.qdrant_vector_size,
                    distance=models.Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                ),
            },
        )

    for field_name in ("document_id", "client_id"):
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
