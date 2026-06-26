import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from models.chunking import AssembledChunk
from utils.config import get_settings
from utils.costs import get_cost_tracker


@dataclass
class EmbeddingDocumentContext:
    document_name: str
    client_id: str | None
    copilot_id: str | None
    language: str
    doc_summary: str

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {429, 502, 503}
_QDRANT_MAX_RETRIES = 3

# Lazy-loaded SPLADE model singleton
_sparse_model = None
_sparse_model_lock = asyncio.Lock()


def _chunk_id_to_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


async def _get_sparse_model():
    """Lazy-load the SPLADE sparse embedding model (singleton)."""
    global _sparse_model
    if _sparse_model is not None:
        return _sparse_model

    async with _sparse_model_lock:
        if _sparse_model is not None:
            return _sparse_model

        def _load():
            from fastembed import SparseTextEmbedding
            return SparseTextEmbedding(model_name=get_settings().sparse_embed_model)

        _sparse_model = await asyncio.to_thread(_load)
        logger.info("Loaded sparse embedding model: %s", get_settings().sparse_embed_model)
        return _sparse_model


async def _compute_sparse_vectors(
    texts: list[str],
) -> list[tuple[list[int], list[float]]]:
    """Compute SPLADE sparse vectors for a list of texts."""
    model = await _get_sparse_model()
    settings = get_settings()
    batch_size = settings.sparse_embed_batch_size

    all_results: list[tuple[list[int], list[float]]] = []
    for batch_start in range(0, len(texts), batch_size):
        batch_texts = texts[batch_start : batch_start + batch_size]

        def _embed(batch=batch_texts):
            return list(model.embed(batch))

        batch_results = await asyncio.to_thread(_embed)
        for result in batch_results:
            all_results.append(
                (result.indices.tolist(), result.values.tolist())
            )

    return all_results


async def embed_and_store_vectors(
    *,
    chunks: list[AssembledChunk],
    document_id: str,
    doc_context: EmbeddingDocumentContext | None = None,
) -> None:
    settings = get_settings()

    if not settings.embedding_enabled:
        logger.info("Embedding disabled, skipping")
        return

    if not settings.cohere_key:
        logger.info("No cohere_key configured, skipping embedding")
        return

    if not settings.qdrant_url:
        logger.info("No qdrant_url configured, skipping embedding")
        return

    if not chunks:
        return

    from utils.qdrant import copilot_collection_name, ensure_collection

    copilot_id = doc_context.copilot_id if doc_context else None
    if not copilot_id:
        logger.warning("No copilot_id in doc_context, skipping embedding")
        return

    collection = copilot_collection_name(copilot_id)
    ensure_collection(collection)

    texts = [
        f"{chunk.contextual_prefix}\n\n{chunk.text}" if chunk.contextual_prefix
        else chunk.text
        for chunk in chunks
    ]

    await _delete_existing_points(document_id, collection_name=collection)

    # Compute dense vectors (Cohere) and sparse vectors (SPLADE) in parallel
    dense_task = _compute_all_dense(texts)
    sparse_task = _compute_sparse_vectors(texts)

    all_embeddings, all_sparse = await asyncio.gather(dense_task, sparse_task)

    await _upsert_qdrant_points(
        chunks=chunks,
        embeddings=all_embeddings,
        sparse_vectors=all_sparse,
        embedded_texts=texts,
        document_id=document_id,
        doc_context=doc_context,
        collection_name=collection,
    )


async def _compute_all_dense(texts: list[str]) -> list[list[float]]:
    """Compute dense embeddings for all texts in batches."""
    settings = get_settings()
    all_embeddings: list[list[float]] = []
    batch_size = settings.cohere_embed_batch_size

    for batch_start in range(0, len(texts), batch_size):
        batch_texts = texts[batch_start : batch_start + batch_size]
        batch_embeddings = await _call_cohere_embed(batch_texts)
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


async def embed_queries(texts: list[str]) -> list[list[float]]:
    return await _call_cohere_embed(texts, input_type="search_query", cost_step="eval_query_embedding")


async def embed_queries_sparse(texts: list[str]) -> list[tuple[list[int], list[float]]]:
    """Compute sparse vectors for query texts."""
    return await _compute_sparse_vectors(texts)


async def _call_cohere_embed(
    texts: list[str],
    input_type: str = "search_document",
    cost_step: str = "embedding",
) -> list[list[float]]:
    settings = get_settings()
    timeout = httpx.Timeout(
        float(settings.cohere_timeout_seconds),
        connect=min(float(settings.cohere_timeout_seconds), 30.0),
    )
    payload = {
        "texts": texts,
        "model": settings.cohere_embed_model,
        "input_type": input_type,
        "embedding_types": ["float"],
        "output_dimension": settings.cohere_embed_dimensions,
    }
    headers = {
        "Authorization": f"Bearer {settings.cohere_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = await client.post(
                    settings.cohere_api_url,
                    headers=headers,
                    json=payload,
                )
                if response.status_code in _RETRYABLE_STATUS_CODES:
                    last_exc = RuntimeError(
                        f"Cohere API returned {response.status_code}"
                    )
                    await asyncio.sleep(min(2 ** attempt, 8))
                    continue
                response.raise_for_status()
                data = response.json()
                embeddings = data.get("embeddings", {}).get("float", [])
                if not embeddings:
                    raise RuntimeError(
                        "Cohere API returned no float embeddings"
                    )
                # Log usage to cost tracker
                tracker = get_cost_tracker()
                if tracker is not None:
                    meta = data.get("meta", {})
                    billed = meta.get("billed_units", {})
                    input_tokens = billed.get("input_tokens", 0)
                    if input_tokens:
                        tracker.add(
                            step=cost_step,
                            model=settings.cohere_embed_model,
                            input_tokens=input_tokens,
                            output_tokens=0,
                        )
                return embeddings
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    f"Cohere API request failed: {exc.response.status_code} {exc.response.text[:500]}"
                ) from exc
            except RuntimeError:
                raise
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(min(2 ** attempt, 8))

        raise RuntimeError(
            f"Cohere API failed after 3 attempts: {last_exc}"
        )


async def _delete_existing_points(document_id: str, *, collection_name: str) -> None:
    settings = get_settings()
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    def _delete() -> None:
        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_key or None,
            timeout=120,
        )
        client.delete(
            collection_name=collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            ),
        )

    await _run_with_retries(_delete, label="Qdrant delete")


async def _upsert_qdrant_points(
    *,
    chunks: list[AssembledChunk],
    embeddings: list[list[float]],
    sparse_vectors: list[tuple[list[int], list[float]]],
    embedded_texts: list[str],
    document_id: str,
    doc_context: EmbeddingDocumentContext | None = None,
    collection_name: str,
) -> None:
    settings = get_settings()
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct, SparseVector

    created_at = datetime.now(UTC).isoformat()

    def _upsert() -> None:
        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_key or None,
            timeout=120,
        )
        points = []
        for chunk, embedding, (sparse_indices, sparse_values), embed_text in zip(
            chunks, embeddings, sparse_vectors, embedded_texts
        ):
            section_title = chunk.heading_path[-1] if chunk.heading_path else ""
            section_hierarchy = " > ".join(chunk.heading_path) if chunk.heading_path else ""

            # Build image data from chunk's vision enrichment
            images = []
            for path in chunk.image_storage_paths:
                images.append({
                    "image_url": path,
                    "vision_content": chunk.image_descriptions.get(path, ""),
                })

            payload: dict[str, Any] = {
                # Access control
                "client_id": doc_context.client_id if doc_context else None,
                "copilot_id": doc_context.copilot_id if doc_context else None,
                # Document identity
                "document_id": document_id,
                "document_name": doc_context.document_name if doc_context else "",
                # Position
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "section_title": section_title,
                "section_hierarchy": section_hierarchy,
                # Content classification
                "semantic_unit": chunk.semantic_unit,
                "has_table": chunk.has_tables,
                "has_image": chunk.has_images,
                "has_procedure": chunk.has_procedure,
                "has_warning": chunk.has_warning,
                "has_specification": chunk.has_specification,
                "primary_intent": chunk.primary_intent,
                "language": doc_context.language if doc_context else "",
                # Content fields
                "text": chunk.text,
                "contextual_prefix": chunk.contextual_prefix or "",
                "content_for_embedding": embed_text,
                "doc_summary": doc_context.doc_summary if doc_context else "",
                # Image data
                "images": images,
                "vision_enriched": chunk.vision_enriched,
                # Temporal
                "created_at": created_at,
            }

            # Named vectors: dense (Cohere) + sparse (SPLADE)
            vectors: dict[str, Any] = {
                "dense": embedding,
            }
            if sparse_indices:
                vectors["sparse"] = SparseVector(
                    indices=sparse_indices,
                    values=sparse_values,
                )

            points.append(
                PointStruct(
                    id=_chunk_id_to_uuid(chunk.chunk_id),
                    vector=vectors,
                    payload=payload,
                )
            )
        upsert_batch_size = 100
        for i in range(0, len(points), upsert_batch_size):
            client.upsert(
                collection_name=collection_name,
                points=points[i : i + upsert_batch_size],
            )

    await _run_with_retries(_upsert, label="Qdrant upsert")


async def _run_with_retries(
    func,
    *,
    label: str = "operation",
    max_retries: int = _QDRANT_MAX_RETRIES,
) -> None:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            await asyncio.to_thread(func)
            return
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                wait = min(2 ** attempt * 2, 16)
                logger.warning(
                    "%s failed (attempt %d/%d): %s — retrying in %ds",
                    label, attempt + 1, max_retries, exc, wait,
                )
                await asyncio.sleep(wait)
    raise RuntimeError(f"{label} failed after {max_retries} attempts: {last_exc}")
