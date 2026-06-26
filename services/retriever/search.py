"""Hybrid search for the retrieval pipeline.

Encodes the query with both dense (Cohere) and sparse (SPLADE) embeddings,
runs hybrid retrieval in Qdrant using prefetch + RRF fusion, and returns
top-K RetrievedChunk objects. Handles decomposed queries by running searches
concurrently per sub-query.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    FusionQuery,
    Fusion,
    MatchAny,
    MatchValue,
    Prefetch,
    SparseVector,
)

from models.retrieval import (
    ReformulatedQuery,
    RetrievedChunk,
    SubQuery,
)
from services.embedding import embed_queries, embed_queries_sparse
from utils.config import get_settings
from utils.qdrant import copilot_collection_name

logger = logging.getLogger(__name__)


# Per-branch fetch limit; final result is also capped at this value after RRF
PREFETCH_LIMIT = 20
FINAL_LIMIT = 20


def _build_filter(
    client_id: str,
    document_ids: list[UUID],
) -> Filter:
    """Build the Qdrant filter for tenant + document scoping.

    copilot_id filtering is implicit via the per-copilot collection.
    Filters are stored on the payload as strings, so UUIDs must be stringified.
    """
    document_id_strs = [str(doc_id) for doc_id in document_ids]

    must_conditions: list[Any] = [
        FieldCondition(key="client_id", match=MatchValue(value=client_id)),
    ]

    if document_id_strs:
        must_conditions.append(
            FieldCondition(
                key="document_id",
                match=MatchAny(any=document_id_strs),
            )
        )

    return Filter(must=must_conditions)


def _payload_to_chunk(
    payload: dict[str, Any],
    rrf_score: float,
    source_sub_query: str | None = None,
) -> RetrievedChunk:
    """Map a Qdrant point payload into a RetrievedChunk.

    Field naming follows the ingestion code's payload structure exactly.
    See services/embedding.py _upsert_qdrant_points for reference.
    """
    section_hierarchy_str = payload.get("section_hierarchy") or ""
    section_hierarchy_list = (
        [part.strip() for part in section_hierarchy_str.split(" > ") if part.strip()]
        if section_hierarchy_str
        else []
    )

    # The ingestion payload stores images as a list of dicts with image_url + vision_content.
    # The RetrievedChunk model expects image_descriptions as a dict {url: description}.
    image_descriptions: dict[str, str] = {}
    images_payload = payload.get("images") or []
    for img in images_payload:
        url = img.get("image_url")
        desc = img.get("vision_content", "")
        if url:
            image_descriptions[url] = desc

    document_id_value = payload.get("document_id")
    document_id_uuid = UUID(document_id_value) if document_id_value else UUID(int=0)

    return RetrievedChunk(
        chunk_id=payload.get("chunk_id", ""),
        document_id=document_id_uuid,
        document_name=payload.get("document_name", ""),
        chunk_index=int(payload.get("chunk_index", 0)),
        text=payload.get("text", ""),
        contextual_prefix=payload.get("contextual_prefix", ""),
        page_start=int(payload.get("page_start", 0)),
        page_end=int(payload.get("page_end", 0)),
        section_hierarchy=section_hierarchy_list,
        has_procedure=bool(payload.get("has_procedure", False)),
        has_warning=bool(payload.get("has_warning", False)),
        has_specification=bool(payload.get("has_specification", False)),
        primary_intent=payload.get("primary_intent", "other"),
        has_table=bool(payload.get("has_table", False)),
        has_image=bool(payload.get("has_image", False)),
        vision_enriched=bool(payload.get("vision_enriched", False)),
        image_descriptions=image_descriptions,
        rrf_score=rrf_score,
        source_sub_query=source_sub_query,
    )


async def _search_one_query(
    *,
    query_text: str,
    client_id: str,
    document_ids: list[UUID],
    collection_name: str,
    source_sub_query: str | None = None,
) -> list[RetrievedChunk]:
    """Run hybrid search for a single query against Qdrant.

    Returns up to FINAL_LIMIT chunks ranked by RRF fusion score.
    """
    settings = get_settings()

    # Encode query with both branches in parallel
    dense_task = embed_queries([query_text])
    sparse_task = embed_queries_sparse([query_text])

    dense_results, sparse_results = await asyncio.gather(dense_task, sparse_task)

    if not dense_results or not sparse_results:
        logger.warning(
            "Query encoding returned empty results for: %s",
            query_text[:100],
        )
        return []

    dense_vector = dense_results[0]
    sparse_indices, sparse_values = sparse_results[0]

    qdrant_filter = _build_filter(client_id, document_ids)

    def _query() -> Any:
        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_key or None,
            timeout=60,
        )

        prefetches = [
            Prefetch(
                query=dense_vector,
                using="dense",
                limit=PREFETCH_LIMIT,
                filter=qdrant_filter,
            ),
        ]

        if sparse_indices:
            prefetches.append(
                Prefetch(
                    query=SparseVector(
                        indices=sparse_indices,
                        values=sparse_values,
                    ),
                    using="sparse",
                    limit=PREFETCH_LIMIT,
                    filter=qdrant_filter,
                )
            )

        return client.query_points(
            collection_name=collection_name,
            prefetch=prefetches,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=FINAL_LIMIT,
            with_payload=True,
            query_filter=qdrant_filter,
        )

    response = await asyncio.to_thread(_query)
    points = response.points if hasattr(response, "points") else []

    chunks: list[RetrievedChunk] = []
    for point in points:
        payload = point.payload or {}
        score = float(point.score) if point.score is not None else 0.0
        try:
            chunk = _payload_to_chunk(
                payload,
                rrf_score=score,
                source_sub_query=source_sub_query,
            )
            chunks.append(chunk)
        except Exception as exc:
            logger.warning(
                "Failed to map Qdrant point to RetrievedChunk: %s — payload keys: %s",
                exc,
                list(payload.keys()),
            )
            continue

    logger.debug(
        "Hybrid search for %r returned %d chunks (filtered to %d documents)",
        query_text[:80],
        len(chunks),
        len(document_ids),
    )

    return chunks


async def hybrid_search(
    reformulated: ReformulatedQuery,
    client_id: str,
    copilot_id: str,
    document_ids: list[UUID],
) -> list[RetrievedChunk]:
    """Run hybrid search for a reformulated query (single or decomposed).

    For single queries: runs one hybrid search, returns top FINAL_LIMIT chunks.
    For decomposed queries: runs concurrent hybrid searches per sub-query,
    each sub-query gets up to FINAL_LIMIT chunks, results are concatenated
    and tagged with source_sub_query.

    Args:
        reformulated: Output of step 2 — query reformulation.
        client_id: Tenant identifier.
        copilot_id: Copilot identifier.
        document_ids: Document UUIDs from step 3 routing decision.

    Returns:
        List of RetrievedChunk objects. For decomposed queries, chunks
        from different sub-queries are concatenated; downstream steps
        can group by source_sub_query if needed.

    Raises:
        ValueError: If reformulated query type is clarification_needed
            (search should not run for clarification queries).
    """
    if reformulated.type == "clarification_needed":
        raise ValueError(
            "Cannot run hybrid_search on a clarification_needed query. "
            "The pipeline should have returned the clarification request to the user."
        )

    if not document_ids:
        logger.warning("hybrid_search called with empty document_ids list")
        return []

    collection = copilot_collection_name(copilot_id)

    if reformulated.type == "single":
        if not reformulated.reformulated_query:
            logger.warning("Single-type query has no reformulated_query text")
            return []
        return await _search_one_query(
            query_text=reformulated.reformulated_query,
            client_id=client_id,
            document_ids=document_ids,
            collection_name=collection,
            source_sub_query=None,
        )

    # Decomposed: run sub-query searches concurrently
    sub_queries: list[SubQuery] = reformulated.sub_queries
    if not sub_queries:
        logger.warning("Decomposed query has no sub_queries")
        return []

    tasks = [
        _search_one_query(
            query_text=sq.query,
            client_id=client_id,
            document_ids=document_ids,
            collection_name=collection,
            source_sub_query=sq.query,
        )
        for sq in sub_queries
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_chunks: list[RetrievedChunk] = []
    for sq, result in zip(sub_queries, results):
        if isinstance(result, Exception):
            logger.warning(
                "Sub-query search failed for %r: %s",
                sq.query[:80],
                result,
            )
            continue
        all_chunks.extend(result)

    return all_chunks
