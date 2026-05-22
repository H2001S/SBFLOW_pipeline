"""Reranking with intent-aware boost for the retrieval pipeline.

Takes candidate chunks from Step 4 and re-orders them using:
1. Cohere Rerank v3.5 multilingual cross-encoder for relevance scoring
2. Additive boost based on intent classification fields per chunk

Returns top 7 chunks per query (or per sub-query if decomposed).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from models.retrieval import (
    QueryIntent,
    ReformulatedQuery,
    RetrievedChunk,
)
from utils.config import get_settings
from utils.costs import get_cost_tracker

logger = logging.getLogger(__name__)


# ============================================================
# Constants
# ============================================================

TOP_K = 7
MIN_BOOSTED_SCORE = 0.05
RETRYABLE_STATUS_CODES = {429, 502, 503}


# Intent boost table.
# Maps query intent -> (primary_intent_match_boost, boolean_field_name, boolean_match_boost).
# A None boolean_field_name means no boolean boost for that intent.
INTENT_BOOST_TABLE: dict[str, tuple[float, str | None, float]] = {
    "procedure":      (0.05, "has_procedure", 0.03),
    "warning":        (0.05, "has_warning", 0.05),
    "specification":  (0.05, "has_specification", 0.03),
    "troubleshooting":(0.05, None, 0.0),
    "overview":       (0.03, None, 0.0),
    "reference":      (0.03, None, 0.0),
    "comparison":     (0.0,  None, 0.0),
    "other":          (0.0,  None, 0.0),
}


# ============================================================
# Cohere Rerank API
# ============================================================


async def _call_cohere_rerank(
    *,
    query: str,
    documents: list[str],
) -> list[tuple[int, float]]:
    """Call Cohere Rerank API.

    Args:
        query: The query text.
        documents: List of document texts to rerank against the query.

    Returns:
        List of (original_index, relevance_score) tuples, sorted by score descending.
        Length of returned list equals length of input documents.

    Raises:
        RuntimeError: If the API fails after retries.
    """
    if not documents:
        return []

    settings = get_settings()

    if not settings.cohere_key:
        raise RuntimeError("cohere_key is not configured; cannot rerank")

    timeout = httpx.Timeout(
        float(settings.cohere_timeout_seconds),
        connect=min(float(settings.cohere_timeout_seconds), 30.0),
    )
    payload = {
        "model": settings.cohere_rerank_model,
        "query": query,
        "documents": documents,
        "top_n": len(documents),
    }
    headers = {
        "Authorization": f"Bearer {settings.cohere_key}",
        "Content-Type": "application/json",
    }

    last_exc: Exception | None = None

    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(3):
            try:
                response = await client.post(
                    settings.cohere_rerank_api_url,
                    headers=headers,
                    json=payload,
                )
                if response.status_code in RETRYABLE_STATUS_CODES:
                    last_exc = RuntimeError(
                        f"Cohere Rerank API returned {response.status_code}"
                    )
                    await asyncio.sleep(min(2 ** attempt, 8))
                    continue
                response.raise_for_status()
                data = response.json()

                results = data.get("results", [])
                if not isinstance(results, list):
                    raise RuntimeError(
                        "Cohere Rerank API returned non-list 'results' field"
                    )

                # Log usage to cost tracker.
                # Note: Cohere rerank uses search_units billing, not token-based.
                # We log with input_tokens=0 since CostTracker doesn't support search_units.
                tracker = get_cost_tracker()
                if tracker is not None:
                    tracker.add(
                        step="rerank",
                        model=settings.cohere_rerank_model,
                        input_tokens=0,
                        output_tokens=0,
                    )

                return [
                    (int(item["index"]), float(item["relevance_score"]))
                    for item in results
                    if "index" in item and "relevance_score" in item
                ]
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    f"Cohere Rerank API failed: {exc.response.status_code} "
                    f"{exc.response.text[:500]}"
                ) from exc
            except RuntimeError:
                raise
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(min(2 ** attempt, 8))

    raise RuntimeError(f"Cohere Rerank API failed after 3 attempts: {last_exc}")


# ============================================================
# Boost calculation
# ============================================================


def _compute_intent_boost(
    chunk: RetrievedChunk,
    query_intent: str,
) -> float:
    """Compute the intent-aware additive boost for a chunk.

    Args:
        chunk: The retrieved chunk.
        query_intent: The query intent classification from Step 2.

    Returns:
        Total boost amount (sum of primary_intent match boost + boolean field boost).
    """
    boost_config = INTENT_BOOST_TABLE.get(query_intent)
    if boost_config is None:
        return 0.0

    intent_boost, bool_field_name, bool_boost = boost_config

    total = 0.0

    # Primary intent match
    if chunk.primary_intent == query_intent:
        total += intent_boost

    # Boolean field match (e.g. has_procedure for procedure queries)
    if bool_field_name is not None:
        if getattr(chunk, bool_field_name, False):
            total += bool_boost

    return total


# ============================================================
# Build text for reranking
# ============================================================


def _build_chunk_text_for_rerank(chunk: RetrievedChunk) -> str:
    """Build the text representation of a chunk for the reranker.

    Includes the contextual prefix to give the reranker section/document
    context, since the reranker only sees this text and the query.
    """
    if chunk.contextual_prefix:
        return f"{chunk.contextual_prefix}\n\n{chunk.text}"
    return chunk.text


# ============================================================
# Single-query reranking
# ============================================================


async def _rerank_one_query(
    *,
    query: str,
    intent: str,
    chunks: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Rerank a single query's candidate chunks.

    Returns up to TOP_K chunks ranked by boosted_score, filtered by
    MIN_BOOSTED_SCORE threshold.
    """
    if not chunks:
        return []

    documents = [_build_chunk_text_for_rerank(c) for c in chunks]

    rerank_results = await _call_cohere_rerank(query=query, documents=documents)

    if not rerank_results:
        logger.warning("Reranker returned no results for query: %s", query[:80])
        return []

    # Apply rerank_score and compute boosted_score per chunk
    scored: list[RetrievedChunk] = []
    for original_index, rerank_score in rerank_results:
        if original_index < 0 or original_index >= len(chunks):
            logger.warning(
                "Reranker returned out-of-range index %d (have %d chunks)",
                original_index,
                len(chunks),
            )
            continue

        chunk = chunks[original_index]
        boost = _compute_intent_boost(chunk, intent)
        boosted_score = rerank_score + boost

        # Mutate the chunk to record scores
        chunk.rerank_score = rerank_score
        chunk.boosted_score = boosted_score

        scored.append(chunk)

    # Sort by boosted_score descending
    scored.sort(key=lambda c: c.boosted_score or 0.0, reverse=True)

    # Filter by minimum threshold
    filtered = [c for c in scored if (c.boosted_score or 0.0) >= MIN_BOOSTED_SCORE]

    # Take top K
    return filtered[:TOP_K]


# ============================================================
# Main entry point
# ============================================================


async def rerank_chunks(
    reformulated: ReformulatedQuery,
    chunks: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Rerank candidate chunks from Step 4 using Cohere Rerank + intent boost.

    For single queries: reranks all chunks against the reformulated query, returns top 7.
    For decomposed queries: groups chunks by source_sub_query, reranks each
    sub-query's chunks against that sub-query, returns top 7 per sub-query
    (concatenated).

    Args:
        reformulated: Output of step 2 — query reformulation.
        chunks: Output of step 4 — hybrid search retrieval results.

    Returns:
        Reranked list of chunks. Each chunk has rerank_score and boosted_score
        populated. For decomposed queries, chunks from different sub-queries
        are concatenated; downstream steps can group by source_sub_query.

    Raises:
        ValueError: If reformulated query type is clarification_needed.
    """
    if reformulated.type == "clarification_needed":
        raise ValueError(
            "Cannot rerank for a clarification_needed query."
        )

    if not chunks:
        return []

    if reformulated.type == "single":
        if not reformulated.reformulated_query or not reformulated.intent:
            logger.warning("Single-type reformulation missing query or intent")
            return []
        return await _rerank_one_query(
            query=reformulated.reformulated_query,
            intent=reformulated.intent,
            chunks=chunks,
        )

    # Decomposed: group chunks by source_sub_query, rerank each group independently
    sub_queries = reformulated.sub_queries
    if not sub_queries:
        return []

    # Build a map: sub_query_text -> list of chunks
    chunks_by_sub_query: dict[str, list[RetrievedChunk]] = {}
    for sq in sub_queries:
        chunks_by_sub_query[sq.query] = []
    for chunk in chunks:
        if chunk.source_sub_query and chunk.source_sub_query in chunks_by_sub_query:
            chunks_by_sub_query[chunk.source_sub_query].append(chunk)
        else:
            logger.warning(
                "Chunk has source_sub_query=%r but no matching sub-query found",
                chunk.source_sub_query,
            )

    # Rerank each sub-query's chunks concurrently
    tasks = []
    for sq in sub_queries:
        sq_chunks = chunks_by_sub_query.get(sq.query, [])
        if sq_chunks:
            tasks.append(
                _rerank_one_query(
                    query=sq.query,
                    intent=sq.intent,
                    chunks=sq_chunks,
                )
            )
        else:
            tasks.append(asyncio.sleep(0, result=[]))  # empty placeholder

    results = await asyncio.gather(*tasks, return_exceptions=True)

    final_chunks: list[RetrievedChunk] = []
    for sq, result in zip(sub_queries, results):
        if isinstance(result, Exception):
            logger.warning(
                "Reranking failed for sub-query %r: %s",
                sq.query[:80],
                result,
            )
            continue
        if isinstance(result, list):
            final_chunks.extend(result)

    return final_chunks
