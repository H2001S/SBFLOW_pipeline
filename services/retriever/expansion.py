"""Context expansion for the retrieval pipeline.

For procedural and troubleshooting queries, fetches neighbor chunks
(chunk_index ± 1 in the same document) from Supabase to give the answer
generation step more surrounding context. For other intents, returns
the input chunks unchanged.

Handles decomposed queries by expanding each sub-query's chunks
independently based on that sub-query's intent.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from models.retrieval import (
    ReformulatedQuery,
    RetrievedChunk,
)
from utils.supabase import get_supabase_client

logger = logging.getLogger(__name__)


# Intents that trigger neighbor expansion.
# Other intents (specification, warning, reference, overview, comparison, other)
# get no expansion — chunks for those queries are usually self-contained.
EXPANSION_INTENTS: set[str] = {"procedure", "troubleshooting"}

# Hard cap on total chunks per (sub-)query after expansion.
MAX_CHUNKS_PER_QUERY = 15


# ============================================================
# Supabase neighbor fetch
# ============================================================


def _build_neighbor_targets(
    chunks: list[RetrievedChunk],
) -> dict[UUID, set[int]]:
    """Build a map of document_id -> set of chunk_index values to fetch as neighbors.

    For each chunk, target chunk_index - 1 and chunk_index + 1 in the same document.
    Excludes chunk_index values that are already in the input chunks (we don't need
    to re-fetch them).
    """
    existing: set[tuple[UUID, int]] = {
        (c.document_id, c.chunk_index) for c in chunks
    }

    targets: dict[UUID, set[int]] = {}
    for chunk in chunks:
        for delta in (-1, 1):
            neighbor_index = chunk.chunk_index + delta
            if neighbor_index < 0:
                continue
            if (chunk.document_id, neighbor_index) in existing:
                continue
            targets.setdefault(chunk.document_id, set()).add(neighbor_index)

    return targets


def _supabase_row_to_chunk(
    row: dict[str, Any],
    source_sub_query: str | None = None,
) -> RetrievedChunk:
    """Convert a Supabase chunks row to a RetrievedChunk.

    Note the field renames: has_tables -> has_table, has_images -> has_image.
    The heading_path field (list of strings in Supabase) is used directly as
    section_hierarchy.
    """
    document_id_value = row.get("document_id")
    document_id_uuid = UUID(document_id_value) if document_id_value else UUID(int=0)

    heading_path = row.get("heading_path") or []
    if not isinstance(heading_path, list):
        heading_path = []

    image_descriptions = row.get("image_descriptions") or {}
    if not isinstance(image_descriptions, dict):
        image_descriptions = {}

    return RetrievedChunk(
        chunk_id=row.get("chunk_id", ""),
        document_id=document_id_uuid,
        document_name="",  # Supabase chunks table doesn't store document_name
        chunk_index=int(row.get("chunk_index", 0)),
        text=row.get("text", ""),
        contextual_prefix=row.get("contextual_prefix", "") or "",
        page_start=int(row.get("page_start") or 0),
        page_end=int(row.get("page_end") or 0),
        section_hierarchy=[str(p) for p in heading_path],
        has_procedure=bool(row.get("has_procedure", False)),
        has_warning=bool(row.get("has_warning", False)),
        has_specification=bool(row.get("has_specification", False)),
        primary_intent=row.get("primary_intent", "other"),
        has_table=bool(row.get("has_tables", False)),
        has_image=bool(row.get("has_images", False)),
        vision_enriched=bool(row.get("vision_enriched", False)),
        image_descriptions=image_descriptions,
        source_sub_query=source_sub_query,
        is_neighbor=True,
    )


async def _fetch_neighbors(
    targets: dict[UUID, set[int]],
    source_sub_query: str | None = None,
) -> list[RetrievedChunk]:
    """Fetch neighbor chunks from Supabase.

    Args:
        targets: Map of document_id -> set of chunk_index values to fetch.
        source_sub_query: Optional sub-query tag to attach to fetched chunks.

    Returns:
        List of RetrievedChunk objects with is_neighbor=True. Chunks that
        don't exist (e.g. asking for chunk_index 5 when document only has 4)
        are silently skipped.
    """
    if not targets:
        return []

    supabase = get_supabase_client()
    neighbors: list[RetrievedChunk] = []

    for document_id, indexes in targets.items():
        if not indexes:
            continue

        index_list = sorted(indexes)

        result = (
            supabase.table("chunks")
            .select(
                "chunk_id, document_id, chunk_index, text, contextual_prefix, "
                "page_start, page_end, heading_path, has_procedure, has_warning, "
                "has_specification, primary_intent, has_tables, has_images, "
                "vision_enriched, image_descriptions"
            )
            .eq("document_id", str(document_id))
            .in_("chunk_index", index_list)
            .execute()
        )

        rows = result.data or []
        for row in rows:
            try:
                chunk = _supabase_row_to_chunk(row, source_sub_query=source_sub_query)
                neighbors.append(chunk)
            except Exception as exc:
                logger.warning(
                    "Failed to map Supabase row to RetrievedChunk: %s — row keys: %s",
                    exc,
                    list(row.keys()),
                )
                continue

    return neighbors


# ============================================================
# Expansion logic
# ============================================================


def _dedupe_and_cap(
    primary_chunks: list[RetrievedChunk],
    neighbor_chunks: list[RetrievedChunk],
    max_total: int,
) -> list[RetrievedChunk]:
    """Combine primary chunks with neighbors, dedupe, and cap.

    Strategy:
    - Primaries (with rerank/boost scores) are signal — they always stay.
    - Neighbors are supporting context — they fill remaining slots only.
    - When over cap: drop neighbors first, never drop primaries.
    - Edge case: if primaries alone exceed cap, truncate primaries by lowest score.
    """
    seen_ids: set[str] = set()
    primaries: list[RetrievedChunk] = []
    for chunk in primary_chunks:
        if chunk.chunk_id in seen_ids:
            continue
        seen_ids.add(chunk.chunk_id)
        primaries.append(chunk)

    sorted_neighbors = sorted(
        neighbor_chunks,
        key=lambda c: (str(c.document_id), c.chunk_index),
    )
    deduped_neighbors: list[RetrievedChunk] = []
    for chunk in sorted_neighbors:
        if chunk.chunk_id in seen_ids:
            continue
        seen_ids.add(chunk.chunk_id)
        deduped_neighbors.append(chunk)

    # Edge case: more primaries than the cap. Keep highest-scored.
    if len(primaries) >= max_total:
        primaries.sort(key=lambda c: c.boosted_score or 0.0, reverse=True)
        return primaries[:max_total]

    # Normal case: keep all primaries, fill remaining slots with neighbors.
    remaining_slots = max_total - len(primaries)
    return primaries + deduped_neighbors[:remaining_slots]


async def _expand_one_query(
    *,
    chunks: list[RetrievedChunk],
    intent: str,
    source_sub_query: str | None = None,
) -> list[RetrievedChunk]:
    """Expand neighbors for a single (sub-)query's chunks based on intent."""
    if not chunks:
        return []

    if intent not in EXPANSION_INTENTS:
        # Non-procedural intents: no expansion, just enforce the cap
        if len(chunks) > MAX_CHUNKS_PER_QUERY:
            return chunks[:MAX_CHUNKS_PER_QUERY]
        return chunks

    targets = _build_neighbor_targets(chunks)
    neighbors = await _fetch_neighbors(targets, source_sub_query=source_sub_query)

    return _dedupe_and_cap(
        primary_chunks=chunks,
        neighbor_chunks=neighbors,
        max_total=MAX_CHUNKS_PER_QUERY,
    )


# ============================================================
# Main entry point
# ============================================================


async def expand_neighbors(
    reformulated: ReformulatedQuery,
    chunks: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Expand neighbor chunks for procedural and troubleshooting queries.

    For single queries: if intent is procedure/troubleshooting, fetches
    chunk_index ± 1 neighbors from Supabase and adds them to the chunk list.

    For decomposed queries: groups chunks by source_sub_query, expands each
    sub-query's chunks based on that sub-query's intent, returns concatenated
    result.

    Args:
        reformulated: Output of step 2 — query reformulation.
        chunks: Output of step 5 — reranked chunks.

    Returns:
        List of RetrievedChunk objects. Includes original chunks plus any
        expanded neighbors (with is_neighbor=True). Capped at MAX_CHUNKS_PER_QUERY
        per (sub-)query.

    Raises:
        ValueError: If reformulated query type is clarification_needed.
    """
    if reformulated.type == "clarification_needed":
        raise ValueError("Cannot expand neighbors for a clarification_needed query.")

    if not chunks:
        return []

    if reformulated.type == "single":
        intent = reformulated.intent or "other"
        return await _expand_one_query(
            chunks=chunks,
            intent=intent,
            source_sub_query=None,
        )

    # Decomposed: group by source_sub_query, expand each independently
    sub_queries = reformulated.sub_queries
    if not sub_queries:
        return chunks

    intent_by_sub_query: dict[str, str] = {sq.query: sq.intent for sq in sub_queries}

    chunks_by_sub_query: dict[str, list[RetrievedChunk]] = {sq.query: [] for sq in sub_queries}
    orphan_chunks: list[RetrievedChunk] = []

    for chunk in chunks:
        if chunk.source_sub_query and chunk.source_sub_query in chunks_by_sub_query:
            chunks_by_sub_query[chunk.source_sub_query].append(chunk)
        else:
            orphan_chunks.append(chunk)

    final_chunks: list[RetrievedChunk] = []
    for sq in sub_queries:
        sq_chunks = chunks_by_sub_query.get(sq.query, [])
        if not sq_chunks:
            continue
        expanded = await _expand_one_query(
            chunks=sq_chunks,
            intent=intent_by_sub_query.get(sq.query, "other"),
            source_sub_query=sq.query,
        )
        final_chunks.extend(expanded)

    # Orphan chunks (no matching sub_query): pass through, no expansion
    final_chunks.extend(orphan_chunks)

    return final_chunks
