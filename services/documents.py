import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from models.chunking import AssembledChunk
from models.document import DocumentStrategy, RelevanceDecision
from models.extraction import ExtractionResult
from models.goal import GoalInput
from utils.supabase import get_supabase_client


# ============================================================
# Display-name helpers
# ============================================================


def _clean_filename_to_display_name(filename: str) -> str:
    """Derive a human-readable display name from a raw filename.

    Examples:
        'TP-Link_RE335_User_Guide.pdf' -> 'TP-Link RE335 User Guide'
        'my-file (1).docx' -> 'my-file (1)'
    """
    stem = Path(filename).stem
    return re.sub(r"[_\-]+", " ", stem).strip()


async def compute_unique_display_name(
    *,
    filename: str,
    client_id: str | None,
    copilot_id: str | None,
) -> str:
    """Compute a unique display name within the client+copilot scope.

    If 'TP-Link RE335 User Guide' already exists, returns
    'TP-Link RE335 User Guide (2)', then '(3)', etc.
    """
    base_name = _clean_filename_to_display_name(filename)
    if not base_name:
        base_name = "Unnamed Document"

    client = get_supabase_client()
    query = client.table("documents").select("name").not_.is_("name", "null")
    if client_id:
        query = query.eq("client_id", client_id)
    if copilot_id:
        query = query.eq("copilot_id", copilot_id)
    result = query.execute()

    existing_names: set[str] = set()
    for row in result.data or []:
        n = row.get("name")
        if n:
            existing_names.add(n)

    if base_name not in existing_names:
        return base_name

    counter = 2
    while f"{base_name} ({counter})" in existing_names:
        counter += 1
    return f"{base_name} ({counter})"


async def find_duplicate_document(
    *,
    content_hash: str,
    client_id: str | None,
    copilot_id: str | None,
) -> dict[str, Any] | None:
    """Check if a document with the same content_hash already exists.

    Returns the existing document row if found, None otherwise.
    """
    client = get_supabase_client()
    query = (
        client.table("documents")
        .select("document_id, name, file_path")
        .eq("content_hash", content_hash)
    )
    if client_id:
        query = query.eq("client_id", client_id)
    if copilot_id:
        query = query.eq("copilot_id", copilot_id)

    result = query.limit(1).execute()
    if result.data:
        return result.data[0]
    return None


# ============================================================
# Document record upsert
# ============================================================


async def upsert_document_record(
    *,
    job_id: str,
    client_id: str | None,
    copilot_id: str | None,
    goal_input: GoalInput,
    goal: str,
    file_path: str,
    detected_format: str,
    extraction: ExtractionResult,
    summary: str,
    short_description: str | None = None,
    strategy: DocumentStrategy,
    relevance_decision: RelevanceDecision,
    display_name: str | None = None,
    content_hash: str | None = None,
) -> dict[str, Any]:
    client = get_supabase_client()
    payload = {
        "job_id": job_id,
        "client_id": client_id,
        "copilot_id": copilot_id,
        "goal_input": goal_input.model_dump(mode="json"),
        "goal": goal,
        "file_path": file_path,
        "detected_format": detected_format,
        "parser": extraction.parser,
        "page_count": len(extraction.pages),
        "summary": summary,
        "short_description": short_description,
        "strategy": strategy.model_dump(mode="json"),
        "relevance_score": strategy.relevance_score,
        "relevance_decision": relevance_decision.value,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    if display_name is not None:
        payload["name"] = display_name
    if content_hash is not None:
        payload["content_hash"] = content_hash
    response = client.table("documents").upsert(payload, on_conflict="job_id").execute()
    if not response.data:
        raise RuntimeError("Supabase did not return the upserted document row")
    return response.data[0]


async def store_chunks(
    *,
    document_id: str,
    chunks: list[AssembledChunk],
) -> None:
    if not chunks:
        return
    client = get_supabase_client()
    client.table("chunks").delete().eq("document_id", document_id).execute()
    rows = [
        {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "semantic_unit": chunk.semantic_unit,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "heading_path": chunk.heading_path,
            "text": chunk.text,
            "char_count": chunk.char_count,
            "estimated_tokens": chunk.estimated_tokens,
            "has_tables": chunk.has_tables,
            "has_images": chunk.has_images,
            "image_storage_paths": chunk.image_storage_paths,
            "image_descriptions": chunk.image_descriptions,
            "vision_enriched": chunk.vision_enriched,
            "contextual_prefix": chunk.contextual_prefix,
            "has_procedure": chunk.has_procedure,
            "has_warning": chunk.has_warning,
            "has_specification": chunk.has_specification,
            "primary_intent": chunk.primary_intent,
            "boundary_signals": chunk.boundary_signals,
            "split_reason": chunk.split_reason,
            "block_ids": chunk.block_ids,
        }
        for chunk in chunks
    ]
    batch_size = 100
    for i in range(0, len(rows), batch_size):
        client.table("chunks").insert(rows[i : i + batch_size]).execute()
