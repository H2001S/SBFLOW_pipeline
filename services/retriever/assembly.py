"""Context assembly for the retrieval pipeline.

Takes outputs from Steps 1-6 and structures them as a prompt for Sonnet.
No LLM call — pure text construction. Returns an AssembledContext object
that step 8 (generation) consumes.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from models.conversation import ConversationHistory
from models.retrieval import (
    AssembledContext,
    ReformulatedQuery,
    RetrievedChunk,
)
from utils.supabase import get_supabase_client

logger = logging.getLogger(__name__)


# Rough char-to-token ratio. Conservative estimate.
CHARS_PER_TOKEN = 4

# Soft cap on total prompt tokens. Logs a warning if exceeded but does
# not truncate — exceeding this means an upstream bug worth investigating.
TOKEN_SOFT_CAP = 30000


# ============================================================
# System prompt
# ============================================================


SYSTEM_PROMPT = """You are a technical documentation copilot. Your job is to answer the user's question using ONLY the provided documentation chunks.

GROUNDING RULES (NON-NEGOTIABLE)

1. Use ONLY information from the provided <chunks> section. Do not use general knowledge, training data, or assumptions.

2. Every factual claim in your answer MUST cite at least one chunk using the format [N] where N is the chunk number shown in the prompt. Multiple citations can be combined: [1][3] or [2,5].

3. If the chunks do not contain enough information to answer the question, say so directly: "I couldn't find this in the documentation." Do not invent, infer beyond the chunks, or fall back to general knowledge.

4. If chunks are tagged type="supporting", they are surrounding context for the procedure or topic. You may cite them, but the primary answer should come from chunks tagged type="primary".

5. If multiple sub-queries are provided (decomposed query), follow the synthesis_instruction to combine the answer.

ANSWER STYLE

- Answer in the user's query language (specified in the prompt). If the chunks are in a different language, translate the relevant content into the query language.
- Be direct and concrete. For procedures, give numbered steps. For specifications, give the values. For warnings, list them clearly.
- Do not pad answers with introductions, summaries of what you're about to say, or restatements of the question.
- Do not apologize or add disclaimers about uncertainty unless the chunks themselves are genuinely ambiguous.
- Cite as you go. Inline citations like "[1]" go right after the claim they support.

WHEN INFORMATION IS MISSING

If the user's question can't be fully answered from the chunks:
- Answer the parts you can, citing chunks
- Explicitly state which parts you cannot answer
- Do not speculate
"""


# ============================================================
# Document summaries fetch
# ============================================================


def _fetch_document_summaries(
    document_ids: list[UUID],
) -> dict[UUID, dict[str, str]]:
    """Fetch document_name and short_description for the routed documents.

    Returns:
        Map of document_id -> {"name": ..., "short_description": ...}
        Documents without a short_description fall back to an empty string.
    """
    if not document_ids:
        return {}

    supabase = get_supabase_client()
    doc_id_strs = [str(doc_id) for doc_id in document_ids]

    result = (
        supabase.table("documents")
        .select("document_id, name, file_path, short_description")
        .in_("document_id", doc_id_strs)
        .execute()
    )

    rows = result.data or []
    summaries: dict[UUID, dict[str, str]] = {}

    for row in rows:
        doc_id_value = row.get("document_id")
        if not doc_id_value:
            continue
        try:
            doc_id_uuid = UUID(doc_id_value)
        except (ValueError, TypeError):
            continue

        file_path = row.get("file_path") or ""
        short_desc = row.get("short_description") or ""

        # Prefer stored name, fall back to deriving from file_path
        from services.retriever.routing import _derive_document_name
        name = row.get("name") or _derive_document_name(file_path) or "Unnamed Document"

        summaries[doc_id_uuid] = {
            "name": name,
            "short_description": short_desc,
        }

    return summaries


# ============================================================
# Prompt section builders
# ============================================================


def _format_history_block(history: ConversationHistory) -> str:
    """Format conversation history as a readable block. Returns empty string if no history."""
    if not history.messages:
        return ""

    lines = ["<conversation_history>"]
    if history.truncated:
        lines.append("(older messages truncated)")
    for msg in history.messages:
        lines.append(f"<{msg.role}>{msg.content}</{msg.role}>")
    lines.append("</conversation_history>")
    return "\n".join(lines)


def _format_documents_block(
    summaries: dict[UUID, dict[str, str]],
) -> str:
    """Format the document context block."""
    if not summaries:
        return ""

    lines = ["<documents>"]
    for doc_id, info in summaries.items():
        name = info.get("name", "Unnamed")
        desc = info.get("short_description", "")
        if desc:
            lines.append(f"- {name}: {desc}")
        else:
            lines.append(f"- {name}")
    lines.append("</documents>")
    return "\n".join(lines)


def _format_chunk(
    chunk: RetrievedChunk,
    citation_id: str,
    document_name: str,
) -> str:
    """Format a single chunk with all useful metadata for Sonnet."""
    chunk_type = "supporting" if chunk.is_neighbor else "primary"

    section = " > ".join(chunk.section_hierarchy) if chunk.section_hierarchy else ""

    page_range = (
        f"page {chunk.page_start}"
        if chunk.page_start == chunk.page_end
        else f"pages {chunk.page_start}-{chunk.page_end}"
    )

    metadata_parts = [f'document="{document_name}"']
    if section:
        metadata_parts.append(f'section="{section}"')
    metadata_parts.append(f'location="{page_range}"')
    metadata_str = " ".join(metadata_parts)

    body_parts = []
    if chunk.contextual_prefix:
        body_parts.append(f"[Context: {chunk.contextual_prefix}]")
    body_parts.append(chunk.text)
    body = "\n\n".join(body_parts)

    return (
        f'<chunk id="{citation_id}" type="{chunk_type}" {metadata_str}>\n'
        f"{body}\n"
        f"</chunk>"
    )


def _format_chunks_block_single(
    chunks: list[RetrievedChunk],
    summaries: dict[UUID, dict[str, str]],
) -> tuple[str, dict[str, RetrievedChunk]]:
    """Format chunks for a single (non-decomposed) query.

    Returns:
        (formatted_text, chunk_id_map)
    """
    if not chunks:
        return "<chunks>\n(no chunks retrieved)\n</chunks>", {}

    lines = ["<chunks>"]
    chunk_id_map: dict[str, RetrievedChunk] = {}

    for i, chunk in enumerate(chunks, start=1):
        citation_id = str(i)
        chunk_id_map[citation_id] = chunk
        doc_name = summaries.get(chunk.document_id, {}).get("name", "Unknown Document")
        lines.append(_format_chunk(chunk, citation_id, doc_name))

    lines.append("</chunks>")
    return "\n".join(lines), chunk_id_map


def _format_chunks_block_decomposed(
    reformulated: ReformulatedQuery,
    chunks: list[RetrievedChunk],
    summaries: dict[UUID, dict[str, str]],
) -> tuple[str, dict[str, RetrievedChunk]]:
    """Format chunks grouped by sub-query for a decomposed query.

    Returns:
        (formatted_text, chunk_id_map)
    """
    sub_queries = reformulated.sub_queries or []
    if not sub_queries:
        return _format_chunks_block_single(chunks, summaries)

    lines = ["<chunks>"]
    chunk_id_map: dict[str, RetrievedChunk] = {}
    citation_counter = 1

    chunks_by_sub_query: dict[str, list[RetrievedChunk]] = {sq.query: [] for sq in sub_queries}
    orphan_chunks: list[RetrievedChunk] = []

    for chunk in chunks:
        if chunk.source_sub_query and chunk.source_sub_query in chunks_by_sub_query:
            chunks_by_sub_query[chunk.source_sub_query].append(chunk)
        else:
            orphan_chunks.append(chunk)

    for sq in sub_queries:
        sq_chunks = chunks_by_sub_query.get(sq.query, [])
        if not sq_chunks:
            continue
        lines.append(f'<sub_query text="{sq.query}" intent="{sq.intent}">')
        for chunk in sq_chunks:
            citation_id = str(citation_counter)
            chunk_id_map[citation_id] = chunk
            doc_name = summaries.get(chunk.document_id, {}).get("name", "Unknown Document")
            lines.append(_format_chunk(chunk, citation_id, doc_name))
            citation_counter += 1
        lines.append("</sub_query>")

    if orphan_chunks:
        lines.append("<additional_context>")
        for chunk in orphan_chunks:
            citation_id = str(citation_counter)
            chunk_id_map[citation_id] = chunk
            doc_name = summaries.get(chunk.document_id, {}).get("name", "Unknown Document")
            lines.append(_format_chunk(chunk, citation_id, doc_name))
            citation_counter += 1
        lines.append("</additional_context>")

    lines.append("</chunks>")
    return "\n".join(lines), chunk_id_map


def _format_synthesis_block(reformulated: ReformulatedQuery) -> str:
    """Format the synthesis instruction block for decomposed queries."""
    if reformulated.type != "decomposed" or not reformulated.synthesis_instruction:
        return ""
    return (
        "<synthesis_instruction>\n"
        f"{reformulated.synthesis_instruction}\n"
        "</synthesis_instruction>"
    )


def _format_query_block(original_query: str, language: str) -> str:
    """Format the user's query and language."""
    return (
        f'<user_query language="{language}">\n'
        f"{original_query}\n"
        "</user_query>"
    )


# ============================================================
# Token estimation
# ============================================================


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return len(text) // CHARS_PER_TOKEN


# ============================================================
# Main entry point
# ============================================================


def assemble_context(
    original_query: str,
    reformulated: ReformulatedQuery,
    history: ConversationHistory,
    chunks: list[RetrievedChunk],
    document_ids: list[UUID],
) -> AssembledContext:
    """Build the prompts for Sonnet answer generation.

    Pure text construction — no LLM calls. Fetches document short_descriptions
    from Supabase, then assembles a structured user prompt with conversation
    history, document context, retrieved chunks (numeric citations), synthesis
    instruction (if decomposed), and the original user query.

    Args:
        original_query: The user's raw query (NOT the reformulated one).
        reformulated: Output of step 2 — used for language, decomposition, synthesis.
        history: Output of step 1 — conversation history.
        chunks: Output of step 6 — chunks ready for generation.
        document_ids: The routed document IDs from step 3 (for fetching summaries).

    Returns:
        AssembledContext with system_prompt, user_prompt, chunk_id_map, and
        estimated_tokens.

    Raises:
        ValueError: If reformulated query type is clarification_needed.
    """
    if reformulated.type == "clarification_needed":
        raise ValueError(
            "Cannot assemble context for a clarification_needed query."
        )

    # Determine language for answer generation
    language = reformulated.language or "en"

    # Fetch document summaries from Supabase
    summaries = _fetch_document_summaries(document_ids)

    # Build sections
    history_block = _format_history_block(history)
    documents_block = _format_documents_block(summaries)

    if reformulated.type == "decomposed":
        chunks_block, chunk_id_map = _format_chunks_block_decomposed(
            reformulated, chunks, summaries
        )
    else:
        chunks_block, chunk_id_map = _format_chunks_block_single(chunks, summaries)

    synthesis_block = _format_synthesis_block(reformulated)
    query_block = _format_query_block(original_query, language)

    # Assemble final user prompt
    user_prompt_parts = []
    if history_block:
        user_prompt_parts.append(history_block)
    if documents_block:
        user_prompt_parts.append(documents_block)
    user_prompt_parts.append(chunks_block)
    if synthesis_block:
        user_prompt_parts.append(synthesis_block)
    user_prompt_parts.append(query_block)
    user_prompt_parts.append(
        f"Answer the user's query using only the chunks above. "
        f"Cite chunks inline as [N]. Answer in {language}."
    )

    user_prompt = "\n\n".join(user_prompt_parts)

    estimated_tokens = _estimate_tokens(SYSTEM_PROMPT) + _estimate_tokens(user_prompt)
    if estimated_tokens > TOKEN_SOFT_CAP:
        logger.warning(
            "Assembled prompt exceeds soft cap: ~%d tokens (cap=%d). "
            "Investigate upstream — chunks may be too large or too numerous.",
            estimated_tokens,
            TOKEN_SOFT_CAP,
        )

    return AssembledContext(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        chunk_id_map=chunk_id_map,
        estimated_tokens=estimated_tokens,
    )
