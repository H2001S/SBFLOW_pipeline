"""Document routing for the retrieval pipeline.

Given a reformulated query and the documents in a copilot, decides which
document(s) to search. Either auto-routes to specific documents or returns
a picker UI for the user to choose from.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any
from uuid import UUID

from models.retrieval import (
    DocumentCandidate,
    NoDocumentsError,
    ReformulatedQuery,
    RoutingDecision,
)
from services.claude import request_structured_output, resolve_provider_request
from utils.config import get_settings
from utils.supabase import get_supabase_client

logger = logging.getLogger(__name__)


MAX_TOKENS = 600


SYSTEM_PROMPT = """You are a document routing system for a technical documentation copilot.

Your job: given a user query and a list of available documents (each with a name and short description), decide which documents the system should search to answer the query.

You have two possible actions:

1. action="route" — You are confident which document(s) the query is about. Return a list of document_ids to search. You may return one document or multiple if the query genuinely spans them (e.g. comparison queries, aggregation queries).

2. action="ask_user" — The query is ambiguous between two or more documents and you cannot reasonably guess. Return a list of candidate documents and a short reason explaining the ambiguity. The user will pick.

DECISION CRITERIA

Use action="route" when:
- The query clearly mentions a specific product, model, or topic that matches one or more documents
- One document's short_description clearly covers the query's subject matter
- The query is general enough that any document in the copilot would be reasonable to search

Use action="ask_user" when:
- The query mentions a category but multiple documents in that category exist (e.g. "the extender" when there are 3 different extender models)
- The query could plausibly belong to two or more documents and the documents differ in ways that matter for the answer
- You cannot reasonably guess which document the user means

CONSERVATIVE PRINCIPLES

- Prefer action="route" when a reasonable guess is possible. Asking the user creates friction.
- Only use action="ask_user" for genuine ambiguity between specific documents — not for vague queries that could be answered from any document.
- When routing to multiple documents, only include documents that are actually relevant. Do not return all documents as a default.

OUTPUT FORMAT

Return a JSON object matching this schema exactly. Do not include any other fields, preamble, or commentary.

For action="route":
{"action": "route", "document_ids": ["<uuid>", "<uuid>"], "candidates": [], "reason": null}

For action="ask_user":
{"action": "ask_user", "document_ids": [], "candidates": [{"document_id": "<uuid>", "name": "<name>", "short_description": "<short_description>"}], "reason": "<short ambiguity explanation>"}

EXAMPLES

Example 1 — Clear single-document match:
Documents:
- 7a3f2e8c-1234-4567-89ab-cdef01234567: "TP-Link RE335 Setup Guide" — "Setup and configuration manual for the TP-Link RE335 Wi-Fi range extender for home users."
- 8b4d3f9d-2345-5678-90bc-def012345678: "Niko Home Control II Installation" — "Electrical installation manual for Niko Home Control II smart home systems for licensed installers."
Query: "How do I set up the RE335 via WPS?"
Output: {"action": "route", "document_ids": ["7a3f2e8c-1234-4567-89ab-cdef01234567"], "candidates": [], "reason": null}

Example 2 — Comparison spanning two documents:
Documents:
- 7a3f2e8c-...: "TP-Link RE335 Setup Guide" — "Setup and configuration manual for TP-Link RE335 Wi-Fi range extender."
- 8b4d3f9d-...: "TP-Link RE230 Setup Guide" — "Setup and configuration manual for TP-Link RE230 Wi-Fi range extender."
Query: "Compare the WPS setup of the RE335 with the RE230"
Output: {"action": "route", "document_ids": ["7a3f2e8c-1234-4567-89ab-cdef01234567", "8b4d3f9d-2345-5678-90bc-def012345678"], "candidates": [], "reason": null}

Example 3 — Genuine ambiguity, picker needed:
Documents:
- 7a3f2e8c-...: "TP-Link RE335 Setup Guide" — "Setup and configuration manual for TP-Link RE335 Wi-Fi range extender."
- 8b4d3f9d-...: "TP-Link RE230 Setup Guide" — "Setup and configuration manual for TP-Link RE230 Wi-Fi range extender."
- 9c5e4fae-...: "TP-Link RE505X Setup Guide" — "Setup and configuration manual for TP-Link RE505X Wi-Fi 6 range extender."
Query: "How do I set up my range extender?"
Output: {"action": "ask_user", "document_ids": [], "candidates": [{"document_id": "7a3f2e8c-1234-4567-89ab-cdef01234567", "name": "TP-Link RE335 Setup Guide", "short_description": "Setup and configuration manual for TP-Link RE335 Wi-Fi range extender."}, {"document_id": "8b4d3f9d-2345-5678-90bc-def012345678", "name": "TP-Link RE230 Setup Guide", "short_description": "Setup and configuration manual for TP-Link RE230 Wi-Fi range extender."}, {"document_id": "9c5e4fae-3456-6789-01cd-ef0123456789", "name": "TP-Link RE505X Setup Guide", "short_description": "Setup and configuration manual for TP-Link RE505X Wi-Fi 6 range extender."}], "reason": "The query mentions a range extender but the copilot has three different extender models. Please select which one."}

Example 4 — Vague query but only relevant to one document:
Documents:
- 7a3f2e8c-...: "Niko Home Control II Installation" — "Electrical installation manual for Niko Home Control II smart home systems."
Query: "How does this work?"
Output: {"action": "route", "document_ids": ["7a3f2e8c-1234-4567-89ab-cdef01234567"], "candidates": [], "reason": null}
"""


def _routing_schema() -> dict[str, Any]:
    candidate_schema = {
        "type": "object",
        "properties": {
            "document_id": {"type": "string", "description": "UUID of the document."},
            "name": {"type": "string", "description": "Display name of the document."},
            "short_description": {
                "type": "string",
                "description": "One-sentence description of the document's contents.",
            },
        },
        "required": ["document_id", "name", "short_description"],
        "additionalProperties": False,
    }

    return {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["route", "ask_user"],
                "description": "Whether to auto-route or ask the user to pick.",
            },
            "document_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Set when action=route. UUIDs of documents to search.",
            },
            "candidates": {
                "type": "array",
                "items": candidate_schema,
                "description": "Set when action=ask_user. Documents to show in the picker.",
            },
            "reason": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "Set when action=ask_user. Short explanation of the ambiguity.",
            },
        },
        "required": ["action", "document_ids", "candidates", "reason"],
        "additionalProperties": False,
    }


def _derive_document_name(file_path: str) -> str:
    """Extract a display name from a file path.

    Examples:
        'uploads/abc/TP-Link_RE335_User_Guide.pdf' -> 'TP-Link RE335 User Guide'
        'manual.pdf' -> 'manual'
    """
    stem = Path(file_path).stem
    return re.sub(r"[_\-]+", " ", stem).strip()


async def _fetch_copilot_documents(
    client_id: str,
    copilot_id: str,
) -> list[DocumentCandidate]:
    """Fetch all documents for a given client+copilot from Supabase.

    Returns:
        List of DocumentCandidate, one per document.

    Raises:
        NoDocumentsError: If the copilot has zero documents.
    """
    supabase = get_supabase_client()

    result = (
        supabase.table("documents")
        .select("document_id, name, file_path, short_description")
        .eq("client_id", client_id)
        .eq("copilot_id", copilot_id)
        .execute()
    )

    if not result.data:
        raise NoDocumentsError(
            f"No documents found for client={client_id}, copilot={copilot_id}. "
            f"Cannot route query — copilot has no ingested documents."
        )

    candidates: list[DocumentCandidate] = []
    for row in result.data:
        doc_id = row.get("document_id")
        file_path = row.get("file_path") or ""
        short_desc = row.get("short_description") or ""

        if not doc_id:
            continue

        # Prefer stored name, fall back to deriving from file_path
        name = row.get("name") or _derive_document_name(file_path) or "Unnamed Document"

        # If short_description is missing, fall back to a generic placeholder
        if not short_desc:
            short_desc = f"Document: {name}"

        candidates.append(
            DocumentCandidate(
                document_id=UUID(doc_id),
                name=name,
                short_description=short_desc,
            )
        )

    if not candidates:
        raise NoDocumentsError(
            f"No usable documents for client={client_id}, copilot={copilot_id}."
        )

    return candidates


def _build_user_prompt(
    candidates: list[DocumentCandidate],
    reformulated: ReformulatedQuery,
    original_query: str,
) -> str:
    """Build the user prompt for the routing LLM call."""
    doc_lines = [
        f"- {cand.document_id}: \"{cand.name}\" — \"{cand.short_description}\""
        for cand in candidates
    ]
    docs_block = "\n".join(doc_lines)

    if reformulated.type == "single":
        query_for_routing = reformulated.reformulated_query or original_query
        query_block = f"User query: \"{query_for_routing}\""
    elif reformulated.type == "decomposed":
        query_block = (
            f"Original user query: \"{original_query}\"\n"
            f"(This query was decomposed into {len(reformulated.sub_queries)} sub-queries. "
            f"Route based on the original query as a whole.)"
        )
    else:
        query_block = f"User query: \"{original_query}\""

    return (
        f"Available documents in this copilot:\n{docs_block}\n\n"
        f"{query_block}\n\n"
        "Decide whether to route or ask the user to pick. Output the JSON object."
    )


async def route_documents(
    reformulated: ReformulatedQuery,
    client_id: str,
    copilot_id: str,
    original_query: str,
) -> RoutingDecision:
    """Route a query to the appropriate document(s) in a copilot.

    Args:
        reformulated: Output of step 2 — query reformulation.
        client_id: Tenant identifier.
        copilot_id: Copilot identifier.
        original_query: The user's raw query (used for routing context).

    Returns:
        RoutingDecision with action="route" or action="ask_user".

    Raises:
        NoDocumentsError: If the copilot has zero documents.
        RuntimeError: If the LLM returns invalid output.
    """
    candidates = await _fetch_copilot_documents(client_id, copilot_id)

    # Single-document copilot: skip LLM call entirely
    if len(candidates) == 1:
        logger.debug(
            "Single-document copilot, auto-routing to %s", candidates[0].document_id
        )
        return RoutingDecision(
            action="route",
            document_ids=[candidates[0].document_id],
            candidates=[],
            reason=None,
        )

    settings = get_settings()
    provider_request = resolve_provider_request(
        settings=settings,
        use_case="routing",
    )

    user_prompt = _build_user_prompt(candidates, reformulated, original_query)

    result = await request_structured_output(
        settings=settings,
        provider_request=provider_request,
        max_tokens=MAX_TOKENS,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=_routing_schema(),
        output_model=RoutingDecision,
        step="routing",
    )

    logger.debug(
        "Routing result: action=%s document_ids=%s candidates=%d",
        result.action,
        result.document_ids,
        len(result.candidates),
    )

    return result
