"""Query orchestrator — runs Steps 1-9 of the retrieval pipeline.

Top-level entry point: process_query()
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncGenerator
from typing import Any
from uuid import UUID

from models.retrieval import (
    AssembledContext,
    GeneratedAnswer,
    GroundingResult,
    QueryRequest,
    QueryResponse,
    ReformulatedQuery,
    RoutingDecision,
)
from services.traces import write_query_trace
from services.retriever.assembly import assemble_context
from services.retriever.conversations import (
    load_conversation_history,
    save_message,
)
from services.retriever.expansion import expand_neighbors
from services.retriever.generation import generate_answer, generate_answer_streaming
from services.retriever.grounding import verify_grounding
from services.retriever.reformulation import reformulate_query
from services.retriever.reranking import rerank_chunks
from services.retriever.routing import route_documents
from services.retriever.search import hybrid_search

logger = logging.getLogger(__name__)



async def process_query(request: QueryRequest) -> QueryResponse:
    """Run the full retrieval pipeline for a query.

    Steps 1-9 plus message persistence and retry-on-grounding-failure.
    """
    start_time = time.monotonic()

    # Save the user's question immediately so it's preserved even if generation fails
    await save_message(
        conversation_id=request.conversation_id,
        role="user",
        content=request.query,
    )

    try:
        # ============================================================
        # Step 1 — Load conversation history
        # ============================================================
        history = await load_conversation_history(
            conversation_id=request.conversation_id,
            client_id=request.client_id,
            copilot_id=request.copilot_id,
        )

        # ============================================================
        # Step 2 — Reformulate query
        # ============================================================
        reformulated = await reformulate_query(
            query=request.query,
            history=history,
        )

        # Branch: clarification needed
        if reformulated.type == "clarification_needed":
            assistant_msg = await _save_clarification_response(
                request=request,
                reformulated=reformulated,
                start_time=start_time,
            )
            return _build_clarification_response(
                message_id=UUID(assistant_msg["message_id"]),
                reformulated=reformulated,
                latency_ms=_elapsed_ms(start_time),
            )

        # ============================================================
        # Step 3 — Route documents (skip if user provided document_ids)
        # ============================================================
        routing = None
        if request.document_ids:
            document_ids = request.document_ids
        else:
            routing = await route_documents(
                reformulated=reformulated,
                client_id=request.client_id,
                copilot_id=request.copilot_id,
                original_query=request.query,
            )

            # Branch: ask user to pick
            if routing.action == "ask_user":
                assistant_msg = await _save_picker_response(
                    request=request,
                    reformulated=reformulated,
                    routing=routing,
                    start_time=start_time,
                )
                return _build_picker_response(
                    message_id=UUID(assistant_msg["message_id"]),
                    reformulated=reformulated,
                    routing=routing,
                    latency_ms=_elapsed_ms(start_time),
                )

            document_ids = routing.document_ids

        # ============================================================
        # Step 4 — Hybrid search
        # ============================================================
        raw_chunks = await hybrid_search(
            reformulated=reformulated,
            client_id=request.client_id,
            copilot_id=request.copilot_id,
            document_ids=document_ids,
        )

        if not raw_chunks:
            return await _save_and_return_no_results(
                request=request,
                reformulated=reformulated,
                document_ids=document_ids,
                start_time=start_time,
            )

        # ============================================================
        # Step 5 — Rerank
        # ============================================================
        reranked = await rerank_chunks(reformulated=reformulated, chunks=raw_chunks)

        if not reranked:
            return await _save_and_return_no_results(
                request=request,
                reformulated=reformulated,
                document_ids=document_ids,
                start_time=start_time,
            )

        # ============================================================
        # Step 6 — Expand neighbors
        # ============================================================
        expanded = await expand_neighbors(reformulated=reformulated, chunks=reranked)

        # ============================================================
        # Step 7 — Assemble context
        # ============================================================
        context = assemble_context(
            original_query=request.query,
            reformulated=reformulated,
            history=history,
            chunks=expanded,
            document_ids=document_ids,
        )

        # ============================================================
        # Step 8 — Generate answer
        # ============================================================
        generated = await generate_answer(context)

        # ============================================================
        # Step 9 — Verify grounding (with retry-once on failure)
        # ============================================================
        grounding = await verify_grounding(
            generated=generated,
            chunk_id_map=context.chunk_id_map,
        )

        if not grounding.is_grounded and len(generated.citations) > 0:
            logger.info(
                "Grounding failed on first attempt — retrying with stricter prompt"
            )
            generated = await _retry_generation_stricter(
                context=context,
                ungrounded_claims=grounding.ungrounded_claims,
            )
            grounding = await verify_grounding(
                generated=generated,
                chunk_id_map=context.chunk_id_map,
            )

            if not grounding.is_grounded:
                generated = GeneratedAnswer(
                    answer=(
                        "I couldn't reliably answer this question from the documentation. "
                        "Please consult the source documents directly."
                    ),
                    citations=[],
                    used_chunk_ids=[],
                )
                grounding = GroundingResult(
                    is_grounded=True,
                    confidence="none",
                    ungrounded_claims=[],
                    final_answer=generated.answer,
                    final_citations=[],
                )

        # ============================================================
        # Step 10 — Save assistant message and return
        # ============================================================
        latency_ms = _elapsed_ms(start_time)

        assistant_msg = await save_message(
            conversation_id=request.conversation_id,
            role="assistant",
            content=grounding.final_answer,
            reformulated_query=_reformulated_query_string(reformulated),
            query_intent=_intent_string(reformulated),
            routed_document_ids=document_ids,
            retrieved_chunk_ids=generated.used_chunk_ids,
            citations=grounding.final_citations,
            confidence=grounding.confidence,
            grounding_verified=grounding.is_grounded,
            latency_ms=latency_ms,
        )

        retried = not grounding.is_grounded or generated.answer.startswith("I couldn't reliably")

        write_query_trace(
            conversation_id=str(request.conversation_id),
            query=request.query,
            client_id=request.client_id,
            copilot_id=request.copilot_id,
            reformulated=reformulated,
            routing=routing if not request.document_ids else None,
            document_ids=document_ids,
            raw_chunks=raw_chunks,
            reranked_chunks=reranked,
            expanded_chunks=expanded,
            context=context,
            generated=generated,
            grounding=grounding,
            final_answer=grounding.final_answer,
            confidence=grounding.confidence,
            latency_ms=latency_ms,
            retried=retried,
        )

        return QueryResponse(
            message_id=UUID(assistant_msg["message_id"]),
            answer=grounding.final_answer,
            citations=grounding.final_citations,
            confidence=grounding.confidence,
            needs_clarification=False,
            clarification_question=None,
            needs_picker=False,
            picker_candidates=[],
            latency_ms=latency_ms,
            reformulated_query=_reformulated_query_string(reformulated),
            query_intent=_intent_string(reformulated),
            sub_queries=_sub_queries_strings(reformulated),
        )
    except Exception as exc:
        logger.exception("Pipeline failed for conversation %s", request.conversation_id)
        write_query_trace(
            conversation_id=str(request.conversation_id),
            query=request.query,
            client_id=request.client_id,
            copilot_id=request.copilot_id,
            error_message=str(exc)[:500],
            latency_ms=_elapsed_ms(start_time),
        )
        await save_message(
            conversation_id=request.conversation_id,
            role="assistant",
            content=f"An error occurred: {str(exc)[:200]}",
            confidence="none",
            grounding_verified=False,
            latency_ms=_elapsed_ms(start_time),
        )
        raise


async def process_query_streaming(
    request: QueryRequest,
) -> AsyncGenerator[dict[str, Any], None]:
    """Run the retrieval pipeline, streaming generation tokens via SSE events.

    Yields dicts with a "type" key:
      - {"type": "token", "text": "..."}
      - {"type": "clarification", ...}
      - {"type": "picker", ...}
      - {"type": "done", "answer": "...", "citations": [...], ...}
      - {"type": "error", "detail": "..."}
    """
    start_time = time.monotonic()

    await save_message(
        conversation_id=request.conversation_id,
        role="user",
        content=request.query,
    )

    try:
        # Steps 1-7: same as non-streaming
        history = await load_conversation_history(
            conversation_id=request.conversation_id,
            client_id=request.client_id,
            copilot_id=request.copilot_id,
        )

        reformulated = await reformulate_query(
            query=request.query,
            history=history,
        )

        if reformulated.type == "clarification_needed":
            assistant_msg = await _save_clarification_response(
                request=request, reformulated=reformulated, start_time=start_time,
            )
            yield {
                "type": "clarification",
                "message_id": assistant_msg["message_id"],
                "answer": reformulated.clarification_question or "Could you provide more detail?",
                "latency_ms": _elapsed_ms(start_time),
            }
            return

        routing = None
        if request.document_ids:
            document_ids = request.document_ids
        else:
            routing = await route_documents(
                reformulated=reformulated,
                client_id=request.client_id,
                copilot_id=request.copilot_id,
                original_query=request.query,
            )
            if routing.action == "ask_user":
                assistant_msg = await _save_picker_response(
                    request=request, reformulated=reformulated,
                    routing=routing, start_time=start_time,
                )
                candidates = [
                    {"document_id": str(c.document_id), "name": c.name, "short_description": c.short_description}
                    for c in routing.candidates
                ]
                yield {
                    "type": "picker",
                    "message_id": assistant_msg["message_id"],
                    "answer": routing.reason or "Please pick a document.",
                    "picker_candidates": candidates,
                    "latency_ms": _elapsed_ms(start_time),
                }
                return
            document_ids = routing.document_ids

        raw_chunks = await hybrid_search(
            reformulated=reformulated,
            client_id=request.client_id,
            copilot_id=request.copilot_id,
            document_ids=document_ids,
        )

        if not raw_chunks:
            resp = await _save_and_return_no_results(
                request=request, reformulated=reformulated,
                document_ids=document_ids, start_time=start_time,
            )
            yield {
                "type": "done",
                "message_id": str(resp.message_id),
                "answer": resp.answer,
                "citations": [],
                "confidence": "none",
                "latency_ms": resp.latency_ms,
            }
            return

        reranked = await rerank_chunks(reformulated=reformulated, chunks=raw_chunks)

        if not reranked:
            resp = await _save_and_return_no_results(
                request=request, reformulated=reformulated,
                document_ids=document_ids, start_time=start_time,
            )
            yield {
                "type": "done",
                "message_id": str(resp.message_id),
                "answer": resp.answer,
                "citations": [],
                "confidence": "none",
                "latency_ms": resp.latency_ms,
            }
            return

        expanded = await expand_neighbors(reformulated=reformulated, chunks=reranked)

        context = assemble_context(
            original_query=request.query,
            reformulated=reformulated,
            history=history,
            chunks=expanded,
            document_ids=document_ids,
        )

        # Step 8 — Stream generation
        generated = None
        async for item in generate_answer_streaming(context):
            if isinstance(item, str):
                yield {"type": "token", "text": item}
            else:
                generated = item

        if generated is None:
            yield {"type": "error", "detail": "Generation produced no result"}
            return

        # Step 9 — Grounding
        grounding = await verify_grounding(
            generated=generated,
            chunk_id_map=context.chunk_id_map,
        )

        if not grounding.is_grounded and len(generated.citations) > 0:
            generated = await _retry_generation_stricter(
                context=context,
                ungrounded_claims=grounding.ungrounded_claims,
            )
            grounding = await verify_grounding(
                generated=generated,
                chunk_id_map=context.chunk_id_map,
            )
            if not grounding.is_grounded:
                generated = GeneratedAnswer(
                    answer="I couldn't reliably answer this question from the documentation. Please consult the source documents directly.",
                    citations=[],
                    used_chunk_ids=[],
                )
                grounding = GroundingResult(
                    is_grounded=True,
                    confidence="none",
                    ungrounded_claims=[],
                    final_answer=generated.answer,
                    final_citations=[],
                )

        latency_ms = _elapsed_ms(start_time)

        assistant_msg = await save_message(
            conversation_id=request.conversation_id,
            role="assistant",
            content=grounding.final_answer,
            reformulated_query=_reformulated_query_string(reformulated),
            query_intent=_intent_string(reformulated),
            routed_document_ids=document_ids,
            retrieved_chunk_ids=generated.used_chunk_ids,
            citations=grounding.final_citations,
            confidence=grounding.confidence,
            grounding_verified=grounding.is_grounded,
            latency_ms=latency_ms,
        )

        final_citations = []
        for c in grounding.final_citations:
            if hasattr(c, "model_dump"):
                final_citations.append(c.model_dump())
            elif hasattr(c, "dict"):
                final_citations.append(c.dict())
            elif isinstance(c, dict):
                final_citations.append(c)
            else:
                final_citations.append({"chunk_id": str(c)})

        retried = not grounding.is_grounded or generated.answer.startswith("I couldn't reliably")

        # Yield done BEFORE writing trace — trace file writes trigger
        # watchfiles/uvicorn reload which would kill the SSE connection.
        yield {
            "type": "done",
            "message_id": assistant_msg["message_id"],
            "answer": grounding.final_answer,
            "citations": final_citations,
            "confidence": grounding.confidence,
            "latency_ms": latency_ms,
            "reformulated_query": _reformulated_query_string(reformulated),
            "query_intent": _intent_string(reformulated),
            "sub_queries": _sub_queries_strings(reformulated),
        }

        write_query_trace(
            conversation_id=str(request.conversation_id),
            query=request.query,
            client_id=request.client_id,
            copilot_id=request.copilot_id,
            reformulated=reformulated,
            routing=routing,
            document_ids=document_ids,
            raw_chunks=raw_chunks,
            reranked_chunks=reranked,
            expanded_chunks=expanded,
            context=context,
            generated=generated,
            grounding=grounding,
            final_answer=grounding.final_answer,
            confidence=grounding.confidence,
            latency_ms=latency_ms,
            retried=retried,
        )

    except Exception as exc:
        logger.exception("Streaming pipeline failed for conversation %s", request.conversation_id)
        write_query_trace(
            conversation_id=str(request.conversation_id),
            query=request.query,
            client_id=request.client_id,
            copilot_id=request.copilot_id,
            error_message=str(exc)[:500],
            latency_ms=_elapsed_ms(start_time),
        )
        await save_message(
            conversation_id=request.conversation_id,
            role="assistant",
            content=f"An error occurred: {str(exc)[:200]}",
            confidence="none",
            grounding_verified=False,
            latency_ms=_elapsed_ms(start_time),
        )
        yield {"type": "error", "detail": str(exc)[:200]}


# ============================================================
# Helpers
# ============================================================


def _elapsed_ms(start_time: float) -> int:
    return int((time.monotonic() - start_time) * 1000)


def _reformulated_query_string(reformulated: ReformulatedQuery) -> str | None:
    if reformulated.type == "single":
        return reformulated.reformulated_query
    if reformulated.type == "decomposed":
        return " | ".join(sq.query for sq in reformulated.sub_queries)
    return None


def _intent_string(reformulated: ReformulatedQuery) -> str | None:
    if reformulated.type == "single":
        return reformulated.intent
    if reformulated.type == "decomposed":
        return ",".join(sq.intent for sq in reformulated.sub_queries)
    return None


def _sub_queries_strings(reformulated: ReformulatedQuery) -> list[str] | None:
    if reformulated.type == "decomposed":
        return [sq.query for sq in reformulated.sub_queries]
    return None


async def _save_clarification_response(
    *,
    request: QueryRequest,
    reformulated: ReformulatedQuery,
    start_time: float,
) -> dict:
    return await save_message(
        conversation_id=request.conversation_id,
        role="assistant",
        content=reformulated.clarification_question or "Could you provide more detail?",
        confidence="none",
        grounding_verified=None,
        latency_ms=_elapsed_ms(start_time),
    )


def _build_clarification_response(
    *,
    message_id: UUID,
    reformulated: ReformulatedQuery,
    latency_ms: int,
) -> QueryResponse:
    return QueryResponse(
        message_id=message_id,
        answer=reformulated.clarification_question or "Could you provide more detail?",
        citations=[],
        confidence="none",
        needs_clarification=True,
        clarification_question=reformulated.clarification_question,
        needs_picker=False,
        picker_candidates=[],
        latency_ms=latency_ms,
        reformulated_query=None,
        query_intent=None,
        sub_queries=None,
    )


async def _save_picker_response(
    *,
    request: QueryRequest,
    reformulated: ReformulatedQuery,
    routing: RoutingDecision,
    start_time: float,
) -> dict:
    summary = (
        routing.reason
        or "Multiple documents could match — please pick which to search."
    )
    return await save_message(
        conversation_id=request.conversation_id,
        role="assistant",
        content=summary,
        confidence="none",
        grounding_verified=None,
        latency_ms=_elapsed_ms(start_time),
    )


def _build_picker_response(
    *,
    message_id: UUID,
    reformulated: ReformulatedQuery,
    routing: RoutingDecision,
    latency_ms: int,
) -> QueryResponse:
    candidates = [
        {
            "document_id": str(c.document_id),
            "name": c.name,
            "short_description": c.short_description,
        }
        for c in routing.candidates
    ]
    return QueryResponse(
        message_id=message_id,
        answer=routing.reason or "Please pick a document.",
        citations=[],
        confidence="none",
        needs_clarification=False,
        clarification_question=None,
        needs_picker=True,
        picker_candidates=candidates,
        latency_ms=latency_ms,
        reformulated_query=_reformulated_query_string(reformulated),
        query_intent=_intent_string(reformulated),
        sub_queries=_sub_queries_strings(reformulated),
    )


async def _save_and_return_no_results(
    *,
    request: QueryRequest,
    reformulated: ReformulatedQuery,
    document_ids: list[UUID],
    start_time: float,
) -> QueryResponse:
    answer_text = "I couldn't find relevant information in the documentation for this query."
    latency_ms = _elapsed_ms(start_time)

    msg = await save_message(
        conversation_id=request.conversation_id,
        role="assistant",
        content=answer_text,
        reformulated_query=_reformulated_query_string(reformulated),
        query_intent=_intent_string(reformulated),
        routed_document_ids=document_ids,
        retrieved_chunk_ids=[],
        citations=[],
        confidence="none",
        grounding_verified=None,
        latency_ms=latency_ms,
    )

    return QueryResponse(
        message_id=UUID(msg["message_id"]),
        answer=answer_text,
        citations=[],
        confidence="none",
        needs_clarification=False,
        clarification_question=None,
        needs_picker=False,
        picker_candidates=[],
        latency_ms=latency_ms,
        reformulated_query=_reformulated_query_string(reformulated),
        query_intent=_intent_string(reformulated),
        sub_queries=_sub_queries_strings(reformulated),
    )


async def _retry_generation_stricter(
    *,
    context: AssembledContext,
    ungrounded_claims: list[str],
) -> GeneratedAnswer:
    """Retry generation with a stricter prompt that warns about ungrounded claims."""
    claims_block = "\n".join(f"- {c}" for c in ungrounded_claims) or "(unspecified)"
    stricter_addendum = (
        "\n\nIMPORTANT — RETRY DUE TO GROUNDING FAILURE:\n"
        "The previous attempt produced unsupported claims:\n"
        f"{claims_block}\n\n"
        "Generate a new answer that:\n"
        "1. Does NOT include those unsupported claims unless directly supported by the chunks\n"
        "2. Cites EVERY factual statement with [N] markers\n"
        "3. Says 'I couldn't find this in the documentation' if information is genuinely missing\n"
    )
    stricter_context = AssembledContext(
        system_prompt=context.system_prompt + stricter_addendum,
        user_prompt=context.user_prompt,
        chunk_id_map=context.chunk_id_map,
        estimated_tokens=context.estimated_tokens,
    )
    return await generate_answer(stricter_context)
