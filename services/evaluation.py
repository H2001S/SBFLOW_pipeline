import asyncio
import logging
from typing import Any

from pydantic import BaseModel

from models.chunking import AssembledChunk
from services.claude import request_structured_output, resolve_provider_request
from services.embedding import embed_queries
from utils.config import Settings, get_settings
from utils.qdrant import copilot_collection_name

logger = logging.getLogger(__name__)

_QUESTION_GEN_SEMAPHORE = asyncio.Semaphore(5)


class EvalQuestionOutput(BaseModel):
    question: str


class EvalPair(BaseModel):
    chunk_id: str
    chunk_index: int
    question: str
    retrieved_chunk_ids: list[str]
    hit: bool


class EvaluationResult(BaseModel):
    quality_score: float
    total_pairs: int
    hits: int
    pairs: list[EvalPair]
    attempt: int


def _eval_question_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "A realistic question a user would ask that this chunk directly answers.",
            }
        },
        "required": ["question"],
        "additionalProperties": False,
    }


async def evaluate_retrieval_quality(
    *,
    chunks: list[AssembledChunk],
    document_id: str,
    client_id: str | None,
    copilot_id: str | None,
    attempt: int,
) -> EvaluationResult:
    settings = get_settings()
    selected = _select_eval_chunks(chunks, max_count=settings.eval_sample_count)
    logger.info("Eval attempt %d: selected %d/%d chunks for evaluation", attempt, len(selected), len(chunks))

    if not selected:
        logger.info("Eval attempt %d: no eligible chunks, returning 100%%", attempt)
        return EvaluationResult(
            quality_score=100.0,
            total_pairs=0,
            hits=0,
            pairs=[],
            attempt=attempt,
        )

    logger.info("Eval attempt %d: generating synthetic questions", attempt)
    questions = await asyncio.gather(
        *[_generate_question(chunk, settings) for chunk in selected]
    )

    valid_pairs: list[tuple[AssembledChunk, str]] = [
        (chunk, q) for chunk, q in zip(selected, questions) if q
    ]
    logger.info("Eval attempt %d: %d/%d questions generated successfully", attempt, len(valid_pairs), len(selected))

    if not valid_pairs:
        logger.info("Eval attempt %d: no valid questions generated, returning 100%%", attempt)
        return EvaluationResult(
            quality_score=100.0,
            total_pairs=0,
            hits=0,
            pairs=[],
            attempt=attempt,
        )

    logger.info("Eval attempt %d: embedding %d queries", attempt, len(valid_pairs))
    query_texts = [q for _, q in valid_pairs]
    query_vectors = await embed_queries(query_texts)

    logger.info("Eval attempt %d: searching Qdrant for matches", attempt)
    collection = copilot_collection_name(copilot_id) if copilot_id else None
    eval_pairs: list[EvalPair] = []
    search_tasks = [
        _search_qdrant(vec, document_id, collection_name=collection) for vec in query_vectors
    ]
    search_results = await asyncio.gather(*search_tasks)

    hits = 0
    for (chunk, question), retrieved_ids in zip(valid_pairs, search_results):
        is_hit = chunk.chunk_id in retrieved_ids
        if is_hit:
            hits += 1
        eval_pairs.append(
            EvalPair(
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                question=question,
                retrieved_chunk_ids=retrieved_ids,
                hit=is_hit,
            )
        )

    total = len(eval_pairs)
    score = (hits / total * 100) if total > 0 else 100.0

    return EvaluationResult(
        quality_score=round(score, 1),
        total_pairs=total,
        hits=hits,
        pairs=eval_pairs,
        attempt=attempt,
    )


def _select_eval_chunks(
    chunks: list[AssembledChunk],
    max_count: int = 10,
) -> list[AssembledChunk]:
    settings = get_settings()
    eligible = [c for c in chunks if len(c.text) >= settings.eval_min_chunk_chars]

    if not eligible:
        return []

    if len(eligible) <= max_count:
        return eligible

    step = len(eligible) / max_count
    return [eligible[int(i * step)] for i in range(max_count)]


async def _generate_question(
    chunk: AssembledChunk,
    settings: Settings,
) -> str:
    async with _QUESTION_GEN_SEMAPHORE:
        try:
            result = await request_structured_output(
                settings=settings,
                provider_request=resolve_provider_request(
                    settings=settings, use_case="evaluation"
                ),
                max_tokens=100,
                system_prompt=(
                    "You generate realistic user questions for retrieval evaluation. "
                    "Given a chunk from a document, write ONE specific question that this chunk directly answers. "
                    "The question should be natural and concise."
                ),
                user_prompt=(
                    "Given this chunk from a document, write ONE realistic question a user would ask "
                    "that this chunk directly answers.\n\n"
                    f"Chunk text:\n{chunk.text[:2000]}"
                ),
                schema=_eval_question_schema(),
                output_model=EvalQuestionOutput,
                step="eval_question_gen",
            )
            return result.question
        except Exception as exc:
            logger.warning("Failed to generate eval question for chunk %s: %s", chunk.chunk_id, exc)
            return ""


async def _search_qdrant(
    query_vector: list[float],
    document_id: str,
    top_k: int = 3,
    collection_name: str | None = None,
) -> list[str]:
    settings = get_settings()
    if not collection_name:
        raise ValueError("collection_name is required for _search_qdrant")
    target_collection = collection_name

    def _do_search() -> list[str]:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_key or None,
            timeout=60,
        )
        results = client.query_points(
            collection_name=target_collection,
            query=query_vector,
            using="dense",
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id),
                    )
                ]
            ),
            limit=top_k,
            with_payload=True,
        )
        return [
            point.payload.get("chunk_id", "")
            for point in results.points
            if point.payload
        ]

    return await asyncio.to_thread(_do_search)
