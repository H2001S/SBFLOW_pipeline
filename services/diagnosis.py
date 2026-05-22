import logging
from typing import Any

from pydantic import BaseModel, Field

from models.chunking import AssembledChunk
from models.document import DocumentStrategy
from services.claude import request_structured_output, resolve_provider_request
from services.evaluation import EvalPair
from utils.config import get_settings

logger = logging.getLogger(__name__)


class DiagnosisOutput(BaseModel):
    diagnosis: str
    target_chunk_tokens: int
    max_chunk_tokens: int
    chunk_boundaries: list[str]
    never_split: list[str]
    overlap_strategy: str
    primary_driver: str | None = None
    secondary_driver: str | None = None
    attach_rules: list[str] = Field(default_factory=list)


def _diagnosis_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "diagnosis": {
                "type": "string",
                "description": "Brief explanation of what went wrong with retrieval and what changes will help.",
            },
            "target_chunk_tokens": {
                "type": "integer",
                "description": "Adjusted target chunk size in tokens.",
            },
            "max_chunk_tokens": {
                "type": "integer",
                "description": "Adjusted maximum chunk size in tokens.",
            },
            "chunk_boundaries": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Adjusted chunk boundary signals.",
            },
            "never_split": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Adjusted never-split rules.",
            },
            "overlap_strategy": {
                "type": "string",
                "description": "Adjusted overlap strategy description.",
            },
            "primary_driver": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "Adjusted primary chunking driver, or null to keep current.",
            },
            "secondary_driver": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "Adjusted secondary chunking driver, or null to keep current.",
            },
            "attach_rules": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Adjusted attachment rules.",
            },
        },
        "required": [
            "diagnosis",
            "target_chunk_tokens",
            "max_chunk_tokens",
            "chunk_boundaries",
            "never_split",
            "overlap_strategy",
            "primary_driver",
            "secondary_driver",
            "attach_rules",
        ],
        "additionalProperties": False,
    }


DIAGNOSIS_SYSTEM_PROMPT = """You are a retrieval quality diagnostician for a document chunking pipeline.
Given a set of failed retrieval pairs (questions that should have matched their source chunk but didn't),
analyze the failures and recommend adjustments to the chunking strategy.

Consider these common failure modes:
- Chunks too large: questions match a broad region but not the specific chunk
- Chunks too small: important context is split across chunks
- Wrong boundaries: chunk splits occur in the middle of logical units
- Missing overlap: related content at chunk edges is lost

Recommend concrete changes to chunk size, boundaries, overlap, and drivers."""


async def diagnose_and_adjust_strategy(
    *,
    failed_pairs: list[EvalPair],
    chunks: list[AssembledChunk],
    current_strategy: DocumentStrategy,
    quality_score: float,
    attempt: int,
) -> DiagnosisOutput:
    settings = get_settings()
    logger.info(
        "Diagnosing retrieval failures: score=%.0f%% attempt=%d failed_pairs=%d",
        quality_score, attempt, len(failed_pairs),
    )

    chunk_lookup = {c.chunk_id: c for c in chunks}

    failure_descriptions = []
    for pair in failed_pairs[:10]:
        source_chunk = chunk_lookup.get(pair.chunk_id)
        source_text = source_chunk.text[:500] if source_chunk else "(not found)"
        failure_descriptions.append(
            f"Question: {pair.question}\n"
            f"Expected chunk: {pair.chunk_id} (index {pair.chunk_index})\n"
            f"Source text excerpt: {source_text}\n"
            f"Retrieved instead: {', '.join(pair.retrieved_chunk_ids) or 'nothing'}"
        )

    failures_text = "\n---\n".join(failure_descriptions)

    user_prompt = (
        f"Retrieval quality score: {quality_score:.0f}% (attempt {attempt})\n\n"
        f"Current strategy:\n"
        f"  primary_driver: {current_strategy.primary_driver}\n"
        f"  secondary_driver: {current_strategy.secondary_driver}\n"
        f"  target_chunk_tokens: {current_strategy.target_chunk_tokens}\n"
        f"  max_chunk_tokens: {current_strategy.max_chunk_tokens}\n"
        f"  chunk_boundaries: {current_strategy.chunk_boundaries}\n"
        f"  never_split: {current_strategy.never_split}\n"
        f"  overlap_strategy: {current_strategy.overlap_strategy}\n"
        f"  attach_rules: {current_strategy.attach_rules}\n\n"
        f"Failed retrieval pairs:\n{failures_text}\n\n"
        f"Diagnose the failures and recommend adjusted chunking parameters."
    )

    logger.info("Requesting diagnosis from Sonnet")
    return await request_structured_output(
        settings=settings,
        provider_request=resolve_provider_request(
            settings=settings, use_case="strategy"
        ),
        max_tokens=600,
        system_prompt=DIAGNOSIS_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=_diagnosis_schema(),
        output_model=DiagnosisOutput,
        step="eval_diagnosis",
    )


def apply_diagnosis_to_strategy(
    current_strategy: DocumentStrategy,
    diagnosis: DiagnosisOutput,
) -> DocumentStrategy:
    logger.info("Applying diagnosis: %s", diagnosis.diagnosis[:200])
    data = current_strategy.model_dump(mode="json")

    data["target_chunk_tokens"] = diagnosis.target_chunk_tokens
    data["max_chunk_tokens"] = diagnosis.max_chunk_tokens
    data["chunk_boundaries"] = diagnosis.chunk_boundaries
    data["never_split"] = diagnosis.never_split
    data["overlap_strategy"] = diagnosis.overlap_strategy
    data["attach_rules"] = diagnosis.attach_rules

    if diagnosis.primary_driver is not None:
        data["primary_driver"] = diagnosis.primary_driver
        data["semantic_unit"] = diagnosis.primary_driver
    if diagnosis.secondary_driver is not None:
        data["secondary_driver"] = diagnosis.secondary_driver

    return DocumentStrategy.model_validate(data)
