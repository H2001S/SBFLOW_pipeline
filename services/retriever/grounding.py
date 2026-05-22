"""Grounding verification for the retrieval pipeline.

Takes the GeneratedAnswer from step 8 and verifies that each factual claim
in the answer is supported by at least one cited chunk. Uses Haiku 4.5 with
structured output. Returns a GroundingResult with is_grounded verdict and
confidence level.

This step does NOT retry. The orchestrator (step 10) owns retry logic.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import BaseModel

from models.retrieval import (
    GeneratedAnswer,
    GroundingResult,
    RetrievedChunk,
)
from services.claude import request_structured_output, resolve_provider_request
from utils.config import get_settings

logger = logging.getLogger(__name__)


MAX_TOKENS = 800


# ============================================================
# System prompt
# ============================================================


SYSTEM_PROMPT = """You are a grounding verifier for a technical documentation copilot.

Your job is to determine whether a generated answer is properly supported by the documentation chunks that were cited in it.

VERIFICATION CRITERIA

A claim is "grounded" if a careful reader would accept it based on the cited chunks. This means:

- Direct restatement of chunk content is grounded.
- Reasonable paraphrasing or simplification is grounded.
- Direct inference (e.g., "press button X" when the chunk says "button X starts pairing") is grounded.
- Adding qualifiers, intent, or guidance not stated in the chunks is NOT grounded.
- Combining details from multiple chunks into one claim is grounded if each detail is supported.
- Inventing specific values, names, procedures, or steps that are not in the chunks is NOT grounded.

WHAT NOT TO VERIFY

Do not verify the following — they don't make factual claims:
- Headers and section titles ("Initial Setup:", "Step 1: ...", "## Method 2")
- Transitional sentences ("To configure the extender via WPS:", "Then for all users:")
- Summaries of what's about to be said ("Here are the steps to follow:")
- Markdown structural elements (numbered list markers, bold labels)

Focus only on factual claims about how the device works, specific values, procedures, settings, behaviors, and outcomes.

VERDICT

Return one of:
- is_grounded=true, confidence="high": all factual claims are clearly supported by cited chunks.
- is_grounded=true, confidence="medium": claims are mostly supported but include minor inferences or paraphrasing that could be debated.
- is_grounded=false, confidence="low": one or more factual claims are not supported by any cited chunk, but most of the answer is okay.
- is_grounded=false, confidence="none": multiple factual claims are unsupported, or critical content is fabricated.

For ungrounded_claims, list each specific factual claim from the answer that is not supported by the cited chunks. Use direct quotes from the answer (the claim text exactly as it appears). Empty list if everything is grounded.

OUTPUT FORMAT

Return a JSON object matching this schema exactly:

{
  "is_grounded": true,
  "confidence": "high",
  "ungrounded_claims": []
}

Or:

{
  "is_grounded": false,
  "confidence": "low",
  "ungrounded_claims": ["The device supports voice control via Alexa.", "Setup takes approximately 30 seconds."]
}
"""


# ============================================================
# JSON schema for structured output
# ============================================================


def _grounding_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "is_grounded": {
                "type": "boolean",
                "description": "Overall verdict — whether the answer is properly grounded in the cited chunks.",
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low", "none"],
                "description": "Confidence level for the verdict.",
            },
            "ungrounded_claims": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of specific factual claims from the answer that are not supported by any cited chunk. Use direct quotes from the answer.",
            },
        },
        "required": ["is_grounded", "confidence", "ungrounded_claims"],
        "additionalProperties": False,
    }


# ============================================================
# Inner model for structured output validation
# ============================================================


class _Verdict(BaseModel):
    is_grounded: bool
    confidence: Literal["high", "medium", "low", "none"]
    ungrounded_claims: list[str]


# ============================================================
# Helper — build the user prompt
# ============================================================


def _build_user_prompt(
    answer: str,
    cited_chunks: list[tuple[str, RetrievedChunk]],
) -> str:
    """Build the verification prompt with the answer and cited chunks.

    Args:
        answer: The generated answer text.
        cited_chunks: List of (citation_id, chunk) for chunks that were cited.
    """
    lines = ["<answer>", answer, "</answer>", "", "<cited_chunks>"]

    for citation_id, chunk in cited_chunks:
        section = " > ".join(chunk.section_hierarchy) if chunk.section_hierarchy else ""
        location = (
            f"page {chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"pages {chunk.page_start}-{chunk.page_end}"
        )
        chunk_meta = f'id="{citation_id}" location="{location}"'
        if section:
            chunk_meta += f' section="{section}"'

        body_parts = []
        if chunk.contextual_prefix:
            body_parts.append(f"[Context: {chunk.contextual_prefix}]")
        body_parts.append(chunk.text)
        body = "\n\n".join(body_parts)

        lines.append(f"<chunk {chunk_meta}>")
        lines.append(body)
        lines.append("</chunk>")

    lines.append("</cited_chunks>")
    lines.append("")
    lines.append(
        "Verify whether the factual claims in <answer> are grounded in <cited_chunks>. "
        "Output ONLY the JSON verdict."
    )

    return "\n".join(lines)


# ============================================================
# Main entry point
# ============================================================


async def verify_grounding(
    generated: GeneratedAnswer,
    chunk_id_map: dict[str, RetrievedChunk],
) -> GroundingResult:
    """Verify that the generated answer is grounded in the cited chunks.

    Skips verification entirely if no citations were made (nothing to verify).
    Otherwise calls Haiku to evaluate grounding and returns a GroundingResult.

    The retry logic on failed grounding lives in the orchestrator (step 10),
    not here. This function just verifies.

    Args:
        generated: Output of step 8 — the generated answer.
        chunk_id_map: Output of step 7 — map from citation_id to chunk.

    Returns:
        GroundingResult with is_grounded, confidence, ungrounded_claims.
        For non-cited answers (no citations to verify), returns is_grounded=true
        with confidence="none" and final_answer/final_citations passed through.
    """
    # Short-circuit: no citations means nothing to verify.
    if not generated.citations:
        logger.debug("Skipping grounding verification — no citations in answer")
        return GroundingResult(
            is_grounded=True,
            confidence="none",
            ungrounded_claims=[],
            final_answer=generated.answer,
            final_citations=generated.citations,
        )

    # Build list of (citation_id, chunk) for cited chunks only.
    cited_chunks: list[tuple[str, RetrievedChunk]] = []
    cited_chunk_ids = set(generated.used_chunk_ids)
    for citation_id, chunk in chunk_id_map.items():
        if chunk.chunk_id in cited_chunk_ids:
            cited_chunks.append((citation_id, chunk))

    if not cited_chunks:
        logger.warning(
            "Answer has %d citations but no chunks could be matched in chunk_id_map",
            len(generated.citations),
        )
        return GroundingResult(
            is_grounded=False,
            confidence="none",
            ungrounded_claims=["Citations could not be matched to retrieved chunks"],
            final_answer=generated.answer,
            final_citations=generated.citations,
        )

    settings = get_settings()
    provider_request = resolve_provider_request(
        settings=settings,
        use_case="grounding",
    )

    user_prompt = _build_user_prompt(generated.answer, cited_chunks)

    verdict = await request_structured_output(
        settings=settings,
        provider_request=provider_request,
        max_tokens=MAX_TOKENS,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=_grounding_schema(),
        output_model=_Verdict,
        step="grounding",
    )

    logger.debug(
        "Grounding verdict: is_grounded=%s confidence=%s ungrounded_claims=%d",
        verdict.is_grounded,
        verdict.confidence,
        len(verdict.ungrounded_claims),
    )

    return GroundingResult(
        is_grounded=verdict.is_grounded,
        confidence=verdict.confidence,
        ungrounded_claims=verdict.ungrounded_claims,
        final_answer=generated.answer,
        final_citations=generated.citations,
    )
