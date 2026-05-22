"""Answer generation for the retrieval pipeline.

Takes the AssembledContext from step 7 and uses Sonnet 4.5 to generate
the answer with inline numeric citations. Parses [N] markers from the
output, maps them back to chunks, and returns a GeneratedAnswer.
"""

from __future__ import annotations

import asyncio
import json as json_mod
import logging
import re
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from models.retrieval import (
    AssembledContext,
    Citation,
    GeneratedAnswer,
    RetrievedChunk,
)
from services.claude import resolve_provider_request
from utils.config import get_settings
from utils.costs import get_cost_tracker

logger = logging.getLogger(__name__)


# ============================================================
# Constants
# ============================================================

MAX_TOKENS = 2048
TEMPERATURE = 0.0
ANTHROPIC_VERSION = "2023-06-01"
RETRYABLE_STATUS_CODES = {408, 429, 502, 503}


# Regex patterns for citation parsing.
# Matches [N], [N,M], [N, M], [N,M,O], etc. — comma-separated lists inside brackets.
# Example matches: [1], [3], [1,2], [1, 2, 5]
CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


# ============================================================
# Citation parsing
# ============================================================


def _parse_citations_from_answer(
    answer_text: str,
    chunk_id_map: dict[str, RetrievedChunk],
) -> tuple[list[Citation], list[str]]:
    """Parse [N] citations from the answer text and map them to Citation objects.

    Handles formats: [N], [N,M], [N, M], and adjacent [N][M].

    Args:
        answer_text: The answer text from Sonnet.
        chunk_id_map: Map from citation_id ("1", "2", ...) to RetrievedChunk.

    Returns:
        (citations, used_chunk_ids):
        - citations: list of Citation objects (one per unique cited chunk, in citation order)
        - used_chunk_ids: list of unique chunk_ids that were cited
    """
    cited_ids_in_order: list[str] = []
    seen: set[str] = set()

    for match in CITATION_PATTERN.finditer(answer_text):
        # match.group(1) is the inside-of-brackets content, e.g. "1" or "1,2,3"
        for raw_id in match.group(1).split(","):
            cid = raw_id.strip()
            if not cid:
                continue
            if cid in seen:
                continue
            if cid not in chunk_id_map:
                logger.warning(
                    "Answer cited chunk [%s] but no matching chunk in chunk_id_map (have IDs: %s)",
                    cid,
                    sorted(chunk_id_map.keys()),
                )
                continue
            seen.add(cid)
            cited_ids_in_order.append(cid)

    citations: list[Citation] = []
    used_chunk_ids: list[str] = []

    for cid in cited_ids_in_order:
        chunk = chunk_id_map[cid]
        section = " > ".join(chunk.section_hierarchy) if chunk.section_hierarchy else None
        page = chunk.page_start
        citations.append(
            Citation(
                chunk_id=chunk.chunk_id,
                document_name=chunk.document_name or "Unknown Document",
                page=page,
                section=section,
                quote=None,
            )
        )
        used_chunk_ids.append(chunk.chunk_id)

    return citations, used_chunk_ids


# ============================================================
# Sonnet API call
# ============================================================


async def _call_generation(
    *,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Call Sonnet to generate the answer text. Returns raw answer text."""
    settings = get_settings()
    provider_request = resolve_provider_request(
        settings=settings,
        use_case="generation",
    )

    timeout_seconds = max(float(settings.anthropic_timeout_seconds), 30.0)
    timeout = httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 30.0))

    if provider_request.protocol == "openrouter_chat":
        payload = {
            "model": provider_request.model_name,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    else:
        payload = {
            "model": provider_request.model_name,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }

    async with httpx.AsyncClient(timeout=timeout) as client:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = await client.post(
                    provider_request.api_url,
                    headers=provider_request.headers,
                    json=payload,
                )
                if response.status_code in RETRYABLE_STATUS_CODES:
                    last_exc = RuntimeError(
                        f"Generation API returned {response.status_code}"
                    )
                    await asyncio.sleep(min(2 ** attempt, 8))
                    continue
                response.raise_for_status()
                data = response.json()

                # Extract text from response
                answer_text = _extract_text_from_response(data, provider_request.protocol)

                # Log usage to cost tracker
                tracker = get_cost_tracker()
                if tracker is not None:
                    usage = data.get("usage", {}) if isinstance(data, dict) else {}
                    if isinstance(usage, dict):
                        if provider_request.protocol == "openrouter_chat":
                            input_tokens = usage.get("prompt_tokens", 0)
                            output_tokens = usage.get("completion_tokens", 0)
                        else:
                            input_tokens = usage.get("input_tokens", 0)
                            output_tokens = usage.get("output_tokens", 0)
                        cache_creation = usage.get("cache_creation_input_tokens", 0)
                        cache_read = usage.get("cache_read_input_tokens", 0)
                        if input_tokens or output_tokens:
                            tracker.add(
                                step="generation",
                                model=provider_request.model_name,
                                input_tokens=input_tokens,
                                output_tokens=output_tokens,
                                cache_creation_input_tokens=cache_creation,
                                cache_read_input_tokens=cache_read,
                            )

                return answer_text
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    f"Generation API failed: {exc.response.status_code} {exc.response.text[:500]}"
                ) from exc
            except RuntimeError:
                raise
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(min(2 ** attempt, 8))

    raise RuntimeError(f"Generation API failed after 3 attempts: {last_exc}")


def _extract_text_from_response(data: dict[str, Any], protocol: str) -> str:
    """Extract the answer text from an Anthropic or OpenRouter response."""
    if protocol == "openrouter_chat":
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("OpenRouter response had no choices")
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = message.get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            return "".join(parts).strip()
        raise RuntimeError("OpenRouter response had no text content")

    # Anthropic
    blocks = data.get("content", [])
    if not isinstance(blocks, list):
        raise RuntimeError("Anthropic response had no content list")
    parts = [
        block.get("text", "")
        for block in blocks
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    text = "".join(parts).strip()
    if not text:
        raise RuntimeError("Anthropic response had no text content")
    return text


# ============================================================
# Streaming Sonnet API call
# ============================================================


async def _call_generation_streaming(
    *,
    system_prompt: str,
    user_prompt: str,
) -> AsyncGenerator[str, None]:
    """Call Sonnet with streaming enabled. Yields token strings as they arrive."""
    settings = get_settings()
    provider_request = resolve_provider_request(
        settings=settings,
        use_case="generation",
    )

    timeout_seconds = max(float(settings.anthropic_timeout_seconds), 60.0)
    timeout = httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 30.0))

    if provider_request.protocol == "openrouter_chat":
        payload = {
            "model": provider_request.model_name,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "stream": True,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    else:
        payload = {
            "model": provider_request.model_name,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "stream": True,
            "messages": [{"role": "user", "content": user_prompt}],
            "system": system_prompt,
        }

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream(
            "POST",
            provider_request.api_url,
            headers=provider_request.headers,
            json=payload,
        ) as response:
            response.raise_for_status()

            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json_mod.loads(data_str)
                except json_mod.JSONDecodeError:
                    continue

                token = _extract_streaming_token(data, provider_request.protocol)
                if token:
                    yield token


def _extract_streaming_token(data: dict[str, Any], protocol: str) -> str | None:
    """Extract a token string from a single SSE chunk."""
    if protocol == "openrouter_chat":
        choices = data.get("choices", [])
        if choices:
            delta = choices[0].get("delta", {})
            return delta.get("content")
        return None

    # Anthropic Messages streaming
    event_type = data.get("type", "")
    if event_type == "content_block_delta":
        delta = data.get("delta", {})
        if delta.get("type") == "text_delta":
            return delta.get("text")
    return None


async def generate_answer_streaming(
    context: AssembledContext,
) -> AsyncGenerator[str | GeneratedAnswer, None]:
    """Stream tokens from the LLM, then yield a final GeneratedAnswer.

    Yields:
        str: individual token strings
        GeneratedAnswer: final object (always the last yield)
    """
    accumulated = []

    async for token in _call_generation_streaming(
        system_prompt=context.system_prompt,
        user_prompt=context.user_prompt,
    ):
        accumulated.append(token)
        yield token

    answer_text = "".join(accumulated).strip()

    if not answer_text:
        logger.warning("Streaming generation returned empty answer text")
        yield GeneratedAnswer(
            answer="I couldn't find this in the documentation.",
            citations=[],
            used_chunk_ids=[],
        )
        return

    citations, used_chunk_ids = _parse_citations_from_answer(
        answer_text, context.chunk_id_map
    )

    yield GeneratedAnswer(
        answer=answer_text,
        citations=citations,
        used_chunk_ids=used_chunk_ids,
    )


# ============================================================
# Main entry point
# ============================================================


async def generate_answer(context: AssembledContext) -> GeneratedAnswer:
    """Generate the answer for an assembled context.

    Calls Sonnet with the assembled prompts, parses inline [N] citations
    from the answer, validates them against chunk_id_map, and returns a
    GeneratedAnswer.

    Args:
        context: Output of step 7 — assemble_context.

    Returns:
        GeneratedAnswer with answer text, citations list, and used_chunk_ids.

    Raises:
        RuntimeError: If the API call fails after retries.
    """
    answer_text = await _call_generation(
        system_prompt=context.system_prompt,
        user_prompt=context.user_prompt,
    )

    if not answer_text:
        logger.warning("Generation returned empty answer text")
        return GeneratedAnswer(
            answer="I couldn't find this in the documentation.",
            citations=[],
            used_chunk_ids=[],
        )

    citations, used_chunk_ids = _parse_citations_from_answer(
        answer_text, context.chunk_id_map
    )

    logger.debug(
        "Generated answer: %d chars, %d citations, %d unique chunks cited",
        len(answer_text),
        len(citations),
        len(used_chunk_ids),
    )

    return GeneratedAnswer(
        answer=answer_text,
        citations=citations,
        used_chunk_ids=used_chunk_ids,
    )
