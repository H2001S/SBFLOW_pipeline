import asyncio
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from models.document import (
    ChunkDriver,
    DocumentFamily,
    DocumentStrategy,
    DocumentStructureManifest,
    DocumentSummaryOutput,
)
from models.extraction import DetectedFormat, ExtractionResult
from models.goal import GoalInput
from services.goals import construct_goal
from utils.config import Settings, get_settings
from utils.costs import get_cost_tracker


ANTHROPIC_VERSION = "2023-06-01"
StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)
_RETRYABLE_PROVIDER_STATUS_CODES = {408, 429, 502, 503}


class ImageDescriptionOutput(BaseModel):
    is_decorative: bool
    description: str

SUMMARY_SYSTEM_PROMPT = """You summarize extracted business and operational documents for downstream review.
Use only the provided extraction evidence.
Write exactly three complete sentences in plain prose with no bullets, no labels, and no speculation beyond the provided text."""

STRATEGY_SYSTEM_PROMPT = """You design canonical document chunking strategies for downstream retrieval and indexing.
Chunking must be document-first: base chunk boundaries on headings, sections, tables, procedures, slides, sheets, and other structural units in the extracted content.
User role and coarse use-case labels are only weak hints and must not override the actual document structure.
If an explicit objective is provided, use it mainly to tune chunk size, overlap, and retrieval suitability, not to discard otherwise valuable documents.
Choose a chunking profile from a closed execution vocabulary. Your job is to classify the document family, choose a primary driver, optionally choose a secondary driver, and pick only the attachment and trait labels that are directly supported by the planner.
For technical manuals and SOPs, prefer section as the primary driver and procedure_group as the secondary driver when the document actually contains step sequences.
For contracts and policies, prefer clause or section rather than procedure_group.
For FAQs, prefer faq_pair.
For slide decks, prefer slide.
For spreadsheets, prefer sheet_region.
Use chunk_boundaries, never_split, attach_rules, and observed_traits only from the allowed values in the schema.
semantic_unit must match primary_driver exactly.
Score relevance from 0 to 100 as retrieval/chat suitability for the stated objective or, when no clear objective exists, for general question answering over the document.
Technical manuals, policies, contracts, reports, and other well-structured reference documents can score high.
Use low scores only for badly extracted, near-empty, corrupted, duplicate, or clearly unusable documents.
Always provide a short relevance reason that explains the score."""


@dataclass(frozen=True)
class _ProviderRequestConfig:
    api_url: str
    headers: dict[str, str]
    model_name: str
    protocol: Literal["anthropic_messages", "openrouter_chat"]


class _ClaudeProviderRequestError(RuntimeError):
    def __init__(
        self,
        *,
        status_code: int,
        message: str,
        provider_name: str | None = None,
        raw_error: Any = None,
    ) -> None:
        self.status_code = status_code
        self.message = message
        self.provider_name = provider_name
        self.raw_error = raw_error
        super().__init__(
            _format_provider_error_message(
                status_code=status_code,
                message=message,
                provider_name=provider_name,
                raw_error=raw_error,
            )
        )


class ShortDescriptionOutput(BaseModel):
    short_description: str


async def generate_short_description(*, summary: str) -> str:
    settings = get_settings()
    result = await request_structured_output(
        settings=settings,
        provider_request=resolve_provider_request(settings=settings, use_case="evaluation"),
        max_tokens=80,
        system_prompt=(
            "You produce one-sentence document descriptions for routing AI queries "
            "to the right document."
        ),
        user_prompt=(
            "Summarize this document description in ONE sentence, max 25 words. "
            "Focus on what the document is and who would use it.\n\n"
            f"{summary}"
        ),
        schema=_short_description_schema(),
        output_model=ShortDescriptionOutput,
        step="short_description",
    )
    return result.short_description.strip()


async def generate_document_summary(
    *,
    file_name: str,
    detected_format: DetectedFormat,
    extraction: ExtractionResult,
) -> str:
    settings = get_settings()
    context = _build_document_context(
        settings=settings,
        file_name=file_name,
        detected_format=detected_format,
        extraction=extraction,
    )
    result = await request_structured_output(
        settings=settings,
        provider_request=resolve_provider_request(settings=settings, use_case="summary"),
        max_tokens=220,
        system_prompt=SUMMARY_SYSTEM_PROMPT,
        user_prompt=(
            "Summarize this document in exactly three sentences.\n\n"
            f"{context}"
        ),
        schema=_summary_schema(),
        output_model=DocumentSummaryOutput,
        step="summary",
    )
    return result.summary


async def analyze_document(
    *,
    file_name: str,
    goal_input: GoalInput,
    detected_format: DetectedFormat,
    extraction: ExtractionResult,
    summary: str,
) -> DocumentStrategy:
    settings = get_settings()
    provider_request = resolve_provider_request(settings=settings, use_case="strategy")
    manifest = _resolve_structure_manifest(
        detected_format=detected_format,
        extraction=extraction,
    )
    compact_structure = provider_request.protocol == "openrouter_chat" and manifest.total_blocks > 160
    structure_context = _build_structure_context(manifest, compact=compact_structure)
    result = await request_structured_output(
        settings=settings,
        provider_request=provider_request,
        max_tokens=900,
        system_prompt=STRATEGY_SYSTEM_PROMPT,
        user_prompt=(
            "Analyze this document for chunking and retrieval readiness.\n\n"
            f"{_build_analysis_brief(goal_input)}\n\n"
            f"Document summary:\n{summary}\n\n"
            f"{structure_context}"
        ),
        schema=_document_strategy_schema(),
        output_model=DocumentStrategy,
        step="strategy",
    )
    return result


# ============================================================
# Heading hierarchy reclassification
# ============================================================

HIERARCHY_SYSTEM_PROMPT = """You are an expert at analyzing document structure and inferring heading hierarchy from text patterns.

You will receive a flat list of headings detected in a document, along with their page numbers and current heading levels. The current levels are unreliable — most parsers flatten everything to level 2 regardless of true hierarchy.

Your task: assign correct heading levels (1-6) based on textual patterns and contextual clues. Levels work like Markdown:
- Level 1: top-level chapters or major sections
- Level 2: sections within a chapter
- Level 3: subsections within a section
- Level 4-6: deeper subsections (rare)

Heuristics to apply:

1. Repeated heading text patterns indicate sibling level. If "Actuator settings", "Sensor settings", and "Rocker settings" appear after a heading like "Parameter settings X", they are siblings under that parent.

2. Numbered chapter headings ("01 System requirements", "02 Performance Features", "Chapter 1", "Section 1") are typically level 1.

3. Headings that introduce numbered subsections ("Parameter settings X", "Configuration of Y") are typically level 1 or 2 depending on surrounding context.

4. Short generic labels ("Actuator settings", "Sensor settings", "Rocker settings", "Notes", "Examples") that appear repeatedly under different parent headings are typically level 2 or 3.

5. The document title or product name (often the first heading) is level 1.

Output: A JSON object with a single key "headings" containing an array. Each item has exactly two fields: "block_id" (matching the input) and "level" (integer 1-6). Include ALL input headings in the output. Do not omit any. Do not add any."""


def _hierarchy_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "headings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "block_id": {"type": "string"},
                        "level": {"type": "integer", "description": "Heading level from 1 to 6"},
                    },
                    "required": ["block_id", "level"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["headings"],
        "additionalProperties": False,
    }


async def reclassify_headings(
    headings: list[dict],
) -> list[dict]:
    """Call Sonnet to reclassify heading levels based on text patterns.

    Args:
        headings: List of dicts with keys: block_id, page_number, current_level, title.

    Returns:
        List of dicts with keys: block_id, level.
    """
    from models.hierarchy import HierarchyOutput

    settings = get_settings()
    provider_request = resolve_provider_request(settings=settings, use_case="strategy")

    # Build the numbered heading list for the user prompt
    heading_lines = []
    for i, h in enumerate(headings, 1):
        heading_lines.append(
            f"{i}. block_id={h['block_id']} | page={h['page_number']} | title=\"{h['title']}\""
        )
    heading_text = "\n".join(heading_lines)

    user_prompt = (
        "Below is the list of headings detected in a document. Assign correct "
        "heading levels based on the patterns described in your instructions.\n\n"
        "Headings (in document order):\n\n"
        f"{heading_text}\n\n"
        "Return JSON with corrected levels for ALL headings."
    )

    result = await request_structured_output(
        settings=settings,
        provider_request=provider_request,
        max_tokens=2000,
        system_prompt=HIERARCHY_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=_hierarchy_schema(),
        output_model=HierarchyOutput,
        step="hierarchy",
    )

    return [{"block_id": h.block_id, "level": h.level} for h in result.headings]


VISION_SYSTEM_PROMPT = """You analyze images extracted from business and operational documents.
Classify each image as decorative or informative, then describe informative images concisely.

Decorative images include: logos, borders, decorative icons, page backgrounds, watermarks, separator lines.
Informative images include: screenshots, diagrams, charts, graphs, photos, illustrations with meaningful content, annotated figures.

If the image is decorative, set is_decorative to true and provide a brief label (e.g. "company logo").
If the image is informative, set is_decorative to false and describe its visual content in 1-3 sentences, focusing on what someone searching for this information would need to know."""


async def describe_image(
    *,
    image_base64: str,
    media_type: str,
    chunk_context: str,
) -> ImageDescriptionOutput:
    settings = get_settings()
    provider_request = resolve_provider_request(settings=settings, use_case="vision")
    timeout_seconds = max(float(settings.anthropic_timeout_seconds), 10.0)
    timeout = httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 30.0))

    truncated_context = chunk_context[:1500] if chunk_context else ""
    user_text = (
        f"Analyze this image from a document. Here is the surrounding text for context:\n\n"
        f"{truncated_context}\n\n"
        f"Classify the image and describe it."
    )

    payload = _build_vision_request_payload(
        provider_request=provider_request,
        max_tokens=300,
        system_prompt=VISION_SYSTEM_PROMPT,
        user_text=user_text,
        image_base64=image_base64,
        media_type=media_type,
    )

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = None
        for attempt in range(3):
            response = await client.post(
                provider_request.api_url,
                headers=provider_request.headers,
                json=payload,
            )
            try:
                await _raise_for_status_with_body(response)
                response_payload = response.json()
                content_text = _extract_response_text(
                    payload=response_payload,
                    provider_request=provider_request,
                )
            except _ClaudeProviderRequestError as exc:
                if attempt == 2 or not _should_retry_provider_error(exc, provider_request=provider_request):
                    raise
                await asyncio.sleep(min(2**attempt, 4))
                continue
            break

    if response is None or content_text is None:
        raise RuntimeError("Vision provider request returned no response")

    if response_payload is not None:
        _log_claude_usage(response_payload, provider_request=provider_request, step="vision")

    try:
        return ImageDescriptionOutput.model_validate_json(content_text)
    except ValidationError as exc:
        raise RuntimeError(
            f"Vision model returned invalid output: {exc}"
        ) from exc


def _build_vision_request_payload(
    *,
    provider_request: _ProviderRequestConfig,
    max_tokens: int,
    system_prompt: str,
    user_text: str,
    image_base64: str,
    media_type: str,
) -> dict[str, Any]:
    if provider_request.protocol == "openrouter_chat":
        data_url = f"data:{media_type};base64,{image_base64}"
        return {
            "model": provider_request.model_name,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            "provider": {
                "require_parameters": True,
            },
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "image_description_output",
                    "strict": True,
                    "schema": _image_description_schema(),
                },
            },
        }

    return {
        "model": provider_request.model_name,
        "max_tokens": max_tokens,
        "temperature": 0,
        "system": [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_base64,
                        },
                    },
                    {"type": "text", "text": user_text},
                ],
            }
        ],
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": _image_description_schema(),
            }
        },
    }


def _image_description_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "is_decorative": {
                "type": "boolean",
                "description": "True if the image is decorative (logo, border, icon, watermark), false if informative.",
            },
            "description": {
                "type": "string",
                "description": "Brief description of the image. For decorative images, a short label. For informative images, 1-3 sentences describing the visual content.",
            },
        },
        "required": ["is_decorative", "description"],
        "additionalProperties": False,
    }


TABLE_CORRECTION_SYSTEM_PROMPT = """You are an expert at extracting structured tables from technical documentation. You will receive:

1. A page image (or multiple page images) from a PDF
2. A malformed markdown table that an automated parser extracted from those pages

The parser made errors: columns may be misaligned, cells may be empty when they should contain data, or values may have landed in the wrong column.

Your task: extract the CORRECT table from the page images and output it as clean markdown. Use the malformed markdown only as a hint about table structure — trust the page images for actual cell values.

Rules:
- Preserve every row that exists in the source page(s)
- Preserve every column header from the source
- Fill cells based on what is actually visible in the source images
- Do not invent rows or values that are not in the source
- Do not skip rows even if they contain partial data
- For cells that are genuinely empty in the source, use empty markdown cells (||)
- Use standard markdown table syntax with header separator (| --- |)

Output ONLY the corrected markdown table. No explanation, no preamble, no code fences. Just the markdown table itself."""


async def correct_table(
    *,
    malformed_markdown: str,
    page_images: list[bytes],
    page_start: int,
    page_end: int,
) -> str | None:
    """Call Sonnet vision to correct a malformed table.

    Returns corrected markdown or None on failure.
    """
    import base64

    try:
        settings = get_settings()
        provider_request = resolve_provider_request(settings=settings, use_case="vision")
        timeout_seconds = max(float(settings.anthropic_timeout_seconds), 10.0)
        timeout = httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 30.0))

        page_range_str = (
            f"Page {page_start}" if page_start == page_end
            else f"Pages {page_start}-{page_end}"
        )
        user_text = (
            f"{page_range_str} from the source document. "
            f"The malformed extraction is below. Return the corrected markdown table.\n\n"
            f"{malformed_markdown}"
        )

        # Build multimodal content blocks
        content_blocks: list[dict] = []
        for png_bytes in page_images:
            img_b64 = base64.b64encode(png_bytes).decode("ascii")
            if provider_request.protocol == "openrouter_chat":
                data_url = f"data:image/png;base64,{img_b64}"
                content_blocks.append({"type": "image_url", "image_url": {"url": data_url}})
            else:
                content_blocks.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": img_b64,
                    },
                })
        content_blocks.append({"type": "text", "text": user_text})

        # Build payload (no structured output — raw markdown response)
        if provider_request.protocol == "openrouter_chat":
            payload = {
                "model": provider_request.model_name,
                "max_tokens": 4096,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": TABLE_CORRECTION_SYSTEM_PROMPT},
                    {"role": "user", "content": content_blocks},
                ],
                "provider": {"require_parameters": True},
            }
        else:
            payload = {
                "model": provider_request.model_name,
                "max_tokens": 4096,
                "temperature": 0,
                "system": [
                    {
                        "type": "text",
                        "text": TABLE_CORRECTION_SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                "messages": [
                    {"role": "user", "content": content_blocks},
                ],
            }

        async with httpx.AsyncClient(timeout=timeout) as client:
            response = None
            for attempt in range(3):
                response = await client.post(
                    provider_request.api_url,
                    headers=provider_request.headers,
                    json=payload,
                )
                try:
                    await _raise_for_status_with_body(response)
                    response_payload = response.json()
                    content_text = _extract_response_text(
                        payload=response_payload,
                        provider_request=provider_request,
                    )
                except _ClaudeProviderRequestError as exc:
                    if attempt == 2 or not _should_retry_provider_error(exc, provider_request=provider_request):
                        raise
                    await asyncio.sleep(min(2**attempt, 4))
                    continue
                break

        if response is None or content_text is None:
            return None

        if response_payload is not None:
            _log_claude_usage(response_payload, provider_request=provider_request, step="table_correction")

        return content_text

    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("correct_table failed: %s", exc)
        return None


async def request_structured_output(
    *,
    settings: Settings,
    provider_request: _ProviderRequestConfig,
    max_tokens: int,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    output_model: type[StructuredOutput],
    step: str = "",
) -> StructuredOutput:
    timeout_seconds = max(float(settings.anthropic_timeout_seconds), 10.0)
    timeout = httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 30.0))
    payload = _build_request_payload(
        provider_request=provider_request,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=schema,
        output_name=output_model.__name__,
    )
    content_text = None

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = None
        for attempt in range(3):
            response = await client.post(
                provider_request.api_url,
                headers=provider_request.headers,
                json=payload,
            )
            try:
                await _raise_for_status_with_body(response)
                response_payload = response.json()
                content_text = _extract_response_text(
                    payload=response_payload,
                    provider_request=provider_request,
                )
            except _ClaudeProviderRequestError as exc:
                if attempt == 2 or not _should_retry_provider_error(exc, provider_request=provider_request):
                    raise
                await asyncio.sleep(min(2**attempt, 4))
                continue
            break

    if response is None or content_text is None:
        raise RuntimeError("Claude provider request returned no response")

    if step and response_payload is not None:
        _log_claude_usage(response_payload, provider_request=provider_request, step=step)

    try:
        return output_model.model_validate_json(content_text)
    except ValidationError as exc:
        raise RuntimeError(
            f"Claude returned invalid structured output for {output_model.__name__}: {exc}"
        ) from exc


def resolve_provider_request(
    *,
    settings: Settings,
    use_case: Literal["summary", "strategy", "vision", "evaluation", "reformulation", "routing", "generation", "grounding"],
) -> _ProviderRequestConfig:
    provider = settings.llm_provider.lower()

    if provider == "openrouter" and settings.openrouter_api_key:
        return _build_openrouter_config(settings, use_case)

    if provider == "anthropic" and settings.anthropic_key:
        return _build_anthropic_config(settings, use_case)

    # Fallback: prefer openrouter if key is available
    if settings.openrouter_api_key:
        return _build_openrouter_config(settings, use_case)
    if settings.anthropic_key:
        return _build_anthropic_config(settings, use_case)

    raise RuntimeError(
        "OPENROUTER_API_KEY or ANTHROPIC_KEY must be set before document analysis can run"
    )


def _build_anthropic_config(
    settings: Settings,
    use_case: str,
) -> _ProviderRequestConfig:
    if use_case == "summary":
        model_name = settings.anthropic_summary_model
    elif use_case == "vision":
        model_name = settings.anthropic_vision_model
    elif use_case == "evaluation":
        model_name = settings.anthropic_evaluation_model
    elif use_case == "reformulation":
        model_name = settings.anthropic_reformulation_model
    elif use_case == "routing":
        model_name = settings.anthropic_routing_model
    elif use_case == "generation":
        model_name = settings.anthropic_generation_model
    elif use_case == "grounding":
        model_name = settings.anthropic_grounding_model
    else:
        model_name = settings.anthropic_strategy_model
    return _ProviderRequestConfig(
        api_url=settings.anthropic_api_url.rstrip("/"),
        headers={
            "x-api-key": settings.anthropic_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        },
        model_name=model_name,
        protocol="anthropic_messages",
    )


def _build_openrouter_config(
    settings: Settings,
    use_case: str,
) -> _ProviderRequestConfig:
    if use_case == "summary":
        model_name = settings.openrouter_summary_model
    elif use_case == "vision":
        model_name = settings.openrouter_vision_model
    elif use_case == "evaluation":
        model_name = settings.openrouter_evaluation_model
    elif use_case == "reformulation":
        model_name = settings.openrouter_reformulation_model
    elif use_case == "routing":
        model_name = settings.openrouter_routing_model
    elif use_case == "generation":
        model_name = settings.openrouter_generation_model
    elif use_case == "grounding":
        model_name = settings.openrouter_grounding_model
    else:
        model_name = settings.openrouter_strategy_model
    return _ProviderRequestConfig(
        api_url=_resolve_openrouter_api_url(settings.openrouter_api_url),
        headers={
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "content-type": "application/json",
        },
        model_name=model_name,
        protocol="openrouter_chat",
    )


def _build_request_payload(
    *,
    provider_request: _ProviderRequestConfig,
    max_tokens: int,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    output_name: str,
) -> dict[str, Any]:
    if provider_request.protocol == "openrouter_chat":
        return {
            "model": provider_request.model_name,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "provider": {
                "require_parameters": True,
            },
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": _normalize_schema_name(output_name),
                    "strict": True,
                    "schema": schema,
                },
            },
        }

    return {
        "model": provider_request.model_name,
        "max_tokens": max_tokens,
        "temperature": 0,
        "system": [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [{"role": "user", "content": user_prompt}],
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": schema,
            }
        },
    }


def _extract_response_text(
    *,
    payload: dict[str, Any],
    provider_request: _ProviderRequestConfig,
) -> str:
    if provider_request.protocol == "openrouter_chat":
        embedded_error = _extract_openrouter_error(payload)
        if embedded_error is not None:
            raise embedded_error

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            keys = ", ".join(sorted(str(key) for key in payload.keys()))
            object_type = payload.get("object")
            status = payload.get("status")
            details = ", ".join(
                detail
                for detail in [
                    f"keys={keys}" if keys else None,
                    f"object={object_type!r}" if object_type is not None else None,
                    f"status={status!r}" if status is not None else None,
                ]
                if detail is not None
            )
            suffix = f" ({details})" if details else ""
            raise RuntimeError(f"OpenRouter response did not include a choices list{suffix}")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise RuntimeError("OpenRouter response did not include a message payload")
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text", "")
                    if isinstance(text, str) and text:
                        text_parts.append(text)
            combined = "".join(text_parts).strip()
            if combined:
                return combined
        raise RuntimeError("OpenRouter response did not include structured text content")

    content_blocks = payload.get("content")
    if not isinstance(content_blocks, list):
        raise RuntimeError("Claude response did not include a content list")

    text_parts = [
        block.get("text", "")
        for block in content_blocks
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    text = "".join(part for part in text_parts if part).strip()
    if not text:
        raise RuntimeError("Claude response did not include structured text content")
    return text


async def _raise_for_status_with_body(response: httpx.Response) -> None:
    if response.is_success:
        return

    message = None
    provider_name = None
    raw_error = None
    try:
        payload = response.json()
    except Exception:
        payload = None

    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            raw_message = error.get("message")
            if isinstance(raw_message, str) and raw_message.strip():
                message = raw_message.strip()
            metadata = error.get("metadata")
            if isinstance(metadata, dict):
                raw_provider_name = metadata.get("provider_name")
                if isinstance(raw_provider_name, str) and raw_provider_name.strip():
                    provider_name = raw_provider_name.strip()
                raw_error = metadata.get("raw")
        elif isinstance(payload.get("message"), str) and payload["message"].strip():
            message = payload["message"].strip()

    if message is None:
        message = response.text.strip() or f"HTTP {response.status_code}"

    raise _ClaudeProviderRequestError(
        status_code=response.status_code,
        message=message,
        provider_name=provider_name,
        raw_error=raw_error,
    )


def _should_retry_provider_error(
    error: _ClaudeProviderRequestError,
    *,
    provider_request: _ProviderRequestConfig,
) -> bool:
    if error.status_code in _RETRYABLE_PROVIDER_STATUS_CODES:
        return True

    if provider_request.protocol != "openrouter_chat" or error.status_code != 400:
        return False

    return error.message.lower() == "provider returned error"


def _format_provider_error_message(
    *,
    status_code: int,
    message: str,
    provider_name: str | None,
    raw_error: Any,
) -> str:
    details: list[str] = []
    if provider_name:
        details.append(f"provider={provider_name}")

    raw_detail = _summarize_provider_raw_error(raw_error)
    if raw_detail and raw_detail.lower() != message.lower():
        details.append(f"raw={raw_detail}")

    suffix = f" ({'; '.join(details)})" if details else ""
    return f"Claude provider request failed with HTTP {status_code}: {message}{suffix}"


def _summarize_provider_raw_error(raw_error: Any) -> str | None:
    if raw_error is None:
        return None

    normalized = " ".join(str(raw_error).split()).strip()
    if not normalized:
        return None

    if len(normalized) > 280:
        return normalized[:277].rstrip() + "..."
    return normalized


def _extract_openrouter_error(payload: dict[str, Any]) -> _ClaudeProviderRequestError | None:
    error = payload.get("error")
    if not isinstance(error, dict):
        return None

    message = error.get("message")
    if not isinstance(message, str) or not message.strip():
        message = "OpenRouter returned an error payload"
    else:
        message = message.strip()

    code = _coerce_provider_status_code(error.get("code"))
    metadata = error.get("metadata")
    provider_name = None
    raw_error = None
    if isinstance(metadata, dict):
        raw_provider_name = metadata.get("provider_name")
        if isinstance(raw_provider_name, str) and raw_provider_name.strip():
            provider_name = raw_provider_name.strip()
        raw_error = metadata.get("raw")

    return _ClaudeProviderRequestError(
        status_code=code,
        message=message,
        provider_name=provider_name,
        raw_error=raw_error,
    )


def _coerce_provider_status_code(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return 200
    return 200


def _resolve_openrouter_api_url(raw_url: str) -> str:
    normalized = raw_url.rstrip("/")
    if normalized.endswith("/messages"):
        return normalized[: -len("/messages")] + "/chat/completions"
    return normalized


def _normalize_schema_name(value: str) -> str:
    normalized = "".join(char if char.isalnum() else "_" for char in value).strip("_").lower()
    return normalized or "structured_output"


def _build_analysis_brief(goal_input: GoalInput) -> str:
    normalized_context = (goal_input.extra_context or "").strip()
    if normalized_context:
        primary_objective = normalized_context
    else:
        primary_objective = "Prepare this document for general chat, retrieval, and question answering over its contents."

    goal_lines = [
        f"Primary objective:\n{primary_objective}",
        "Secondary hints (weak signals only; do not let them override document structure):",
        construct_goal(goal_input),
    ]
    return "\n\n".join(goal_lines)


def _build_document_context(
    *,
    settings: Settings,
    file_name: str,
    detected_format: DetectedFormat,
    extraction: ExtractionResult,
) -> str:
    pages = _select_pages_for_context(extraction.pages, max_pages=10)
    total_chars = sum(page.char_count for page in extraction.pages)
    pages_with_tables = sum(1 for page in extraction.pages if page.has_tables)
    pages_with_images = sum(1 for page in extraction.pages if page.has_images)

    lines = [
        f"File name: {file_name}",
        f"Detected format: {detected_format.value}",
        f"Parser: {extraction.parser}",
        f"Page count: {len(extraction.pages)}",
        f"Total extracted characters: {total_chars}",
        f"Pages with tables: {pages_with_tables}",
        f"Pages with images: {pages_with_images}",
        f"Extracted images count: {len(extraction.images)}",
        "Selected page excerpts:",
    ]

    remaining_chars = max(int(settings.document_context_chars), 2000)
    for page in pages:
        excerpt = _normalize_text(page.markdown or page.text)
        if not excerpt:
            continue
        snippet_budget = min(1400, remaining_chars)
        if snippet_budget < 200:
            break
        excerpt = _truncate_text(excerpt, snippet_budget)
        page_block = (
            f"[PAGE {page.page_number}] chars={page.char_count} "
            f"tables={page.has_tables} images={page.has_images}\n{excerpt}"
        )
        lines.append(page_block)
        remaining_chars -= len(page_block)
        if remaining_chars <= 0:
            break

    return "\n\n".join(lines)


def _resolve_structure_manifest(
    *,
    detected_format: DetectedFormat,
    extraction: ExtractionResult,
) -> DocumentStructureManifest:
    if extraction.structure_manifest is not None:
        return extraction.structure_manifest

    pages = []
    total_blocks = 0
    total_chars = 0
    table_count = 0
    image_count = 0

    for page in extraction.pages:
        preview = _truncate_text(_normalize_text(page.markdown or page.text), 180)
        full_text = _normalize_text(page.markdown or page.text)
        block = {
            "block_id": f"p{page.page_number}-b0",
            "page_number": page.page_number,
            "block_index": 0,
            "block_type": "page_text",
            "structural_role": "page",
            "semantic_role": "page_text",
            "heading_level": None,
            "heading_path": [],
            "text_preview": preview,
            "text": full_text,
            "char_count": page.char_count,
            "has_table": page.has_tables,
            "has_image": page.has_images,
            "bbox": None,
            "image_relative_path": None,
        }
        page_blocks = [block] if (preview or page.char_count > 0 or page.has_tables or page.has_images) else []
        total_blocks += len(page_blocks)
        total_chars += page.char_count
        table_count += int(page.has_tables)
        image_count += int(page.has_images)
        pages.append(
            {
                "page_number": page.page_number,
                "block_count": len(page_blocks),
                "char_count": page.char_count,
                "has_tables": page.has_tables,
                "has_images": page.has_images,
                "headings": [],
                "blocks": page_blocks,
            }
        )

    return DocumentStructureManifest.model_validate(
        {
            "parser": extraction.parser,
            "detected_format": detected_format.value,
            "page_count": len(extraction.pages),
            "total_blocks": total_blocks,
            "total_chars": total_chars,
            "heading_count": 0,
            "table_count": table_count,
            "image_count": image_count,
            "block_type_counts": {"page_text": total_blocks} if total_blocks else {},
            "headings": [],
            "pages": pages,
        }
    )


def _build_structure_context(
    manifest: DocumentStructureManifest,
    *,
    compact: bool = False,
) -> str:
    if compact:
        return _build_compact_structure_context(manifest)
    return _build_full_structure_context(manifest)


def _build_full_structure_context(manifest: DocumentStructureManifest) -> str:
    lines = [
        "Full document structure manifest:",
        (
            f"parser={manifest.parser} format={manifest.detected_format} pages={manifest.page_count} "
            f"blocks={manifest.total_blocks} chars={manifest.total_chars} headings={manifest.heading_count} "
            f"tables={manifest.table_count} images={manifest.image_count}"
        ),
    ]

    if manifest.block_type_counts:
        counts = ", ".join(
            f"{block_type}={count}" for block_type, count in sorted(manifest.block_type_counts.items())
        )
        lines.append(f"Block type counts: {counts}")

    if manifest.headings:
        lines.append("Heading outline:")
        for heading in manifest.headings:
            lines.append(
                f"- page={heading.page_number} level={heading.level} title={_truncate_text(heading.title, 140)}"
            )
    else:
        lines.append("Heading outline: none")

    lines.append("Page and block skeleton:")
    for page in manifest.pages:
        heading_summary = " | ".join(page.headings) if page.headings else "-"
        lines.append(
            f"[PAGE {page.page_number}] blocks={page.block_count} chars={page.char_count} "
            f"tables={page.has_tables} images={page.has_images} headings={_truncate_text(heading_summary, 180)}"
        )
        for block in page.blocks:
            path = " > ".join(block.heading_path) if block.heading_path else "-"
            lines.append(
                "  - "
                f"{block.block_id} type={block.block_type} role={block.structural_role} "
                f"semantic={block.semantic_role} "
                f"level={block.heading_level or '-'} chars={block.char_count} "
                f"table={block.has_table} image={block.has_image} "
                f"path={_truncate_text(path, 180)} preview={block.text_preview or '-'}"
            )

    return "\n".join(lines)


def _build_compact_structure_context(manifest: DocumentStructureManifest) -> str:
    heading_limit = 80
    lines = [
        "Compact document structure digest:",
        (
            f"parser={manifest.parser} format={manifest.detected_format} pages={manifest.page_count} "
            f"blocks={manifest.total_blocks} chars={manifest.total_chars} headings={manifest.heading_count} "
            f"tables={manifest.table_count} images={manifest.image_count}"
        ),
    ]

    if manifest.block_type_counts:
        counts = ", ".join(
            f"{block_type}={count}" for block_type, count in sorted(manifest.block_type_counts.items())
        )
        lines.append(f"Block type counts: {counts}")

    if manifest.headings:
        lines.append("Heading outline:")
        for heading in manifest.headings[:heading_limit]:
            lines.append(
                f"- page={heading.page_number} level={heading.level} title={_truncate_text(heading.title, 140)}"
            )
        remaining_headings = len(manifest.headings) - heading_limit
        if remaining_headings > 0:
            lines.append(f"- ... {remaining_headings} additional headings omitted for compact mode")
    else:
        lines.append("Heading outline: none")

    lines.append("Per-page structural digest:")
    for page in manifest.pages:
        heading_summary = " | ".join(page.headings) if page.headings else "-"
        role_counts = _summarize_roles(page.blocks)
        block_type_counts = _summarize_block_types(page.blocks)
        lines.append(
            f"[PAGE {page.page_number}] blocks={page.block_count} chars={page.char_count} "
            f"tables={page.has_tables} images={page.has_images} "
            f"headings={_truncate_text(heading_summary, 180)} "
            f"roles={role_counts or '-'} "
            f"block_types={block_type_counts or '-'}"
        )

    return "\n".join(lines)


def _summarize_roles(blocks: list[Any]) -> str:
    counts: dict[str, int] = {}
    for block in blocks:
        role = getattr(block, "semantic_role", None) or getattr(block, "structural_role", None) or getattr(block, "block_type", None)
        if not isinstance(role, str) or not role:
            continue
        counts[role] = counts.get(role, 0) + 1
    return ", ".join(f"{role}={count}" for role, count in sorted(counts.items()))


def _summarize_block_types(blocks: list[Any]) -> str:
    counts: dict[str, int] = {}
    for block in blocks:
        block_type = getattr(block, "block_type", None)
        if not isinstance(block_type, str) or not block_type:
            continue
        counts[block_type] = counts.get(block_type, 0) + 1
    return ", ".join(f"{block_type}={count}" for block_type, count in sorted(counts.items()))


def _select_pages_for_context(pages: list[Any], *, max_pages: int) -> list[Any]:
    informative_pages = [
        page for page in pages if page.char_count > 0 or page.has_tables or page.has_images
    ]
    if len(informative_pages) <= max_pages:
        return informative_pages

    head_count = min(3, max_pages)
    tail_count = min(3, max_pages - head_count)
    middle_slots = max_pages - head_count - tail_count

    selected_indexes = set(range(head_count))
    selected_indexes.update(range(len(informative_pages) - tail_count, len(informative_pages)))

    if middle_slots > 0:
        start = head_count
        end = len(informative_pages) - tail_count
        span = max(end - start, 1)
        for offset in range(middle_slots):
            index = start + int((offset + 0.5) * span / middle_slots)
            selected_indexes.add(min(index, len(informative_pages) - tail_count - 1))

    return [informative_pages[index] for index in sorted(selected_indexes)]


def _normalize_text(value: str) -> str:
    return "\n".join(line.rstrip() for line in value.strip().splitlines() if line.strip())


def _truncate_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    truncated = value[:limit].rsplit(" ", 1)[0].strip()
    if not truncated:
        truncated = value[:limit].strip()
    return f"{truncated}..."


def _log_claude_usage(
    response_payload: dict[str, Any],
    *,
    provider_request: _ProviderRequestConfig,
    step: str,
) -> None:
    tracker = get_cost_tracker()
    if tracker is None:
        return

    usage = response_payload.get("usage")
    if not isinstance(usage, dict):
        return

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
            step=step,
            model=provider_request.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
        )


def _summary_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "Exactly three complete sentences in plain prose.",
            }
        },
        "required": ["summary"],
        "additionalProperties": False,
    }


def _short_description_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "short_description": {
                "type": "string",
                "description": "One sentence, max 25 words, describing what the document is and who would use it.",
            }
        },
        "required": ["short_description"],
        "additionalProperties": False,
    }


def _document_strategy_schema() -> dict[str, Any]:
    document_families = [item.value for item in DocumentFamily]
    chunk_drivers = [item.value for item in ChunkDriver]
    chunk_boundaries = [
        "chapter",
        "section",
        "subsection",
        "clause",
        "procedure_group",
        "faq_pair",
        "page_break",
        "slide",
        "sheet_region",
        "table",
        "figure",
    ]
    never_split = [
        "procedure_group",
        "table_package",
        "figure_package",
        "faq_pair",
        "list_group",
        "clause_package",
    ]
    attach_rules = [
        "table_package",
        "figure_package",
        "note_with_anchor",
        "warning_with_anchor",
        "tip_with_anchor",
        "list_with_intro",
        "step_heading_with_body",
        "faq_answer_with_question",
    ]
    observed_traits = [
        "step_sequences",
        "qa_pairs",
        "legal_numbering",
        "dense_tables",
        "figure_heavy",
        "multilingual_appendix",
        "front_matter",
        "ocr_noise",
        "low_text_headings",
    ]
    return {
        "type": "object",
        "properties": {
            "document_family": {
                "type": "string",
                "enum": document_families,
                "description": "Best-fit document family from the supported chunking profiles.",
            },
            "primary_driver": {
                "type": "string",
                "enum": chunk_drivers,
                "description": "Primary chunking driver from the supported planner vocabulary.",
            },
            "secondary_driver": {
                "anyOf": [
                    {"type": "string", "enum": chunk_drivers},
                    {"type": "null"},
                ],
                "description": "Optional secondary chunking driver used inside the primary unit when helpful.",
            },
            "fallback_driver": {
                "type": "string",
                "enum": chunk_drivers,
                "description": "Conservative fallback driver if the primary profile is uncertain or weakly expressed.",
            },
            "chunk_boundaries": {
                "type": "array",
                "items": {"type": "string", "enum": chunk_boundaries},
                "description": "Planner-supported boundaries that should drive chunk splits.",
            },
            "never_split": {
                "type": "array",
                "items": {"type": "string", "enum": never_split},
                "description": "Planner-supported semantic packages that must stay intact inside a single chunk when possible.",
            },
            "semantic_unit": {
                "type": "string",
                "enum": chunk_drivers,
                "description": "Must match primary_driver exactly.",
            },
            "attach_rules": {
                "type": "array",
                "items": {"type": "string", "enum": attach_rules},
                "description": "Attachment rules the planner can apply when building semantic packages.",
            },
            "observed_traits": {
                "type": "array",
                "items": {"type": "string", "enum": observed_traits},
                "description": "Observed document traits that matter for chunking and later evaluation.",
            },
            "profile_confidence": {
                "type": "number",
                "description": "0 to 1 confidence that the selected document profile and drivers are the right fit.",
            },
            "target_chunk_tokens": {
                "type": "integer",
                "description": "Preferred average chunk size in tokens.",
            },
            "max_chunk_tokens": {
                "type": "integer",
                "description": "Hard chunk size ceiling in tokens. Must be greater than or equal to target_chunk_tokens.",
            },
            "overlap_strategy": {
                "type": "string",
                "description": "Short description of overlap behavior between adjacent chunks.",
            },
            "has_images": {
                "type": "boolean",
                "description": "True only if the extraction evidence shows meaningful images.",
            },
            "has_tables": {
                "type": "boolean",
                "description": "True only if the extraction evidence shows tables.",
            },
            "language": {
                "type": "string",
                "description": "Primary language of the document.",
            },
            "relevance_score": {
                "type": "number",
                "description": "Use a 0 to 100 scale for retrieval/chat suitability. 90-100 is excellent for indexing and downstream Q&A, 70-89 is strong, 45-69 is usable with caution, 0-44 should pause.",
            },
            "relevance_reason": {
                "type": "string",
                "description": "One short sentence explaining the main reason for the relevance score.",
            },
        },
        "required": [
            "document_family",
            "primary_driver",
            "secondary_driver",
            "fallback_driver",
            "chunk_boundaries",
            "never_split",
            "semantic_unit",
            "attach_rules",
            "observed_traits",
            "profile_confidence",
            "target_chunk_tokens",
            "max_chunk_tokens",
            "overlap_strategy",
            "has_images",
            "has_tables",
            "language",
            "relevance_score",
            "relevance_reason",
        ],
        "additionalProperties": False,
    }
