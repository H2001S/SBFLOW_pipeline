import asyncio
import logging
from typing import Any

from pydantic import BaseModel, field_validator

from models.chunking import AssembledChunk
from services.claude import request_structured_output, resolve_provider_request
from utils.config import Settings, get_settings

logger = logging.getLogger(__name__)

_VALID_PRIMARY_INTENTS = {
    "procedure",
    "specification",
    "warning",
    "overview",
    "reference",
    "troubleshooting",
    "other",
}

CHUNK_ENRICHMENT_SYSTEM_PROMPT = """You are analyzing a chunk of technical documentation to produce two outputs: (1) a contextual prefix that situates the chunk in the broader document, and (2) structural classification flags that describe what kind of content the chunk contains.

The documentation may be in any European language (English, French, Dutch, German, Italian, Spanish). Detect language and content type semantically — do not rely on keyword matching.

## Output 1: contextual_prefix

Write 2-3 sentences in English (regardless of document language) that explain:
- What section or topic this chunk belongs to in the document
- What information it provides
- Why a user might retrieve this chunk

Be specific. Avoid generic phrases like "This chunk discusses..." Prefer "This section explains how to configure the wireless SSID after initial setup."

## Output 2: structural classification

Set each boolean based on chunk content. Multiple booleans can be true simultaneously.

**has_procedure**: TRUE if the chunk contains actionable steps a user follows in sequence. Includes:
- Numbered lists of actions ("1. Open the app. 2. Tap settings.")
- Bulleted action sequences
- Prose-form procedures ("First connect the bus coupler, then verify the LED is green")
- Recipes, configuration walkthroughs, installation guides
FALSE for descriptions of how something works, conceptual overviews, or general information without concrete actions to take.

**has_warning**: TRUE if the chunk contains safety information, cautions, important notes, or callouts that alert the user to risks or critical considerations. Includes:
- Explicit safety warnings (electrical safety, mechanical hazards, chemical risks)
- Cautions about device damage or data loss
- Critical procedural notes ("Important: do not disconnect during update")
- Regulatory or compliance warnings
FALSE for general informational notes that don't carry risk or criticality.

**has_specification**: TRUE if the chunk contains technical specifications or measurable attributes. Includes:
- Voltage, current, power, frequency ranges
- Physical dimensions, weight, temperature ranges
- Performance specs (throughput, capacity, speed)
- Material composition, compatibility lists
- Spec tables or specification rows
FALSE for narrative mentions of values that aren't being presented as specifications.

## Output 3: primary_intent

Classify the dominant content type of the chunk. Pick exactly one:

- **procedure**: chunk's primary purpose is to instruct the user how to do something
- **specification**: chunk's primary purpose is to convey technical specifications or measurable values
- **warning**: chunk's primary purpose is to convey safety, caution, or critical information
- **overview**: chunk's primary purpose is conceptual explanation or product/feature overview
- **reference**: chunk is a lookup item — definitions, parameter descriptions, glossary, regulatory text
- **troubleshooting**: chunk addresses problems, errors, diagnostic flows, or recovery procedures
- **other**: none of the above fits

When a chunk has multiple aspects, pick the intent that best matches what a user would query to retrieve this specific chunk."""


class ChunkEnrichmentOutput(BaseModel):
    contextual_prefix: str
    has_procedure: bool
    has_warning: bool
    has_specification: bool
    primary_intent: str

    @field_validator("primary_intent")
    @classmethod
    def validate_primary_intent(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized in _VALID_PRIMARY_INTENTS:
            return normalized
        return "other"


def _chunk_enrichment_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "contextual_prefix": {
                "type": "string",
                "description": "2-3 sentences in English situating the chunk within the document.",
            },
            "has_procedure": {
                "type": "boolean",
                "description": "True if the chunk contains step-by-step instructions, numbered or otherwise.",
            },
            "has_warning": {
                "type": "boolean",
                "description": "True if the chunk contains safety warnings, cautions, notes, or important callouts.",
            },
            "has_specification": {
                "type": "boolean",
                "description": "True if the chunk contains technical specifications, spec tables, value ranges, or measurable attributes.",
            },
            "primary_intent": {
                "type": "string",
                "enum": [
                    "procedure",
                    "specification",
                    "warning",
                    "overview",
                    "reference",
                    "troubleshooting",
                    "other",
                ],
                "description": "The dominant content type of the chunk.",
            },
        },
        "required": [
            "contextual_prefix",
            "has_procedure",
            "has_warning",
            "has_specification",
            "primary_intent",
        ],
        "additionalProperties": False,
    }


async def generate_contextual_prefixes(
    *,
    chunks: list[AssembledChunk],
    summary: str,
) -> list[AssembledChunk]:
    settings = get_settings()

    if not settings.contextual_prefix_enabled:
        return chunks

    if not chunks:
        return chunks

    semaphore = asyncio.Semaphore(settings.contextual_prefix_max_concurrency)
    results: list[AssembledChunk] = [chunk for chunk in chunks]

    async def process_chunk(index: int, chunk: AssembledChunk) -> None:
        async with semaphore:
            try:
                truncated_text = chunk.text[:3000]
                user_prompt = (
                    f"Document summary:\n{summary}\n\n"
                    f"Chunk text:\n{truncated_text}"
                )
                provider_request = resolve_provider_request(
                    settings=settings, use_case="summary"
                )
                result = await request_structured_output(
                    settings=settings,
                    provider_request=provider_request,
                    max_tokens=350,
                    system_prompt=CHUNK_ENRICHMENT_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    schema=_chunk_enrichment_schema(),
                    output_model=ChunkEnrichmentOutput,
                    step="chunk_enrichment",
                )
                results[index] = chunk.model_copy(
                    update={
                        "contextual_prefix": result.contextual_prefix,
                        "has_procedure": result.has_procedure,
                        "has_warning": result.has_warning,
                        "has_specification": result.has_specification,
                        "primary_intent": result.primary_intent,
                    }
                )
            except Exception:
                logger.warning(
                    "Failed to enrich chunk %s, leaving defaults",
                    chunk.chunk_id,
                )

    await asyncio.gather(
        *(process_chunk(i, chunk) for i, chunk in enumerate(chunks))
    )

    return results
