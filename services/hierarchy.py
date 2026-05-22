"""Heading hierarchy reclassification service.

Calls Sonnet to infer correct heading levels from MinerU's flat heading output,
then rebuilds heading_path for each block in the manifest.
"""

import logging

from models.document import (
    DocumentStructureHeading,
    DocumentStructureManifest,
)

logger = logging.getLogger(__name__)

_MIN_HEADINGS_FOR_RECLASSIFICATION = 3


async def reclassify_heading_levels(
    *,
    manifest: DocumentStructureManifest,
) -> DocumentStructureManifest:
    """Reclassify heading levels in a manifest using Sonnet.

    If the manifest has fewer than 3 headings, returns unchanged.
    On any exception, logs a warning and returns the original manifest.
    """
    try:
        # Gather all heading blocks from pages
        heading_blocks = []
        for page in manifest.pages:
            for block in page.blocks:
                if block.heading_level is not None and block.text_preview:
                    heading_blocks.append(block)

        if len(heading_blocks) < _MIN_HEADINGS_FOR_RECLASSIFICATION:
            logger.info(
                "Skipping hierarchy reclassification — only %d headings (threshold=%d)",
                len(heading_blocks), _MIN_HEADINGS_FOR_RECLASSIFICATION,
            )
            return manifest

        logger.info("Reclassifying %d headings via Sonnet", len(heading_blocks))

        # Build input for the LLM
        headings_input = [
            {
                "block_id": b.block_id,
                "page_number": b.page_number,
                "current_level": b.heading_level,
                "title": b.text_preview,
            }
            for b in heading_blocks
        ]

        from services.claude import reclassify_headings

        reclassified = await reclassify_headings(headings_input)

        # Build a lookup: block_id -> new level
        level_map: dict[str, int] = {h["block_id"]: h["level"] for h in reclassified}

        # Apply new levels to blocks and rebuild heading_path using stack algorithm
        heading_stack: list[str] = []

        for page in manifest.pages:
            for block in page.blocks:
                if block.heading_level is not None and block.block_id in level_map:
                    block.heading_level = level_map[block.block_id]

                # Rebuild heading_path with stack-based algorithm
                if block.heading_level is not None and block.text_preview:
                    heading_stack = heading_stack[: max(block.heading_level - 1, 0)]
                    heading_stack.append(block.text_preview)
                    block.heading_path = heading_stack.copy()
                else:
                    block.heading_path = heading_stack.copy()

        # Rebuild manifest.headings list
        new_headings: list[DocumentStructureHeading] = []
        for page in manifest.pages:
            for block in page.blocks:
                if block.heading_level is not None and block.text_preview:
                    new_headings.append(
                        DocumentStructureHeading(
                            block_id=block.block_id,
                            page_number=block.page_number,
                            level=block.heading_level,
                            title=block.text_preview,
                        )
                    )
        manifest.headings = new_headings

        logger.info("Heading reclassification complete — %d headings updated", len(new_headings))
        return manifest

    except Exception as exc:
        logger.warning("Heading reclassification failed, returning original manifest: %s", exc)
        return manifest
