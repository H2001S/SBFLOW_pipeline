from __future__ import annotations

import math
from dataclasses import dataclass, field

from collections import defaultdict

from models.chunking import AssembledChunk, ChunkPlan, ChunkPlanChunk
from models.document import (
    ChunkDriver,
    DocumentStrategy,
    DocumentStructureBlock,
    DocumentStructureManifest,
)
from models.extraction import DetectedFormat, ExtractionResult


_TEXTISH_ROLES = {
    "paragraph",
    "procedure_step",
    "list_group",
    "faq_answer",
    "warning",
    "tip",
    "note",
    "page_text",
}
_ANCHOR_ROLES = {
    "warning",
    "tip",
    "note",
    "faq_answer",
}
_HEADING_ROLES = {
    "heading",
    "clause_heading",
    "step_heading",
    "warning_heading",
    "tip_heading",
    "note_heading",
}
_MIN_MEANINGFUL_TOKENS = 24
_TINY_CHUNK_FLOOR = 48


@dataclass(frozen=True)
class _PlannerProfile:
    document_family: str
    primary_driver: ChunkDriver
    secondary_driver: ChunkDriver | None
    fallback_driver: ChunkDriver
    semantic_unit: str
    target_chunk_tokens: int
    max_chunk_tokens: int
    overlap_strategy: str
    estimated_overlap_tokens: int
    chunk_boundaries: tuple[str, ...]
    never_split: tuple[str, ...]
    attach_rules: tuple[str, ...]
    observed_traits: tuple[str, ...]
    profile_confidence: float


@dataclass
class _SemanticUnit:
    unit_type: str
    boundary_signal: str
    blocks: list[DocumentStructureBlock]

    @property
    def estimated_tokens(self) -> int:
        return _estimate_tokens(self.blocks)

    @property
    def has_tables(self) -> bool:
        return any(block.has_table for block in self.blocks)

    @property
    def has_images(self) -> bool:
        return any(block.has_image for block in self.blocks)

    @property
    def heading_path(self) -> list[str]:
        return _common_heading_path(self.blocks)

    @property
    def page_start(self) -> int:
        return min(block.page_number for block in self.blocks)

    @property
    def page_end(self) -> int:
        return max(block.page_number for block in self.blocks)

    @property
    def char_count(self) -> int:
        return sum(block.char_count for block in self.blocks)

    def is_heading_only(self) -> bool:
        return bool(self.blocks) and all(_is_heading_like(block) for block in self.blocks)


@dataclass
class _ChunkDraft:
    semantic_unit: str
    blocks: list[DocumentStructureBlock]
    boundary_signals: list[str]
    split_reason: str
    exceeds_max_tokens: bool = False
    overlap_from_previous_block_ids: list[str] = field(default_factory=list)

    @property
    def estimated_tokens(self) -> int:
        return _estimate_tokens(self.blocks)


def build_chunk_plan(
    *,
    detected_format: DetectedFormat,
    extraction: ExtractionResult,
    strategy: DocumentStrategy,
) -> ChunkPlan:
    manifest = extraction.structure_manifest or _build_fallback_manifest(
        detected_format=detected_format,
        extraction=extraction,
    )
    profile = _build_planner_profile(strategy)

    flat_blocks = _flatten_blocks(manifest)
    filtered_blocks, repair_actions = _drop_noise_blocks(flat_blocks)

    active_primary_driver = _select_active_driver(
        blocks=filtered_blocks,
        preferred=profile.primary_driver,
        fallback=profile.fallback_driver,
    )
    if active_primary_driver != profile.primary_driver:
        repair_actions.append(f"fallback_driver_used:{active_primary_driver.value}")
        profile = _PlannerProfile(
            document_family=profile.document_family,
            primary_driver=active_primary_driver,
            secondary_driver=profile.secondary_driver,
            fallback_driver=profile.fallback_driver,
            semantic_unit=active_primary_driver.value,
            target_chunk_tokens=profile.target_chunk_tokens,
            max_chunk_tokens=profile.max_chunk_tokens,
            overlap_strategy=profile.overlap_strategy,
            estimated_overlap_tokens=profile.estimated_overlap_tokens,
            chunk_boundaries=profile.chunk_boundaries,
            never_split=profile.never_split,
            attach_rules=profile.attach_rules,
            observed_traits=profile.observed_traits,
            profile_confidence=profile.profile_confidence,
        )

    units = _build_semantic_units(filtered_blocks, profile)
    drafts = _assemble_chunk_drafts(units, profile)
    drafts = _repair_heading_only_drafts(drafts, repair_actions)
    drafts = _drop_empty_drafts(drafts, repair_actions)
    drafts = _merge_tiny_drafts(drafts, repair_actions, profile.max_chunk_tokens)
    _apply_overlap(drafts, profile.estimated_overlap_tokens)

    chunks = [
        _build_chunk(index=index, draft=draft, semantic_unit=profile.semantic_unit)
        for index, draft in enumerate(drafts)
    ]

    return ChunkPlan(
        planner_version="v2-profile",
        parser=manifest.parser,
        detected_format=manifest.detected_format,
        document_family=profile.document_family,
        primary_driver=profile.primary_driver.value,
        secondary_driver=profile.secondary_driver.value if profile.secondary_driver else None,
        fallback_driver=profile.fallback_driver.value,
        semantic_unit=profile.semantic_unit,
        target_chunk_tokens=profile.target_chunk_tokens,
        max_chunk_tokens=profile.max_chunk_tokens,
        overlap_strategy=profile.overlap_strategy,
        estimated_overlap_tokens=profile.estimated_overlap_tokens,
        chunk_boundaries_applied=list(profile.chunk_boundaries),
        never_split_applied=list(profile.never_split),
        attach_rules_applied=list(profile.attach_rules),
        observed_traits=list(profile.observed_traits),
        profile_confidence=profile.profile_confidence,
        repair_actions=repair_actions,
        total_chunks=len(chunks),
        total_blocks=manifest.total_blocks,
        total_estimated_tokens=sum(chunk.estimated_tokens for chunk in chunks),
        chunks=chunks,
    )


def assemble_chunks(
    *,
    chunk_plan: ChunkPlan,
    extraction: ExtractionResult,
    document_id: str,
) -> list[AssembledChunk]:
    block_lookup: dict[str, DocumentStructureBlock] = {}
    if extraction.structure_manifest is not None:
        for page in extraction.structure_manifest.pages:
            for block in page.blocks:
                block_lookup[block.block_id] = block

    # Block-level image matching: map relative path -> storage path
    image_rel_to_storage: dict[str, str] = {}
    image_by_page: dict[int, list[str]] = defaultdict(list)
    for image in extraction.images:
        if image.storage_path:
            image_by_page[image.page_number].append(image.storage_path)
            if image.image_relative_path:
                image_rel_to_storage[image.image_relative_path] = image.storage_path

    assembled: list[AssembledChunk] = []
    for chunk in chunk_plan.chunks:
        texts: list[str] = []
        for block_id in chunk.block_ids:
            block = block_lookup.get(block_id)
            if block is not None and block.text:
                texts.append(block.text)
        text = "\n\n".join(texts)

        # Block-level image matching: resolve each block's image_relative_path
        image_paths: list[str] = []
        seen: set[str] = set()
        for block_id in chunk.block_ids:
            block = block_lookup.get(block_id)
            if block is not None and block.image_relative_path:
                storage_path = image_rel_to_storage.get(block.image_relative_path)
                if storage_path and storage_path not in seen:
                    image_paths.append(storage_path)
                    seen.add(storage_path)

        # Fallback: if chunk has images but block-level matching found nothing,
        # fall back to page-range matching (e.g. fallback manifest blocks).
        if chunk.has_images and not image_paths:
            for page_num in range(chunk.page_start, chunk.page_end + 1):
                for path in image_by_page.get(page_num, []):
                    if path not in seen:
                        image_paths.append(path)
                        seen.add(path)

        assembled.append(
            AssembledChunk(
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                document_id=document_id,
                semantic_unit=chunk.semantic_unit,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                heading_path=chunk.heading_path,
                text=text,
                char_count=len(text),
                estimated_tokens=chunk.estimated_tokens,
                has_tables=chunk.has_tables,
                has_images=chunk.has_images,
                image_storage_paths=image_paths,
                boundary_signals=chunk.boundary_signals,
                split_reason=chunk.split_reason,
                block_ids=chunk.block_ids,
            )
        )
    return assembled


def _build_planner_profile(strategy: DocumentStrategy) -> _PlannerProfile:
    primary_driver = strategy.primary_driver or ChunkDriver(strategy.semantic_unit)
    fallback_driver = strategy.fallback_driver or ChunkDriver.PARAGRAPH_GROUP
    return _PlannerProfile(
        document_family=strategy.document_family.value,
        primary_driver=primary_driver,
        secondary_driver=strategy.secondary_driver,
        fallback_driver=fallback_driver,
        semantic_unit=primary_driver.value,
        target_chunk_tokens=strategy.target_chunk_tokens,
        max_chunk_tokens=strategy.max_chunk_tokens,
        overlap_strategy=strategy.overlap_strategy,
        estimated_overlap_tokens=_estimate_overlap_tokens(strategy.overlap_strategy),
        chunk_boundaries=tuple(strategy.chunk_boundaries),
        never_split=tuple(strategy.never_split),
        attach_rules=tuple(strategy.attach_rules),
        observed_traits=tuple(strategy.observed_traits),
        profile_confidence=float(strategy.profile_confidence),
    )


def _build_fallback_manifest(
    *,
    detected_format: DetectedFormat,
    extraction: ExtractionResult,
) -> DocumentStructureManifest:
    pages = []
    total_blocks = 0
    total_chars = 0
    table_count = 0
    image_count = 0

    for page in extraction.pages:
        preview = _truncate_preview(page.markdown or page.text)
        blocks = []
        if preview or page.char_count > 0 or page.has_tables or page.has_images:
            full_text = (page.markdown or page.text).strip()
            blocks.append(
                DocumentStructureBlock(
                    block_id=f"p{page.page_number}-b0",
                    page_number=page.page_number,
                    block_index=0,
                    block_type="page_text",
                    structural_role="page",
                    semantic_role="page_text",
                    heading_level=None,
                    heading_path=[],
                    text_preview=preview,
                    text=full_text,
                    char_count=page.char_count,
                    has_table=page.has_tables,
                    has_image=page.has_images,
                    bbox=None,
                    image_relative_path=None,
                )
            )

        total_blocks += len(blocks)
        total_chars += page.char_count
        table_count += int(page.has_tables)
        image_count += int(page.has_images)
        pages.append(
            {
                "page_number": page.page_number,
                "block_count": len(blocks),
                "char_count": page.char_count,
                "has_tables": page.has_tables,
                "has_images": page.has_images,
                "headings": [],
                "blocks": [block.model_dump(mode="json") for block in blocks],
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


def _flatten_blocks(manifest: DocumentStructureManifest) -> list[DocumentStructureBlock]:
    blocks: list[DocumentStructureBlock] = []
    for page in sorted(manifest.pages, key=lambda item: item.page_number):
        blocks.extend(sorted(page.blocks, key=lambda block: block.block_index))
    return blocks


def _drop_noise_blocks(blocks: list[DocumentStructureBlock]) -> tuple[list[DocumentStructureBlock], list[str]]:
    kept: list[DocumentStructureBlock] = []
    actions: list[str] = []
    for block in blocks:
        if _is_discardable_block(block):
            actions.append(f"dropped_noise_block:{block.block_id}")
            continue
        kept.append(block)
    return kept, actions


def _is_discardable_block(block: DocumentStructureBlock) -> bool:
    if block.has_table or block.has_image:
        return False
    preview = block.text_preview.strip()
    if preview:
        return False
    return block.char_count == 0


def _select_active_driver(
    *,
    blocks: list[DocumentStructureBlock],
    preferred: ChunkDriver,
    fallback: ChunkDriver,
) -> ChunkDriver:
    if _supports_driver(blocks, preferred):
        return preferred
    return fallback


def _supports_driver(blocks: list[DocumentStructureBlock], driver: ChunkDriver) -> bool:
    if driver in {ChunkDriver.PAGE, ChunkDriver.SLIDE, ChunkDriver.SHEET_REGION}:
        return True
    if driver == ChunkDriver.SECTION:
        return any(_is_section_boundary_block(block, secondary_driver=None) for block in blocks)
    if driver == ChunkDriver.CLAUSE:
        return any(_is_clause_boundary_block(block) for block in blocks)
    if driver == ChunkDriver.PROCEDURE_GROUP:
        return any(_is_procedure_start(block) for block in blocks)
    if driver == ChunkDriver.FAQ_PAIR:
        return any(_is_faq_question(block) for block in blocks)
    return bool(blocks)


def _build_semantic_units(
    blocks: list[DocumentStructureBlock],
    profile: _PlannerProfile,
) -> list[_SemanticUnit]:
    base_units = _build_base_units(blocks, profile)
    if not base_units:
        return []
    if profile.primary_driver in {ChunkDriver.PAGE, ChunkDriver.SLIDE, ChunkDriver.SHEET_REGION}:
        return _group_units_by_page(base_units, profile.primary_driver)
    if profile.primary_driver == ChunkDriver.PROCEDURE_GROUP:
        return _group_units_by_procedure(base_units)
    if profile.primary_driver == ChunkDriver.FAQ_PAIR:
        return _group_units_by_faq(base_units)
    if profile.primary_driver == ChunkDriver.CLAUSE:
        return _group_units_by_heading(base_units, mode="clause", profile=profile)
    if profile.primary_driver == ChunkDriver.SECTION:
        return _group_units_by_heading(base_units, mode="section", profile=profile)
    return _group_units_by_paragraph(base_units)


def _build_base_units(
    blocks: list[DocumentStructureBlock],
    profile: _PlannerProfile,
) -> list[_SemanticUnit]:
    units: list[_SemanticUnit] = []
    index = 0

    while index < len(blocks):
        block = blocks[index]

        if _is_faq_question(block):
            end = index + 1
            while end < len(blocks):
                candidate = blocks[end]
                if _is_heading_like(candidate) or _is_faq_question(candidate):
                    break
                if candidate.page_number != block.page_number and _is_heading_like(candidate):
                    break
                end += 1
            units.append(
                _SemanticUnit(
                    unit_type="faq_pair",
                    boundary_signal="faq_pair",
                    blocks=blocks[index:end],
                )
            )
            index = end
            continue

        if _is_procedure_start(block):
            end = index + 1
            while end < len(blocks):
                candidate = blocks[end]
                if _is_heading_like(candidate) or _is_faq_question(candidate) or _is_procedure_start(candidate):
                    break
                if candidate.has_table or candidate.has_image:
                    end += 1
                    continue
                if _is_anchor_attachment(candidate) or _is_text_like(candidate):
                    end += 1
                    continue
                break
            units.append(
                _SemanticUnit(
                    unit_type="procedure_group",
                    boundary_signal="procedure_group",
                    blocks=blocks[index:end],
                )
            )
            index = end
            continue

        if _is_heading_like(block):
            units.append(
                _SemanticUnit(
                    unit_type="heading",
                    boundary_signal=_heading_boundary_signal(block),
                    blocks=[block],
                )
            )
            index += 1
            continue

        if block.has_table:
            end = _consume_attached_blocks(
                blocks=blocks,
                start_index=index,
                anchor_block=block,
                profile=profile,
                package_type="table_package",
            )
            units.append(
                _SemanticUnit(
                    unit_type="table_package",
                    boundary_signal="table",
                    blocks=blocks[index:end],
                )
            )
            index = end
            continue

        if block.has_image:
            end = _consume_attached_blocks(
                blocks=blocks,
                start_index=index,
                anchor_block=block,
                profile=profile,
                package_type="figure_package",
            )
            units.append(
                _SemanticUnit(
                    unit_type="figure_package",
                    boundary_signal="figure",
                    blocks=blocks[index:end],
                )
            )
            index = end
            continue

        end = index + 1
        while end < len(blocks):
            candidate = blocks[end]
            if _is_heading_like(candidate) or _is_faq_question(candidate) or _is_procedure_start(candidate):
                break
            if candidate.has_table or candidate.has_image:
                break
            if not _shares_context(block, candidate):
                break
            if not (_is_text_like(candidate) or _is_anchor_attachment(candidate)):
                break
            end += 1
        units.append(
            _SemanticUnit(
                unit_type="paragraph_group",
                boundary_signal="paragraph_group",
                blocks=blocks[index:end],
            )
        )
        index = end

    return units


def _consume_attached_blocks(
    *,
    blocks: list[DocumentStructureBlock],
    start_index: int,
    anchor_block: DocumentStructureBlock,
    profile: _PlannerProfile,
    package_type: str,
) -> int:
    if package_type not in set(profile.never_split) and package_type not in set(profile.attach_rules):
        return start_index + 1

    end = start_index + 1
    while end < len(blocks):
        candidate = blocks[end]
        if _is_heading_like(candidate) or _is_faq_question(candidate) or _is_procedure_start(candidate):
            break
        if candidate.has_table or candidate.has_image:
            break
        if not _shares_context(anchor_block, candidate):
            break
        if not (_is_anchor_attachment(candidate) or _looks_like_caption(candidate)):
            break
        end += 1
    return end


def _group_units_by_page(units: list[_SemanticUnit], driver: ChunkDriver) -> list[_SemanticUnit]:
    grouped: list[_SemanticUnit] = []
    current: list[_SemanticUnit] = []
    current_page: int | None = None

    for unit in units:
        page_number = unit.page_start
        if current and current_page != page_number:
            grouped.append(
                _SemanticUnit(
                    unit_type=driver.value,
                    boundary_signal=driver.value,
                    blocks=_merge_blocks(current),
                )
            )
            current = []
        current.append(unit)
        current_page = page_number

    if current:
        grouped.append(
            _SemanticUnit(
                unit_type=driver.value,
                boundary_signal=driver.value,
                blocks=_merge_blocks(current),
            )
        )
    return grouped


def _group_units_by_procedure(units: list[_SemanticUnit]) -> list[_SemanticUnit]:
    grouped: list[_SemanticUnit] = []
    pending_prefix: list[_SemanticUnit] = []

    for unit in units:
        if unit.unit_type == "procedure_group":
            blocks = _merge_blocks(pending_prefix + [unit])
            grouped.append(
                _SemanticUnit(
                    unit_type="procedure_group",
                    boundary_signal="procedure_group",
                    blocks=blocks,
                )
            )
            pending_prefix = []
            continue
        pending_prefix.append(unit)

    if pending_prefix:
        grouped.extend(_group_units_by_paragraph(pending_prefix))
    return grouped


def _group_units_by_faq(units: list[_SemanticUnit]) -> list[_SemanticUnit]:
    grouped: list[_SemanticUnit] = []
    pending_prefix: list[_SemanticUnit] = []

    for unit in units:
        if unit.unit_type == "faq_pair":
            blocks = _merge_blocks(pending_prefix + [unit])
            grouped.append(
                _SemanticUnit(
                    unit_type="faq_pair",
                    boundary_signal="faq_pair",
                    blocks=blocks,
                )
            )
            pending_prefix = []
            continue
        pending_prefix.append(unit)

    if pending_prefix:
        grouped.extend(_group_units_by_paragraph(pending_prefix))
    return grouped


def _group_units_by_heading(
    units: list[_SemanticUnit],
    *,
    mode: str,
    profile: _PlannerProfile,
) -> list[_SemanticUnit]:
    grouped: list[_SemanticUnit] = []
    current: list[_SemanticUnit] = []

    for unit in units:
        is_boundary = False
        if unit.unit_type == "heading":
            heading_block = unit.blocks[0]
            if mode == "clause":
                is_boundary = _is_clause_boundary_block(heading_block)
            else:
                is_boundary = _is_section_boundary_block(
                    heading_block,
                    secondary_driver=profile.secondary_driver,
                )

        if current and is_boundary:
            grouped.append(
                _SemanticUnit(
                    unit_type=mode,
                    boundary_signal=mode,
                    blocks=_merge_blocks(current),
                )
            )
            current = []

        current.append(unit)

    if current:
        grouped.append(
            _SemanticUnit(
                unit_type=mode,
                boundary_signal=mode,
                blocks=_merge_blocks(current),
            )
        )

    return grouped


def _group_units_by_paragraph(units: list[_SemanticUnit]) -> list[_SemanticUnit]:
    grouped: list[_SemanticUnit] = []
    current: list[_SemanticUnit] = []
    current_path: list[str] | None = None

    for unit in units:
        path = unit.heading_path
        if (
            current
            and unit.unit_type in {"table_package", "figure_package"}
            and _estimate_tokens(_merge_blocks(current)) >= _MIN_MEANINGFUL_TOKENS
        ):
            grouped.append(
                _SemanticUnit(
                    unit_type="paragraph_group",
                    boundary_signal="paragraph_group",
                    blocks=_merge_blocks(current),
                )
            )
            current = []
            current_path = None

        if current and current_path is not None and path != current_path and unit.unit_type == "heading":
            grouped.append(
                _SemanticUnit(
                    unit_type="paragraph_group",
                    boundary_signal="paragraph_group",
                    blocks=_merge_blocks(current),
                )
            )
            current = []
            current_path = None

        current.append(unit)
        current_path = current_path or path

    if current:
        grouped.append(
            _SemanticUnit(
                unit_type="paragraph_group",
                boundary_signal="paragraph_group",
                blocks=_merge_blocks(current),
            )
        )
    return grouped


def _assemble_chunk_drafts(
    units: list[_SemanticUnit],
    profile: _PlannerProfile,
) -> list[_ChunkDraft]:
    drafts: list[_ChunkDraft] = []
    protected_units = set(profile.never_split) | {"table_package", "figure_package", "faq_pair", "procedure_group"}

    for segment_index, unit in enumerate(units):
        subunits = _build_subunits_for_segment(unit, profile)
        if not subunits:
            continue

        current_blocks: list[DocumentStructureBlock] = []
        current_signals = [unit.boundary_signal]

        for subunit_index, subunit in enumerate(subunits):
            if not current_blocks:
                current_blocks = list(subunit.blocks)
                current_signals = [signal for signal in {unit.boundary_signal, subunit.boundary_signal} if signal]
                continue

            if _should_force_subunit_boundary(
                current_blocks=current_blocks,
                subunit=subunit,
                profile=profile,
            ):
                drafts.append(
                    _ChunkDraft(
                        semantic_unit=profile.semantic_unit,
                        blocks=current_blocks,
                        boundary_signals=current_signals,
                        split_reason=f"{subunit.boundary_signal}_boundary",
                        exceeds_max_tokens=_estimate_tokens(current_blocks) > profile.max_chunk_tokens,
                    )
                )
                current_blocks = list(subunit.blocks)
                current_signals = [subunit.boundary_signal]
                continue

            combined_blocks = current_blocks + subunit.blocks
            combined_tokens = _estimate_tokens(combined_blocks)
            if combined_tokens <= profile.max_chunk_tokens:
                current_blocks = combined_blocks
                if subunit.boundary_signal not in current_signals:
                    current_signals.append(subunit.boundary_signal)
                continue

            drafts.append(
                _ChunkDraft(
                    semantic_unit=profile.semantic_unit,
                    blocks=current_blocks,
                    boundary_signals=current_signals,
                    split_reason="max_tokens",
                    exceeds_max_tokens=_estimate_tokens(current_blocks) > profile.max_chunk_tokens,
                )
            )

            if subunit.estimated_tokens > profile.max_chunk_tokens and subunit.unit_type not in protected_units:
                split_drafts = _split_oversized_unit(subunit, profile)
                drafts.extend(split_drafts[:-1])
                current_blocks = list(split_drafts[-1].blocks)
                current_signals = list(split_drafts[-1].boundary_signals)
            else:
                current_blocks = list(subunit.blocks)
                current_signals = [subunit.boundary_signal]

        if current_blocks:
            split_reason = "document_end" if segment_index == len(units) - 1 else f"{unit.boundary_signal}_boundary"
            drafts.append(
                _ChunkDraft(
                    semantic_unit=profile.semantic_unit,
                    blocks=current_blocks,
                    boundary_signals=current_signals,
                    split_reason=split_reason,
                    exceeds_max_tokens=_estimate_tokens(current_blocks) > profile.max_chunk_tokens,
                )
            )

    return drafts


def _build_subunits_for_segment(
    segment: _SemanticUnit,
    profile: _PlannerProfile,
) -> list[_SemanticUnit]:
    if _estimate_tokens(segment.blocks) <= profile.max_chunk_tokens:
        return [segment]

    if profile.secondary_driver == ChunkDriver.PROCEDURE_GROUP:
        subunits = _split_segment_by_procedure(segment)
        if len(subunits) > 1:
            return subunits

    if profile.secondary_driver == ChunkDriver.FAQ_PAIR:
        subunits = _split_segment_by_faq(segment)
        if len(subunits) > 1:
            return subunits

    return _split_segment_by_blocks(segment)


def _split_segment_by_procedure(segment: _SemanticUnit) -> list[_SemanticUnit]:
    parts: list[_SemanticUnit] = []
    pending_prefix: list[DocumentStructureBlock] = []
    current: list[DocumentStructureBlock] = []

    for block in segment.blocks:
        if _is_procedure_start(block):
            if pending_prefix:
                parts.append(
                    _SemanticUnit(
                        unit_type="paragraph_group",
                        boundary_signal="paragraph_group",
                        blocks=pending_prefix,
                    )
                )
                pending_prefix = []
            if current:
                parts.append(
                    _SemanticUnit(
                        unit_type="procedure_group",
                        boundary_signal="procedure_group",
                        blocks=current,
                    )
                )
                current = []
            current = [block]
            continue

        if current:
            current.append(block)
        else:
            pending_prefix.append(block)

    if current:
        parts.append(
            _SemanticUnit(
                unit_type="procedure_group",
                boundary_signal="procedure_group",
                blocks=current,
            )
        )
    elif pending_prefix:
        parts.append(
            _SemanticUnit(
                unit_type="paragraph_group",
                boundary_signal="paragraph_group",
                blocks=pending_prefix,
            )
        )
    return parts or [segment]


def _split_segment_by_faq(segment: _SemanticUnit) -> list[_SemanticUnit]:
    parts: list[_SemanticUnit] = []
    current: list[DocumentStructureBlock] = []
    current_type = "paragraph_group"

    for block in segment.blocks:
        if _is_faq_question(block) and current:
            parts.append(
                _SemanticUnit(
                    unit_type=current_type,
                    boundary_signal="faq_pair" if current_type == "faq_pair" else "paragraph_group",
                    blocks=current,
                )
            )
            current = []

        if _is_faq_question(block):
            current_type = "faq_pair"
        current.append(block)

    if current:
        parts.append(
            _SemanticUnit(
                unit_type=current_type,
                boundary_signal="faq_pair" if current_type == "faq_pair" else "paragraph_group",
                blocks=current,
            )
        )
    return parts or [segment]


def _split_segment_by_blocks(segment: _SemanticUnit) -> list[_SemanticUnit]:
    parts: list[_SemanticUnit] = []
    for block in segment.blocks:
        parts.append(
            _SemanticUnit(
                unit_type="paragraph_group" if not (block.has_table or block.has_image) else (
                    "table_package" if block.has_table else "figure_package"
                ),
                boundary_signal=(
                    "table"
                    if block.has_table
                    else "figure" if block.has_image else _heading_boundary_signal(block) if _is_heading_like(block) else "paragraph_group"
                ),
                blocks=[block],
            )
        )
    return parts or [segment]


def _split_oversized_unit(
    unit: _SemanticUnit,
    profile: _PlannerProfile,
) -> list[_ChunkDraft]:
    chunks: list[_ChunkDraft] = []
    current: list[DocumentStructureBlock] = []

    for block in unit.blocks:
        if current and _estimate_tokens(current + [block]) > profile.max_chunk_tokens:
            chunks.append(
                _ChunkDraft(
                    semantic_unit=profile.semantic_unit,
                    blocks=current,
                    boundary_signals=[unit.boundary_signal],
                    split_reason="max_tokens",
                    exceeds_max_tokens=_estimate_tokens(current) > profile.max_chunk_tokens,
                )
            )
            current = []
        current.append(block)

    if current:
        chunks.append(
            _ChunkDraft(
                semantic_unit=profile.semantic_unit,
                blocks=current,
                boundary_signals=[unit.boundary_signal],
                split_reason="max_tokens",
                exceeds_max_tokens=_estimate_tokens(current) > profile.max_chunk_tokens,
            )
        )
    return chunks


def _repair_heading_only_drafts(
    drafts: list[_ChunkDraft],
    repair_actions: list[str],
) -> list[_ChunkDraft]:
    repaired: list[_ChunkDraft] = []
    index = 0

    while index < len(drafts):
        draft = drafts[index]
        if _is_heading_only_draft(draft) and index + 1 < len(drafts):
            next_draft = drafts[index + 1]
            merged_blocks = draft.blocks + next_draft.blocks
            merged_signals = list(dict.fromkeys(draft.boundary_signals + next_draft.boundary_signals))
            repaired.append(
                _ChunkDraft(
                    semantic_unit=next_draft.semantic_unit,
                    blocks=merged_blocks,
                    boundary_signals=merged_signals,
                    split_reason=next_draft.split_reason,
                    exceeds_max_tokens=next_draft.exceeds_max_tokens,
                )
            )
            repair_actions.append(f"merged_heading_only_chunk:{draft.blocks[0].block_id}")
            index += 2
            continue
        repaired.append(draft)
        index += 1

    return repaired


def _drop_empty_drafts(
    drafts: list[_ChunkDraft],
    repair_actions: list[str],
) -> list[_ChunkDraft]:
    kept: list[_ChunkDraft] = []
    for draft in drafts:
        meaningful = [
            block
            for block in draft.blocks
            if not _is_discardable_block(block) or block.has_table or block.has_image
        ]
        if not meaningful:
            repair_actions.append("dropped_empty_chunk")
            continue
        if len(meaningful) != len(draft.blocks):
            repair_actions.append(f"trimmed_empty_blocks:{draft.blocks[0].block_id}")
        kept.append(
            _ChunkDraft(
                semantic_unit=draft.semantic_unit,
                blocks=meaningful,
                boundary_signals=draft.boundary_signals,
                split_reason=draft.split_reason,
                exceeds_max_tokens=draft.exceeds_max_tokens,
                overlap_from_previous_block_ids=draft.overlap_from_previous_block_ids,
            )
        )
    return kept


def _merge_tiny_drafts(
    drafts: list[_ChunkDraft],
    repair_actions: list[str],
    max_chunk_tokens: int,
) -> list[_ChunkDraft]:
    """Merge drafts below *_TINY_CHUNK_FLOOR* tokens into the previous draft.

    Skips merging when the draft carries tables/images (non-text value even if
    text is small), when there is no previous draft, or when merging would
    exceed *max_chunk_tokens*.
    """
    merged: list[_ChunkDraft] = []
    for draft in drafts:
        if (
            draft.estimated_tokens < _TINY_CHUNK_FLOOR
            and not any(b.has_table or b.has_image for b in draft.blocks)
            and merged  # previous draft exists
            and _estimate_tokens(merged[-1].blocks + draft.blocks) <= max_chunk_tokens
        ):
            prev = merged[-1]
            combined_signals = list(
                dict.fromkeys(prev.boundary_signals + draft.boundary_signals)
            )
            merged[-1] = _ChunkDraft(
                semantic_unit=prev.semantic_unit,
                blocks=prev.blocks + draft.blocks,
                boundary_signals=combined_signals,
                split_reason=prev.split_reason,
                exceeds_max_tokens=prev.exceeds_max_tokens,
                overlap_from_previous_block_ids=prev.overlap_from_previous_block_ids,
            )
            block_id = draft.blocks[0].block_id if draft.blocks else "unknown"
            repair_actions.append(f"merged_tiny_chunk:{block_id}")
        else:
            merged.append(draft)
    return merged


def _apply_overlap(drafts: list[_ChunkDraft], estimated_overlap_tokens: int) -> None:
    if estimated_overlap_tokens <= 0:
        return
    for index in range(1, len(drafts)):
        previous = drafts[index - 1]
        current = drafts[index]
        current.overlap_from_previous_block_ids = _select_overlap_block_ids(
            previous.blocks,
            estimated_overlap_tokens,
        )


def _build_chunk(
    *,
    index: int,
    draft: _ChunkDraft,
    semantic_unit: str,
) -> ChunkPlanChunk:
    block_ids = [block.block_id for block in draft.blocks]
    return ChunkPlanChunk(
        chunk_id=f"chunk-{index + 1:04d}",
        chunk_index=index,
        semantic_unit=semantic_unit,
        page_start=min(block.page_number for block in draft.blocks),
        page_end=max(block.page_number for block in draft.blocks),
        block_count=len(block_ids),
        start_block_id=block_ids[0],
        end_block_id=block_ids[-1],
        block_ids=block_ids,
        overlap_from_previous_block_ids=draft.overlap_from_previous_block_ids,
        heading_path=_common_heading_path(draft.blocks),
        preview=_build_preview(draft.blocks),
        char_count=sum(block.char_count for block in draft.blocks),
        estimated_tokens=_estimate_tokens(draft.blocks),
        has_tables=any(block.has_table for block in draft.blocks),
        has_images=any(block.has_image for block in draft.blocks),
        boundary_signals=draft.boundary_signals,
        split_reason=draft.split_reason,
        exceeds_max_tokens=draft.exceeds_max_tokens,
    )


def _merge_blocks(units: list[_SemanticUnit]) -> list[DocumentStructureBlock]:
    blocks: list[DocumentStructureBlock] = []
    for unit in units:
        blocks.extend(unit.blocks)
    return blocks


def _estimate_overlap_tokens(overlap_strategy: str) -> int:
    normalized = overlap_strategy.lower()
    if "no overlap" in normalized:
        return 0
    if "sentence" in normalized:
        return 56
    if "paragraph" in normalized:
        return 96
    if "heading" in normalized:
        return 40
    return 48


def _select_overlap_block_ids(
    blocks: list[DocumentStructureBlock],
    estimated_overlap_tokens: int,
) -> list[str]:
    if estimated_overlap_tokens <= 0:
        return []
    for block in reversed(blocks):
        if block.has_table or block.has_image:
            continue
        if _is_heading_like(block):
            continue
        if block.char_count <= 0 and not block.text_preview:
            continue
        return [block.block_id]
    for block in reversed(blocks):
        if block.char_count > 0 or block.text_preview:
            return [block.block_id]
    return []


def _estimate_tokens(blocks: list[DocumentStructureBlock]) -> int:
    char_count = sum(block.char_count for block in blocks)
    estimated = int(math.ceil(char_count / 4)) if char_count > 0 else 0
    if estimated == 0 and any(block.has_table or block.has_image for block in blocks):
        estimated = 16
    return estimated


def _common_heading_path(blocks: list[DocumentStructureBlock]) -> list[str]:
    paths = [block.heading_path for block in blocks if block.heading_path]
    if not paths:
        return []
    common = list(paths[0])
    for path in paths[1:]:
        limit = min(len(common), len(path))
        match_index = 0
        while match_index < limit and common[match_index] == path[match_index]:
            match_index += 1
        common = common[:match_index]
        if not common:
            break
    return common


def _build_preview(blocks: list[DocumentStructureBlock], limit: int = 220) -> str:
    previews = [block.text_preview for block in blocks if block.text_preview]
    if not previews:
        return ""
    joined = " / ".join(previews[:3]).strip()
    return _truncate_preview(joined, limit=limit)


def _truncate_preview(value: str, *, limit: int = 180) -> str:
    normalized = " ".join(value.split()).strip()
    if len(normalized) <= limit:
        return normalized
    truncated = normalized[:limit].rsplit(" ", 1)[0].strip()
    if not truncated:
        truncated = normalized[:limit].strip()
    return f"{truncated}..."


def _should_force_subunit_boundary(
    *,
    current_blocks: list[DocumentStructureBlock],
    subunit: _SemanticUnit,
    profile: _PlannerProfile,
) -> bool:
    if not current_blocks:
        return False
    if _estimate_tokens(current_blocks) < _MIN_MEANINGFUL_TOKENS:
        return False
    if profile.secondary_driver == ChunkDriver.PROCEDURE_GROUP and subunit.boundary_signal == "procedure_group":
        return True
    if profile.secondary_driver == ChunkDriver.FAQ_PAIR and subunit.boundary_signal == "faq_pair":
        return True
    return False


def _is_heading_like(block: DocumentStructureBlock) -> bool:
    if block.structural_role == "heading":
        return True
    return block.semantic_role in _HEADING_ROLES


def _is_section_boundary_block(
    block: DocumentStructureBlock,
    *,
    secondary_driver: ChunkDriver | None,
) -> bool:
    if not _is_heading_like(block):
        return False
    if secondary_driver == ChunkDriver.PROCEDURE_GROUP and block.semantic_role == "step_heading":
        return False
    return block.semantic_role not in {"warning_heading", "tip_heading", "note_heading"}


def _is_clause_boundary_block(block: DocumentStructureBlock) -> bool:
    if block.semantic_role == "clause_heading":
        return True
    if not _is_heading_like(block):
        return False
    preview = block.text_preview.lower()
    return preview.startswith(("section ", "article ", "clause "))


def _is_procedure_start(block: DocumentStructureBlock) -> bool:
    return block.semantic_role in {"step_heading", "procedure_step"} or block.structural_role == "procedure"


def _is_faq_question(block: DocumentStructureBlock) -> bool:
    return block.semantic_role == "faq_question"


def _is_text_like(block: DocumentStructureBlock) -> bool:
    return block.semantic_role in _TEXTISH_ROLES or block.structural_role in {"paragraph", "list", "procedure", "page"}


def _is_anchor_attachment(block: DocumentStructureBlock) -> bool:
    return block.semantic_role in _ANCHOR_ROLES


def _looks_like_caption(block: DocumentStructureBlock) -> bool:
    if block.has_table or block.has_image:
        return False
    preview = block.text_preview.lower()
    if preview.startswith(("figure ", "fig.", "table ", "diagram", "caption")):
        return True
    return block.char_count > 0 and block.char_count <= 180 and block.structural_role in {"paragraph", "list"}


def _heading_boundary_signal(block: DocumentStructureBlock) -> str:
    if block.semantic_role == "clause_heading":
        return "clause"
    if block.semantic_role == "step_heading":
        return "procedure_group"
    if block.heading_level and block.heading_level >= 2:
        return "subsection"
    return "section"


def _shares_context(left: DocumentStructureBlock, right: DocumentStructureBlock) -> bool:
    if left.heading_path or right.heading_path:
        return bool(_common_prefix(left.heading_path, right.heading_path))
    return left.page_number == right.page_number


def _common_prefix(left: list[str], right: list[str]) -> list[str]:
    limit = min(len(left), len(right))
    prefix: list[str] = []
    for index in range(limit):
        if left[index] != right[index]:
            break
        prefix.append(left[index])
    return prefix


def _is_heading_only_draft(draft: _ChunkDraft) -> bool:
    return bool(draft.blocks) and all(_is_heading_like(block) for block in draft.blocks)
