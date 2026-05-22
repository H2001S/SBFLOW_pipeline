import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


class DocumentStructureBoundingBox(BaseModel):
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None


class DocumentStructureHeading(BaseModel):
    block_id: str
    page_number: int
    level: int = Field(ge=1, le=6)
    title: str = Field(min_length=1)


class DocumentStructureBlock(BaseModel):
    block_id: str
    page_number: int
    block_index: int = Field(ge=0)
    block_type: str = Field(min_length=1)
    structural_role: str = Field(min_length=1)
    semantic_role: str = Field(default="content", min_length=1)
    heading_level: int | None = Field(default=None, ge=1, le=6)
    heading_path: list[str] = Field(default_factory=list)
    text_preview: str = ""
    text: str = ""
    char_count: int = Field(ge=0)
    has_table: bool = False
    has_image: bool = False
    bbox: DocumentStructureBoundingBox | None = None
    image_relative_path: str | None = None


class DocumentStructurePage(BaseModel):
    page_number: int
    block_count: int = Field(ge=0)
    char_count: int = Field(ge=0)
    has_tables: bool = False
    has_images: bool = False
    headings: list[str] = Field(default_factory=list)
    blocks: list[DocumentStructureBlock] = Field(default_factory=list)


class DocumentStructureManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parser: str = Field(min_length=1)
    detected_format: str = Field(min_length=1)
    page_count: int = Field(ge=0)
    total_blocks: int = Field(ge=0)
    total_chars: int = Field(ge=0)
    heading_count: int = Field(ge=0)
    table_count: int = Field(ge=0)
    image_count: int = Field(ge=0)
    block_type_counts: dict[str, int] = Field(default_factory=dict)
    headings: list[DocumentStructureHeading] = Field(default_factory=list)
    pages: list[DocumentStructurePage] = Field(default_factory=list)


class RelevanceDecision(StrEnum):
    PROCEED = "proceed"
    WARN_WAIT = "warn_wait"
    PAUSE = "pause"


class DocumentFamily(StrEnum):
    TECHNICAL_MANUAL = "technical_manual"
    POLICY = "policy"
    CONTRACT = "contract"
    REPORT = "report"
    FAQ = "faq"
    SLIDE_DECK = "slide_deck"
    SPREADSHEET = "spreadsheet"
    RESUME = "resume"
    GENERAL_REFERENCE = "general_reference"
    UNKNOWN = "unknown"


class ChunkDriver(StrEnum):
    SECTION = "section"
    CLAUSE = "clause"
    PROCEDURE_GROUP = "procedure_group"
    FAQ_PAIR = "faq_pair"
    SLIDE = "slide"
    SHEET_REGION = "sheet_region"
    PAGE = "page"
    PARAGRAPH_GROUP = "paragraph_group"


_CHUNK_BOUNDARY_ALIASES = {
    "heading": "section",
    "major_section": "section",
    "section": "section",
    "subsection": "subsection",
    "chapter": "chapter",
    "clause": "clause",
    "procedure": "procedure_group",
    "procedure_group": "procedure_group",
    "faq": "faq_pair",
    "faq_pair": "faq_pair",
    "page": "page_break",
    "page_break": "page_break",
    "slide": "slide",
    "sheet": "sheet_region",
    "sheet_region": "sheet_region",
    "table": "table",
    "figure": "figure",
    "image": "figure",
}
_ALLOWED_CHUNK_BOUNDARIES = {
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
}
_NEVER_SPLIT_ALIASES = {
    "procedure_step": "procedure_group",
    "procedure_group": "procedure_group",
    "table": "table_package",
    "table_package": "table_package",
    "image_caption": "figure_package",
    "figure_package": "figure_package",
    "faq_pair": "faq_pair",
    "list_item": "list_group",
    "list_group": "list_group",
    "clause": "clause_package",
    "clause_package": "clause_package",
}
_ALLOWED_NEVER_SPLIT = {
    "procedure_group",
    "table_package",
    "figure_package",
    "faq_pair",
    "list_group",
    "clause_package",
}
_ATTACH_RULE_ALIASES = {
    "table_package": "table_package",
    "figure_package": "figure_package",
    "note_with_anchor": "note_with_anchor",
    "warning_with_anchor": "warning_with_anchor",
    "tip_with_anchor": "tip_with_anchor",
    "list_with_intro": "list_with_intro",
    "step_heading_with_body": "step_heading_with_body",
    "faq_answer_with_question": "faq_answer_with_question",
}
_ALLOWED_ATTACH_RULES = set(_ATTACH_RULE_ALIASES.values())
_TRAIT_ALIASES = {
    "step_sequences": "step_sequences",
    "qa_pairs": "qa_pairs",
    "legal_numbering": "legal_numbering",
    "dense_tables": "dense_tables",
    "figure_heavy": "figure_heavy",
    "multilingual_appendix": "multilingual_appendix",
    "front_matter": "front_matter",
    "ocr_noise": "ocr_noise",
    "low_text_headings": "low_text_headings",
}
_ALLOWED_TRAITS = set(_TRAIT_ALIASES.values())
_DOCUMENT_FAMILY_ALIASES = {
    "technical_manual": DocumentFamily.TECHNICAL_MANUAL,
    "manual": DocumentFamily.TECHNICAL_MANUAL,
    "user_guide": DocumentFamily.TECHNICAL_MANUAL,
    "policy": DocumentFamily.POLICY,
    "contract": DocumentFamily.CONTRACT,
    "report": DocumentFamily.REPORT,
    "faq": DocumentFamily.FAQ,
    "slide_deck": DocumentFamily.SLIDE_DECK,
    "spreadsheet": DocumentFamily.SPREADSHEET,
    "resume": DocumentFamily.RESUME,
    "general_reference": DocumentFamily.GENERAL_REFERENCE,
    "reference": DocumentFamily.GENERAL_REFERENCE,
    "unknown": DocumentFamily.UNKNOWN,
}
_CHUNK_DRIVER_ALIASES = {
    "section": ChunkDriver.SECTION,
    "clause": ChunkDriver.CLAUSE,
    "procedure": ChunkDriver.PROCEDURE_GROUP,
    "procedure_group": ChunkDriver.PROCEDURE_GROUP,
    "faq": ChunkDriver.FAQ_PAIR,
    "faq_pair": ChunkDriver.FAQ_PAIR,
    "slide": ChunkDriver.SLIDE,
    "sheet": ChunkDriver.SHEET_REGION,
    "sheet_region": ChunkDriver.SHEET_REGION,
    "page": ChunkDriver.PAGE,
    "paragraph_group": ChunkDriver.PARAGRAPH_GROUP,
    "paragraph group": ChunkDriver.PARAGRAPH_GROUP,
}


class DocumentSummaryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        normalized = " ".join(value.split())
        sentences = [sentence.strip() for sentence in _SENTENCE_SPLIT_PATTERN.split(normalized) if sentence.strip()]
        if len(sentences) != 3:
            raise ValueError("Document summary must contain exactly three sentences")
        return normalized


class DocumentStrategy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_boundaries: list[str] = Field(min_length=1)
    never_split: list[str] = Field(default_factory=list)
    semantic_unit: str = Field(min_length=1)
    document_family: DocumentFamily = DocumentFamily.UNKNOWN
    primary_driver: ChunkDriver | None = None
    secondary_driver: ChunkDriver | None = None
    fallback_driver: ChunkDriver | None = None
    attach_rules: list[str] = Field(default_factory=list)
    observed_traits: list[str] = Field(default_factory=list)
    profile_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    target_chunk_tokens: int = Field(ge=64)
    max_chunk_tokens: int = Field(ge=64)
    overlap_strategy: str = Field(min_length=1)
    has_images: bool
    has_tables: bool
    language: str = Field(min_length=2, max_length=32)
    relevance_score: float = Field(ge=0.0, le=100.0)
    relevance_reason: str = Field(min_length=1)

    @field_validator("chunk_boundaries")
    @classmethod
    def normalize_chunk_boundaries(cls, value: list[str]) -> list[str]:
        return _normalize_controlled_list(
            value,
            aliases=_CHUNK_BOUNDARY_ALIASES,
            allowed=_ALLOWED_CHUNK_BOUNDARIES,
            field_name="chunk_boundaries",
        )

    @field_validator("never_split")
    @classmethod
    def normalize_never_split(cls, value: list[str]) -> list[str]:
        return _normalize_controlled_list(
            value,
            aliases=_NEVER_SPLIT_ALIASES,
            allowed=_ALLOWED_NEVER_SPLIT,
            field_name="never_split",
        )

    @field_validator("attach_rules")
    @classmethod
    def normalize_attach_rules(cls, value: list[str]) -> list[str]:
        return _normalize_controlled_list(
            value,
            aliases=_ATTACH_RULE_ALIASES,
            allowed=_ALLOWED_ATTACH_RULES,
            field_name="attach_rules",
        )

    @field_validator("observed_traits")
    @classmethod
    def normalize_observed_traits(cls, value: list[str]) -> list[str]:
        return _normalize_controlled_list(
            value,
            aliases=_TRAIT_ALIASES,
            allowed=_ALLOWED_TRAITS,
            field_name="observed_traits",
        )

    @field_validator("document_family", mode="before")
    @classmethod
    def normalize_document_family(cls, value: str | DocumentFamily) -> DocumentFamily:
        if isinstance(value, DocumentFamily):
            return value
        key = _normalize_token(value)
        if key not in _DOCUMENT_FAMILY_ALIASES:
            raise ValueError(f"Unsupported document_family: {value}")
        return _DOCUMENT_FAMILY_ALIASES[key]

    @field_validator("primary_driver", "secondary_driver", "fallback_driver", mode="before")
    @classmethod
    def normalize_chunk_drivers(
        cls,
        value: str | ChunkDriver | None,
    ) -> ChunkDriver | None:
        if value is None:
            return None
        if isinstance(value, ChunkDriver):
            return value
        key = _normalize_token(value)
        if key not in _CHUNK_DRIVER_ALIASES:
            raise ValueError(f"Unsupported chunk driver: {value}")
        return _CHUNK_DRIVER_ALIASES[key]

    @field_validator("semantic_unit", "overlap_strategy", "language", "relevance_reason")
    @classmethod
    def normalize_text_fields(cls, value: str) -> str:
        normalized = " ".join(value.split()).strip()
        if not normalized:
            raise ValueError("Field must not be empty")
        return normalized

    @model_validator(mode="after")
    def validate_chunk_sizes(self) -> "DocumentStrategy":
        if self.max_chunk_tokens < self.target_chunk_tokens:
            raise ValueError("max_chunk_tokens must be greater than or equal to target_chunk_tokens")
        if not self.chunk_boundaries:
            raise ValueError("chunk_boundaries must not be empty")
        semantic_driver = _CHUNK_DRIVER_ALIASES.get(_normalize_token(self.semantic_unit))
        if semantic_driver is None:
            raise ValueError(f"Unsupported semantic_unit: {self.semantic_unit}")
        if self.primary_driver is None:
            self.primary_driver = semantic_driver
        self.semantic_unit = self.primary_driver.value
        if self.fallback_driver is None:
            if self.primary_driver in {ChunkDriver.SLIDE, ChunkDriver.SHEET_REGION, ChunkDriver.PAGE}:
                self.fallback_driver = ChunkDriver.PAGE
            else:
                self.fallback_driver = ChunkDriver.PARAGRAPH_GROUP
        if self.secondary_driver == self.primary_driver:
            self.secondary_driver = None
        return self

    def uses_attach_rule(self, rule: str) -> bool:
        normalized = _normalize_controlled_value(
            rule,
            aliases=_ATTACH_RULE_ALIASES,
            allowed=_ALLOWED_ATTACH_RULES,
            field_name="attach_rules",
        )
        return normalized in self.attach_rules

    def has_trait(self, trait: str) -> bool:
        normalized = _normalize_controlled_value(
            trait,
            aliases=_TRAIT_ALIASES,
            allowed=_ALLOWED_TRAITS,
            field_name="observed_traits",
        )
        return normalized in self.observed_traits


def _normalize_controlled_list(
    values: list[str],
    *,
    aliases: dict[str, str],
    allowed: set[str],
    field_name: str,
) -> list[str]:
    return [
        _normalize_controlled_value(
            value,
            aliases=aliases,
            allowed=allowed,
            field_name=field_name,
        )
        for value in values
        if value and value.strip()
    ]


def _normalize_controlled_value(
    value: str,
    *,
    aliases: dict[str, str],
    allowed: set[str],
    field_name: str,
) -> str:
    key = _normalize_token(value)
    normalized = aliases.get(key, key)
    if normalized not in allowed:
        raise ValueError(f"Unsupported {field_name} value: {value}")
    return normalized


def _normalize_token(value: str) -> str:
    return "_".join(str(value).strip().lower().replace("-", " ").split())


def decide_relevance(
    relevance_score: float,
    *,
    proceed_threshold: float,
    warn_threshold: float,
) -> RelevanceDecision:
    if warn_threshold > proceed_threshold:
        raise ValueError("warn_threshold must be less than or equal to proceed_threshold")
    if relevance_score >= proceed_threshold:
        return RelevanceDecision.PROCEED
    if relevance_score >= warn_threshold:
        return RelevanceDecision.WARN_WAIT
    return RelevanceDecision.PAUSE
