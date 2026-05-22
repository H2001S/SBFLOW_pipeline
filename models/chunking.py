from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

class AssembledChunk(BaseModel):
    chunk_id: str
    chunk_index: int
    document_id: str
    semantic_unit: str
    page_start: int
    page_end: int
    heading_path: list[str] = Field(default_factory=list)
    text: str
    char_count: int
    estimated_tokens: int
    has_tables: bool = False
    has_images: bool = False
    image_storage_paths: list[str] = Field(default_factory=list)
    image_descriptions: dict[str, str] = Field(default_factory=dict)
    vision_enriched: bool = False
    contextual_prefix: str = ""
    has_procedure: bool = False
    has_warning: bool = False
    has_specification: bool = False
    primary_intent: str = "other"
    boundary_signals: list[str] = Field(default_factory=list)
    split_reason: str
    block_ids: list[str] = Field(default_factory=list)


class ChunkPlanChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    semantic_unit: str = Field(min_length=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    block_count: int = Field(ge=1)
    start_block_id: str = Field(min_length=1)
    end_block_id: str = Field(min_length=1)
    block_ids: list[str] = Field(min_length=1)
    overlap_from_previous_block_ids: list[str] = Field(default_factory=list)
    heading_path: list[str] = Field(default_factory=list)
    preview: str = ""
    char_count: int = Field(ge=0)
    estimated_tokens: int = Field(ge=0)
    has_tables: bool = False
    has_images: bool = False
    boundary_signals: list[str] = Field(default_factory=list)
    split_reason: str = Field(min_length=1)
    exceeds_max_tokens: bool = False

    @field_validator(
        "block_ids",
        "overlap_from_previous_block_ids",
        "heading_path",
        "boundary_signals",
    )
    @classmethod
    def normalize_string_lists(cls, value: list[str]) -> list[str]:
        return [" ".join(item.split()).strip() for item in value if item and item.strip()]

    @field_validator("semantic_unit", "preview", "split_reason")
    @classmethod
    def normalize_text_fields(cls, value: str) -> str:
        return " ".join(value.split()).strip()

    @model_validator(mode="after")
    def validate_consistency(self) -> "ChunkPlanChunk":
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start")
        if self.block_count != len(self.block_ids):
            raise ValueError("block_count must match the number of block_ids")
        return self


class ChunkPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    planner_version: str = Field(default="v1", min_length=1)
    parser: str = Field(min_length=1)
    detected_format: str = Field(min_length=1)
    document_family: str = Field(min_length=1)
    primary_driver: str = Field(min_length=1)
    secondary_driver: str | None = None
    fallback_driver: str = Field(min_length=1)
    semantic_unit: str = Field(min_length=1)
    target_chunk_tokens: int = Field(ge=64)
    max_chunk_tokens: int = Field(ge=64)
    overlap_strategy: str = Field(min_length=1)
    estimated_overlap_tokens: int = Field(ge=0)
    chunk_boundaries_applied: list[str] = Field(default_factory=list)
    never_split_applied: list[str] = Field(default_factory=list)
    attach_rules_applied: list[str] = Field(default_factory=list)
    observed_traits: list[str] = Field(default_factory=list)
    profile_confidence: float = Field(ge=0.0, le=1.0)
    repair_actions: list[str] = Field(default_factory=list)
    total_chunks: int = Field(ge=0)
    total_blocks: int = Field(ge=0)
    total_estimated_tokens: int = Field(ge=0)
    chunks: list[ChunkPlanChunk] = Field(default_factory=list)

    @field_validator(
        "chunk_boundaries_applied",
        "never_split_applied",
        "attach_rules_applied",
        "observed_traits",
        "repair_actions",
    )
    @classmethod
    def normalize_rule_lists(cls, value: list[str]) -> list[str]:
        return [" ".join(item.split()).strip() for item in value if item and item.strip()]

    @field_validator(
        "planner_version",
        "document_family",
        "primary_driver",
        "secondary_driver",
        "fallback_driver",
        "semantic_unit",
        "overlap_strategy",
    )
    @classmethod
    def normalize_text_fields(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = " ".join(value.split()).strip()
        if not normalized:
            raise ValueError("Field must not be empty")
        return normalized

    @model_validator(mode="after")
    def validate_consistency(self) -> "ChunkPlan":
        if self.max_chunk_tokens < self.target_chunk_tokens:
            raise ValueError("max_chunk_tokens must be greater than or equal to target_chunk_tokens")
        if self.total_chunks != len(self.chunks):
            raise ValueError("total_chunks must match the number of chunks")
        return self
