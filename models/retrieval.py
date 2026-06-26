from typing import Literal, Optional
from uuid import UUID
from pydantic import BaseModel, Field


# ============================================================
# Step 2 — Query reformulation outputs
# ============================================================

QueryIntent = Literal[
    "procedure",
    "specification", 
    "warning",
    "troubleshooting",
    "overview",
    "reference",
    "comparison",
    "other",
]


class SubQuery(BaseModel):
    """A single sub-query within a decomposed query."""
    query: str
    intent: QueryIntent


class ReformulatedQuery(BaseModel):
    """Output of step 2 — query reformulation."""
    type: Literal["single", "decomposed", "clarification_needed"]
    
    # If type == "single"
    reformulated_query: Optional[str] = None
    intent: Optional[QueryIntent] = None
    
    # If type == "decomposed"
    sub_queries: list[SubQuery] = Field(default_factory=list)
    synthesis_instruction: Optional[str] = None
    
    # If type == "clarification_needed"
    clarification_question: Optional[str] = None
    clarification_reason: Optional[str] = None

    # Detected language
    language: str = "en"


# ============================================================
# Step 3 — Document routing outputs
# ============================================================

class DocumentCandidate(BaseModel):
    """A document candidate shown to the user in the picker UI."""
    document_id: UUID
    name: str
    short_description: str


class RoutingDecision(BaseModel):
    """Output of step 3 — document routing."""
    action: Literal["route", "ask_user"]

    # If action == "route"
    document_ids: list[UUID] = Field(default_factory=list)

    # If action == "ask_user"
    candidates: list[DocumentCandidate] = Field(default_factory=list)
    reason: Optional[str] = None


class NoDocumentsError(Exception):
    """Raised when a copilot has zero documents and routing cannot proceed."""
    pass


# ============================================================
# Step 4-5 — Retrieval outputs
# ============================================================

class RetrievedChunk(BaseModel):
    """A chunk returned by retrieval, with relevance metadata."""
    chunk_id: str
    document_id: UUID
    document_name: str
    chunk_index: int
    text: str
    contextual_prefix: str
    page_start: int
    page_end: int
    section_hierarchy: list[str]
    
    # Classification fields
    has_procedure: bool
    has_warning: bool
    has_specification: bool
    primary_intent: str
    has_table: bool
    has_image: bool
    vision_enriched: bool
    image_descriptions: dict = Field(default_factory=dict)
    
    # Scoring
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    boosted_score: Optional[float] = None  # After intent-aware boosting
    
    # Source sub-query (for decomposed queries)
    source_sub_query: Optional[str] = None

    # Neighbor expansion flag
    is_neighbor: bool = False


class AssembledContext(BaseModel):
    """Output of step 7 — context assembly. Contains the prompts ready
    to send to Sonnet for answer generation."""
    system_prompt: str
    user_prompt: str
    # Maps citation IDs ("1", "2", ...) back to the actual chunks.
    # Used by step 8 (generation) to render user-facing citations and by
    # step 9 (grounding verification) to check that cited chunks actually
    # support each claim.
    chunk_id_map: dict[str, RetrievedChunk]
    # Rough token estimate of (system + user) prompt for budget tracking.
    estimated_tokens: int


# ============================================================
# Step 8-9 — Answer generation outputs
# ============================================================

class CitationImage(BaseModel):
    """A signed image URL attached to a citation."""
    url: str
    description: Optional[str] = None


class Citation(BaseModel):
    """A citation linking an answer claim to a source chunk."""
    chunk_id: str
    document_name: str
    page: int
    section: Optional[str] = None
    quote: Optional[str] = None  # Optional excerpt from the chunk
    image_urls: list[CitationImage] = Field(default_factory=list)


class GeneratedAnswer(BaseModel):
    """Output of step 8 — answer generation."""
    answer: str  # Markdown-formatted answer with inline citations
    citations: list[Citation]
    used_chunk_ids: list[str]  # Subset of retrieved chunks actually cited


class GroundingResult(BaseModel):
    """Output of step 9 — grounding verification."""
    is_grounded: bool
    confidence: Literal["high", "medium", "low", "none"]
    ungrounded_claims: list[str] = Field(default_factory=list)
    final_answer: str  # Possibly modified version of the answer
    final_citations: list[Citation]


# ============================================================
# API request/response models
# ============================================================

class QueryRequest(BaseModel):
    """POST /query request body."""
    query: str
    conversation_id: UUID
    copilot_id: str
    client_id: Optional[str] = None  # Set by auth middleware, not from request
    user_id: Optional[str] = None
    
    # Optional: user picked specific documents (overrides routing)
    document_ids: Optional[list[UUID]] = None


class QueryResponse(BaseModel):
    """POST /query response body."""
    message_id: UUID
    answer: str
    citations: list[Citation]
    confidence: Literal["high", "medium", "low", "none"]
    
    # Optional UI signals
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    
    needs_picker: bool = False
    picker_candidates: list[dict] = Field(default_factory=list)
    
    # Observability
    latency_ms: int
    
    # Debug fields (could be hidden in production)
    reformulated_query: Optional[str] = None
    query_intent: Optional[str] = None
    sub_queries: Optional[list[str]] = None