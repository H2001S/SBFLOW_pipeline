from datetime import datetime
from typing import Literal, Optional
from uuid import UUID
from pydantic import BaseModel, Field


class Conversation(BaseModel):
    """A conversation between a user and the copilot."""
    conversation_id: UUID
    client_id: str
    copilot_id: str
    user_id: Optional[str] = None
    title: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class Message(BaseModel):
    """A single message in a conversation."""
    message_id: UUID
    conversation_id: UUID
    role: Literal["user", "assistant"]
    content: str
    
    # Retrieval metadata (only set on assistant messages)
    reformulated_query: Optional[str] = None
    query_intent: Optional[str] = None
    routed_document_ids: list[UUID] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)
    confidence: Optional[Literal["high", "medium", "low", "none"]] = None
    grounding_verified: Optional[bool] = None
    
    # Observability
    latency_ms: Optional[int] = None
    cost_usd: Optional[float] = None
    
    created_at: datetime


class ConversationHistory(BaseModel):
    """Loaded conversation history for use in retrieval pipeline."""
    conversation_id: UUID
    messages: list[Message]
    truncated: bool = False  # True if we dropped older messages due to token budget

class ConversationNotFoundError(Exception):
    """Raised when a conversation doesn't exist or doesn't belong to the requesting client/copilot."""
    pass