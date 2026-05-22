"""Conversation persistence and history loading for the retrieval pipeline."""

from uuid import UUID

from models.conversation import (
    ConversationHistory,
    ConversationNotFoundError,
    Message,
)
from utils.supabase import get_supabase_client


# Approximate tokens per character. Conservative estimate.
# Used for truncating conversation history to fit token budget.
CHARS_PER_TOKEN = 4
TOKEN_BUDGET = 2000
MAX_MESSAGES = 10


def _estimate_tokens(text: str) -> int:
    """Rough token estimate. ~4 chars per token in most languages."""
    return len(text) // CHARS_PER_TOKEN


async def load_conversation_history(
    conversation_id: UUID,
    client_id: str,
    copilot_id: str,
) -> ConversationHistory:
    """
    Load the last 10 messages of a conversation.
    
    Args:
        conversation_id: The UUID of the conversation to load.
        client_id: Tenant identifier — must match the conversation's client_id.
        copilot_id: Copilot identifier — must match the conversation's copilot_id.
    
    Returns:
        ConversationHistory with up to 10 most recent messages, oldest first,
        truncated to MAX 2000 tokens (drops oldest first when over budget).
    
    Raises:
        ConversationNotFoundError: If the conversation doesn't exist or doesn't
            belong to the specified client/copilot.
    """
    supabase = get_supabase_client()
    
    # Verify the conversation exists and belongs to this client/copilot
    conv_result = (
        supabase.table("conversations")
        .select("conversation_id")
        .eq("conversation_id", str(conversation_id))
        .eq("client_id", client_id)
        .eq("copilot_id", copilot_id)
        .execute()
    )
    
    if not conv_result.data:
        raise ConversationNotFoundError(
            f"Conversation {conversation_id} not found for client={client_id}, "
            f"copilot={copilot_id}"
        )
    
    # Load recent messages
    # Strategy: fetch the last MAX_MESSAGES in DESC order, then reverse to ASC
    # This gets us the most recent messages even when there are hundreds of older ones.
    messages_result = (
        supabase.table("messages")
        .select("*")
        .eq("conversation_id", str(conversation_id))
        .order("created_at", desc=True)
        .limit(MAX_MESSAGES)
        .execute()
    )
    
    if not messages_result.data:
        # Empty conversation — valid, return empty history
        return ConversationHistory(
            conversation_id=conversation_id,
            messages=[],
            truncated=False,
        )
    
    # Reverse to chronological order (oldest first)
    raw_messages = list(reversed(messages_result.data))
    
    # Convert to Pydantic models
    messages = [Message(**row) for row in raw_messages]
    
    # Apply token budget — drop oldest messages if over budget
    truncated = False
    total_tokens = sum(_estimate_tokens(m.content) for m in messages)
    
    while total_tokens > TOKEN_BUDGET and len(messages) > 1:
        dropped = messages.pop(0)
        total_tokens -= _estimate_tokens(dropped.content)
        truncated = True
    
    return ConversationHistory(
        conversation_id=conversation_id,
        messages=messages,
        truncated=truncated,
    )


async def create_conversation(
    *,
    client_id: str,
    copilot_id: str,
    user_id: str | None = None,
    title: str | None = None,
) -> dict:
    """Create a new conversation in Supabase. Returns the inserted row."""
    supabase = get_supabase_client()
    payload: dict = {
        "client_id": client_id,
        "copilot_id": copilot_id,
    }
    if user_id is not None:
        payload["user_id"] = user_id
    if title is not None:
        payload["title"] = title

    result = supabase.table("conversations").insert(payload).execute()
    if not result.data:
        raise RuntimeError("Failed to create conversation")
    return result.data[0]


async def save_message(
    *,
    conversation_id: UUID,
    role: str,
    content: str,
    reformulated_query: str | None = None,
    query_intent: str | None = None,
    routed_document_ids: list | None = None,
    retrieved_chunk_ids: list | None = None,
    citations: list | None = None,
    confidence: str | None = None,
    grounding_verified: bool | None = None,
    latency_ms: int | None = None,
    cost_usd: float | None = None,
) -> dict:
    """Save a message to the conversation. Returns the inserted row."""
    supabase = get_supabase_client()
    payload: dict = {
        "conversation_id": str(conversation_id),
        "role": role,
        "content": content,
    }
    if reformulated_query is not None:
        payload["reformulated_query"] = reformulated_query
    if query_intent is not None:
        payload["query_intent"] = query_intent
    if routed_document_ids is not None:
        payload["routed_document_ids"] = [str(d) for d in routed_document_ids]
    if retrieved_chunk_ids is not None:
        payload["retrieved_chunk_ids"] = retrieved_chunk_ids
    if citations is not None:
        payload["citations"] = [
            c.model_dump(mode="json") if hasattr(c, "model_dump") else c
            for c in citations
        ]
    if confidence is not None:
        payload["confidence"] = confidence
    if grounding_verified is not None:
        payload["grounding_verified"] = grounding_verified
    if latency_ms is not None:
        payload["latency_ms"] = latency_ms
    if cost_usd is not None:
        payload["cost_usd"] = cost_usd

    result = supabase.table("messages").insert(payload).execute()
    if not result.data:
        raise RuntimeError("Failed to save message")
    return result.data[0]


async def list_messages(
    conversation_id: UUID,
    client_id: str,
    copilot_id: str,
) -> list[Message]:
    """List all messages for a conversation in chronological order. Verifies tenant scope."""
    supabase = get_supabase_client()

    # Verify conversation belongs to this client+copilot
    conv_result = (
        supabase.table("conversations")
        .select("conversation_id")
        .eq("conversation_id", str(conversation_id))
        .eq("client_id", client_id)
        .eq("copilot_id", copilot_id)
        .execute()
    )
    if not conv_result.data:
        raise ConversationNotFoundError(
            f"Conversation {conversation_id} not found for client={client_id}, copilot={copilot_id}"
        )

    messages_result = (
        supabase.table("messages")
        .select("*")
        .eq("conversation_id", str(conversation_id))
        .order("created_at", desc=False)
        .execute()
    )

    if not messages_result.data:
        return []

    return [Message(**row) for row in messages_result.data]