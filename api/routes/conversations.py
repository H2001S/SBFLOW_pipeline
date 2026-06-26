from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from models.auth import CurrentUser
from models.conversation import ConversationNotFoundError
from services.retriever.conversations import (
    create_conversation,
    list_messages,
)
from utils.auth import get_current_user, verify_copilot_access

router = APIRouter(tags=["conversations"], prefix="/conversations")


class CreateConversationRequest(BaseModel):
    copilot_id: str
    title: str | None = None


class CreateConversationResponse(BaseModel):
    conversation_id: UUID
    client_id: str
    copilot_id: str
    user_id: str | None = None
    title: str | None = None
    created_at: str


class ConversationOut(BaseModel):
    conversation_id: UUID
    copilot_id: str
    title: str | None = None
    created_at: str
    updated_at: str


class ListConversationsResponse(BaseModel):
    conversations: list[ConversationOut] = Field(default_factory=list)


class MessageOut(BaseModel):
    message_id: UUID
    role: str
    content: str
    citations: list = Field(default_factory=list)
    confidence: str | None = None
    created_at: str


class ListMessagesResponse(BaseModel):
    conversation_id: UUID
    messages: list[MessageOut]


@router.get("", response_model=ListConversationsResponse)
async def list_conversations_endpoint(
    copilot_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> ListConversationsResponse:
    await verify_copilot_access(copilot_id, user.client_id)

    from utils.supabase import get_supabase_client

    sb = get_supabase_client()
    result = (
        sb.table("conversations")
        .select("conversation_id, copilot_id, title, created_at, updated_at")
        .eq("client_id", str(user.client_id))
        .eq("copilot_id", copilot_id)
        .order("updated_at", desc=True)
        .execute()
    )

    return ListConversationsResponse(
        conversations=[
            ConversationOut(
                conversation_id=UUID(row["conversation_id"]),
                copilot_id=row["copilot_id"],
                title=row.get("title"),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in (result.data or [])
        ],
    )


@router.post("", response_model=CreateConversationResponse)
async def create_conversation_endpoint(
    request: CreateConversationRequest,
    user: CurrentUser = Depends(get_current_user),
) -> CreateConversationResponse:
    await verify_copilot_access(request.copilot_id, user.client_id)

    try:
        conv = await create_conversation(
            client_id=str(user.client_id),
            copilot_id=request.copilot_id,
            user_id=str(user.user_id),
            title=request.title,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return CreateConversationResponse(
        conversation_id=UUID(conv["conversation_id"]),
        client_id=conv["client_id"],
        copilot_id=conv["copilot_id"],
        user_id=conv.get("user_id"),
        title=conv.get("title"),
        created_at=conv["created_at"],
    )


@router.get("/{conversation_id}/messages", response_model=ListMessagesResponse)
async def list_messages_endpoint(
    conversation_id: UUID,
    user: CurrentUser = Depends(get_current_user),
) -> ListMessagesResponse:
    # Look up conversation to get copilot_id, then verify access
    from utils.supabase import get_supabase_client

    sb = get_supabase_client()
    conv_result = (
        sb.table("conversations")
        .select("copilot_id, client_id")
        .eq("conversation_id", str(conversation_id))
        .single()
        .execute()
    )
    if not conv_result.data:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conv_data = conv_result.data
    if conv_data["client_id"] != str(user.client_id):
        raise HTTPException(status_code=403, detail="Conversation does not belong to your organization")

    try:
        messages = await list_messages(
            conversation_id=conversation_id,
            client_id=str(user.client_id),
            copilot_id=conv_data["copilot_id"],
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ListMessagesResponse(
        conversation_id=conversation_id,
        messages=[
            MessageOut(
                message_id=msg.message_id,
                role=msg.role,
                content=msg.content,
                citations=msg.citations or [],
                confidence=msg.confidence,
                created_at=msg.created_at.isoformat() if hasattr(msg.created_at, "isoformat") else str(msg.created_at),
            )
            for msg in messages
        ],
    )
