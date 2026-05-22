from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from models.conversation import ConversationNotFoundError
from services.retriever.conversations import (
    create_conversation,
    list_messages,
)

router = APIRouter(tags=["conversations"], prefix="/conversations")


class CreateConversationRequest(BaseModel):
    client_id: str
    copilot_id: str
    user_id: str | None = None
    title: str | None = None


class CreateConversationResponse(BaseModel):
    conversation_id: UUID
    client_id: str
    copilot_id: str
    user_id: str | None = None
    title: str | None = None
    created_at: str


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


@router.post("", response_model=CreateConversationResponse)
async def create_conversation_endpoint(
    request: CreateConversationRequest,
) -> CreateConversationResponse:
    try:
        conv = await create_conversation(
            client_id=request.client_id,
            copilot_id=request.copilot_id,
            user_id=request.user_id,
            title=request.title,
        )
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
    client_id: str,
    copilot_id: str,
) -> ListMessagesResponse:
    try:
        messages = await list_messages(
            conversation_id=conversation_id,
            client_id=client_id,
            copilot_id=copilot_id,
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
