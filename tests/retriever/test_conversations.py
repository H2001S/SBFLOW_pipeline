"""Tests for conversation history loading."""

import asyncio

import pytest
from uuid import uuid4

from models.conversation import ConversationNotFoundError
from services.retriever.conversations import load_conversation_history
from utils.supabase import get_supabase_client

# Every test here inserts into and reads from live Supabase tables, so the
# whole module is integration-only and is excluded from the default run.
pytestmark = pytest.mark.integration


@pytest.fixture
def supabase():
    return get_supabase_client()


@pytest.fixture
def test_conversation(supabase):
    """Create a test conversation with a few messages, clean up after."""
    client_id = "test_client"
    copilot_id = "test_copilot"

    conv_result = supabase.table("conversations").insert({
        "client_id": client_id,
        "copilot_id": copilot_id,
        "title": "Test conversation",
    }).execute()

    conv_id = conv_result.data[0]["conversation_id"]

    # Insert 3 messages
    supabase.table("messages").insert([
        {
            "conversation_id": conv_id,
            "role": "user",
            "content": "How do I set up the extender?",
        },
        {
            "conversation_id": conv_id,
            "role": "assistant",
            "content": "There are three methods: WPS, Tether app, or web browser.",
        },
        {
            "conversation_id": conv_id,
            "role": "user",
            "content": "Tell me about the WPS method",
        },
    ]).execute()

    yield {"conversation_id": conv_id, "client_id": client_id, "copilot_id": copilot_id}

    # Cleanup
    supabase.table("conversations").delete().eq("conversation_id", conv_id).execute()


def test_load_basic_history(test_conversation):
    history = asyncio.run(load_conversation_history(
        conversation_id=test_conversation["conversation_id"],
        client_id=test_conversation["client_id"],
        copilot_id=test_conversation["copilot_id"],
    ))

    assert len(history.messages) == 3
    assert history.messages[0].role == "user"
    assert history.messages[1].role == "assistant"
    assert history.messages[2].role == "user"
    assert not history.truncated


def test_wrong_client_raises(test_conversation):
    with pytest.raises(ConversationNotFoundError):
        asyncio.run(load_conversation_history(
            conversation_id=test_conversation["conversation_id"],
            client_id="wrong_client",
            copilot_id=test_conversation["copilot_id"],
        ))


def test_nonexistent_conversation_raises():
    with pytest.raises(ConversationNotFoundError):
        asyncio.run(load_conversation_history(
            conversation_id=uuid4(),
            client_id="any",
            copilot_id="any",
        ))


def test_empty_conversation_returns_empty(supabase):
    """A conversation with no messages should return an empty history."""
    conv_result = supabase.table("conversations").insert({
        "client_id": "test_client",
        "copilot_id": "test_copilot",
    }).execute()
    conv_id = conv_result.data[0]["conversation_id"]

    try:
        history = asyncio.run(load_conversation_history(
            conversation_id=conv_id,
            client_id="test_client",
            copilot_id="test_copilot",
        ))
        assert history.messages == []
        assert not history.truncated
    finally:
        supabase.table("conversations").delete().eq("conversation_id", conv_id).execute()
