"""Tests for query reformulation."""

from __future__ import annotations

import asyncio

import pytest
from datetime import datetime, timezone
from uuid import uuid4

from models.conversation import ConversationHistory, Message
from models.retrieval import ReformulatedQuery
from services.retriever.reformulation import reformulate_query


@pytest.fixture
def empty_history():
    return ConversationHistory(
        conversation_id=uuid4(),
        messages=[],
        truncated=False,
    )


@pytest.fixture
def history_with_setup_context():
    conv_id = uuid4()
    messages = [
        Message(
            message_id=uuid4(),
            conversation_id=conv_id,
            role="user",
            content="What setup methods are available for the extender?",
            created_at=datetime.now(timezone.utc),
        ),
        Message(
            message_id=uuid4(),
            conversation_id=conv_id,
            role="assistant",
            content="Three methods are available: TP-Link Tether app, web browser, or WPS button.",
            created_at=datetime.now(timezone.utc),
        ),
    ]
    return ConversationHistory(
        conversation_id=conv_id,
        messages=messages,
        truncated=False,
    )


@pytest.mark.integration
def test_simple_procedural_query_returns_single(empty_history):
    result = asyncio.run(reformulate_query(
        query="How do I install the device?",
        history=empty_history,
    ))
    assert isinstance(result, ReformulatedQuery)
    assert result.type == "single"
    assert result.reformulated_query is not None
    assert result.intent == "procedure"
    assert result.language == "en"


@pytest.mark.integration
def test_specification_query(empty_history):
    result = asyncio.run(reformulate_query(
        query="What is the maximum operating temperature?",
        history=empty_history,
    ))
    assert result.type == "single"
    assert result.intent == "specification"


@pytest.mark.integration
def test_reference_resolution_from_history(history_with_setup_context):
    result = asyncio.run(reformulate_query(
        query="Tell me more about the second one",
        history=history_with_setup_context,
    ))
    assert result.type == "single"
    assert result.reformulated_query is not None
    lower = result.reformulated_query.lower()
    assert "web" in lower or "browser" in lower


@pytest.mark.integration
def test_comparison_query_decomposes(empty_history):
    result = asyncio.run(reformulate_query(
        query="Compare WPS setup with web browser setup",
        history=empty_history,
    ))
    assert result.type == "decomposed"
    assert 2 <= len(result.sub_queries) <= 4
    assert result.synthesis_instruction is not None


@pytest.mark.integration
def test_aggregation_query_decomposes(empty_history):
    result = asyncio.run(reformulate_query(
        query="Show me all warnings about safety",
        history=empty_history,
    ))
    assert result.type == "decomposed"
    assert len(result.sub_queries) >= 2


@pytest.mark.integration
def test_french_query_preserved(empty_history):
    result = asyncio.run(reformulate_query(
        query="Quelle est la tension d'alimentation maximale?",
        history=empty_history,
    ))
    assert result.type == "single"
    assert result.language == "fr"
    assert result.intent == "specification"


@pytest.mark.integration
def test_incomprehensible_query_asks_clarification(empty_history):
    result = asyncio.run(reformulate_query(
        query="help",
        history=empty_history,
    ))
    assert result.type == "clarification_needed"
    assert result.clarification_question is not None


@pytest.mark.integration
def test_topic_shift_does_not_carry_old_context(history_with_setup_context):
    result = asyncio.run(reformulate_query(
        query="What is the warranty period?",
        history=history_with_setup_context,
    ))
    assert result.type == "single"
    assert "warrant" in result.reformulated_query.lower()
    assert "wps" not in result.reformulated_query.lower()
    assert "tether" not in result.reformulated_query.lower()


@pytest.mark.integration
def test_single_topic_with_keywords_not_decomposed(empty_history):
    result = asyncio.run(reformulate_query(
        query="WPS button setup procedure",
        history=empty_history,
    ))
    assert result.type == "single"
    assert result.intent == "procedure"


@pytest.mark.integration
def test_max_decomposition_respected(empty_history):
    result = asyncio.run(reformulate_query(
        query="Tell me about installation, configuration, network setup, security, troubleshooting, and maintenance",
        history=empty_history,
    ))
    if result.type == "decomposed":
        assert len(result.sub_queries) <= 4
