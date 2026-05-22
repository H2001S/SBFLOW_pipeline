"""Tests for the query orchestrator helpers."""

from __future__ import annotations

from models.retrieval import (
    ReformulatedQuery,
    SubQuery,
)
from services.retriever.query_pipeline import (
    _intent_string,
    _reformulated_query_string,
    _sub_queries_strings,
)


def test_reformulated_query_string_single():
    r = ReformulatedQuery(
        type="single",
        reformulated_query="How do I configure WPS?",
        intent="procedure",
        language="en",
    )
    assert _reformulated_query_string(r) == "How do I configure WPS?"


def test_reformulated_query_string_decomposed():
    r = ReformulatedQuery(
        type="decomposed",
        sub_queries=[
            SubQuery(query="WPS setup", intent="procedure"),
            SubQuery(query="Web setup", intent="procedure"),
        ],
        synthesis_instruction="Compare the two methods",
        language="en",
    )
    result = _reformulated_query_string(r)
    assert "WPS setup" in result
    assert "Web setup" in result


def test_intent_string_single():
    r = ReformulatedQuery(
        type="single",
        reformulated_query="x",
        intent="warning",
        language="en",
    )
    assert _intent_string(r) == "warning"


def test_intent_string_decomposed():
    r = ReformulatedQuery(
        type="decomposed",
        sub_queries=[
            SubQuery(query="a", intent="procedure"),
            SubQuery(query="b", intent="warning"),
        ],
        synthesis_instruction="Combine them",
        language="en",
    )
    assert _intent_string(r) == "procedure,warning"


def test_sub_queries_strings_single_returns_none():
    r = ReformulatedQuery(
        type="single",
        reformulated_query="x",
        intent="procedure",
        language="en",
    )
    assert _sub_queries_strings(r) is None


def test_sub_queries_strings_decomposed():
    r = ReformulatedQuery(
        type="decomposed",
        sub_queries=[
            SubQuery(query="a", intent="procedure"),
            SubQuery(query="b", intent="procedure"),
        ],
        synthesis_instruction="Combine",
        language="en",
    )
    assert _sub_queries_strings(r) == ["a", "b"]
