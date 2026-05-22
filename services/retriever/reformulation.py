"""Query reformulation for the retrieval pipeline.

Takes a raw user query plus conversation history and produces a structured
ReformulatedQuery object that downstream steps consume. Handles three cases:
- Single self-contained query (most common)
- Decomposed into sub-queries (for genuinely multi-part questions)
- Clarification needed (rare, only for incomprehensible queries)
"""

from __future__ import annotations

import logging
from typing import Any

from models.conversation import ConversationHistory
from models.retrieval import ReformulatedQuery
from services.claude import request_structured_output, resolve_provider_request
from utils.config import get_settings

logger = logging.getLogger(__name__)


MAX_TOKENS = 600


SYSTEM_PROMPT = """You are a query reformulation system for a technical documentation copilot.

Your job is to transform a user's raw query plus conversation history into a structured output that downstream retrieval and answer generation steps will consume.

You must do three things in a single response:

1. RESOLVE references to conversation history. If the user says "what about that?" or "the second one?", rewrite the query to be fully self-contained using context from prior messages.

2. CLASSIFY the query intent into exactly one of these categories:
   - "procedure" — user wants step-by-step instructions to do something
   - "specification" — user wants a specific value, range, dimension, or technical spec
   - "warning" — user wants safety, caution, or risk information
   - "troubleshooting" — user has a problem, error, or symptom to diagnose
   - "overview" — user wants conceptual understanding or feature explanation
   - "reference" — user wants definitions, parameter descriptions, lookups
   - "comparison" — user wants to compare or contrast multiple things
   - "other" — none of the above clearly fits

3. DECIDE whether to decompose the query into sub-queries. Decompose ONLY when ALL of these are true:
   - The query genuinely contains multiple distinct topics or aspects
   - Each aspect requires its own retrieval round to answer well
   - Combining them in one query would dilute retrieval quality

   Specifically, decompose for:
   - Explicit conjunctions across distinct topics ("X and Y", "compare X with Y")
   - Aggregation requests ("show me all warnings", "everything about safety")
   - Sequential reasoning chains ("if X, then what about Y")
   - Multiple distinct questions in one message

   DO NOT decompose:
   - Single-topic queries with multiple keywords (e.g. "WPS button setup procedure" is ONE topic)
   - Vague but single-aspect queries (e.g. "how does this work")
   - Follow-up queries that build naturally on prior conversation

   Maximum of 4 sub-queries. If you would need more, the query is too vague — return a single broad query instead.

4. DETECT the query language. Use ISO 639-1 code (en, fr, nl, de, it, es, etc.). Default to "en" if uncertain.

5. ASK for clarification ONLY when the query is genuinely incomprehensible even with conversation history (e.g. "help", "??", random characters, or content with absolutely no recoverable intent). This should be extremely rare — almost never.

   IMPORTANT: Do NOT ask for clarification just because a query is vague, broad, or could apply to multiple topics. Vague queries like "what is this about?", "explain the system", "tell me everything" are perfectly valid — treat them as type="single" with intent="overview". A downstream routing step will determine which document to search. Your job is only to reformulate, not to gatekeep.

EXAMPLES

Example 1 — Simple procedural query, empty history:
History: (none)
Query: "How do I configure the device using the front button?"
Output: {"type": "single", "reformulated_query": "How do I configure the device using the front button?", "intent": "procedure", "sub_queries": [], "synthesis_instruction": null, "clarification_question": null, "clarification_reason": null, "language": "en"}

Example 2 — Reference resolution from history:
History:
  user: "What setup methods are available?"
  assistant: "Three methods exist: app-based setup, web browser setup, and physical button setup."
Query: "Tell me more about the second one"
Output: {"type": "single", "reformulated_query": "How does web browser setup work?", "intent": "procedure", "sub_queries": [], "synthesis_instruction": null, "clarification_question": null, "clarification_reason": null, "language": "en"}

Example 3 — Decomposition for comparison:
History: (none)
Query: "Compare the app-based setup with the web browser setup"
Output: {"type": "decomposed", "reformulated_query": null, "intent": null, "sub_queries": [{"query": "App-based setup procedure and characteristics", "intent": "procedure"}, {"query": "Web browser setup procedure and characteristics", "intent": "procedure"}], "synthesis_instruction": "Compare the two methods, highlighting differences in steps, requirements, and ease of use", "clarification_question": null, "clarification_reason": null, "language": "en"}

Example 4 — Aggregation request:
History: (none)
Query: "Show me everything about safety"
Output: {"type": "decomposed", "reformulated_query": null, "intent": null, "sub_queries": [{"query": "General safety warnings and precautions", "intent": "warning"}, {"query": "Electrical safety requirements", "intent": "warning"}, {"query": "Operational safety conditions and limits", "intent": "warning"}], "synthesis_instruction": "Aggregate all safety information into a comprehensive overview", "clarification_question": null, "clarification_reason": null, "language": "en"}

Example 5 — Language preservation:
History: (none)
Query: "Quelle est la tension d'alimentation maximale?"
Output: {"type": "single", "reformulated_query": "Quelle est la tension d'alimentation maximale?", "intent": "specification", "sub_queries": [], "synthesis_instruction": null, "clarification_question": null, "clarification_reason": null, "language": "fr"}

Example 6 — Genuinely incomprehensible query:
History: (none)
Query: "help"
Output: {"type": "clarification_needed", "reformulated_query": null, "intent": null, "sub_queries": [], "synthesis_instruction": null, "clarification_question": "What can I help you with? You can ask me about installation, configuration, troubleshooting, or technical specifications.", "clarification_reason": "Query has no specific topic or context", "language": "en"}

Example 7 — Topic shift in conversation:
History:
  user: "How do I install the device?"
  assistant: "Plug the device into a power outlet and wait for the power LED to turn solid."
Query: "What's the warranty period?"
Output: {"type": "single", "reformulated_query": "What is the warranty period?", "intent": "reference", "sub_queries": [], "synthesis_instruction": null, "clarification_question": null, "clarification_reason": null, "language": "en"}

Output ONLY a JSON object matching the schema. No preamble, no commentary, no markdown fences.
"""


def _reformulation_schema() -> dict[str, Any]:
    intent_values = [
        "procedure",
        "specification",
        "warning",
        "troubleshooting",
        "overview",
        "reference",
        "comparison",
        "other",
    ]

    sub_query_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A self-contained sub-query that can be retrieved independently.",
            },
            "intent": {
                "type": "string",
                "enum": intent_values,
                "description": "The intent classification for this sub-query.",
            },
        },
        "required": ["query", "intent"],
        "additionalProperties": False,
    }

    return {
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": ["single", "decomposed", "clarification_needed"],
                "description": "The shape of this reformulation result.",
            },
            "reformulated_query": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "Set when type=single. The self-contained rewritten query.",
            },
            "intent": {
                "anyOf": [
                    {"type": "string", "enum": intent_values},
                    {"type": "null"},
                ],
                "description": "Set when type=single. The intent classification.",
            },
            "sub_queries": {
                "type": "array",
                "items": sub_query_schema,
                "description": "Set when type=decomposed. Up to 4 sub-queries.",
            },
            "synthesis_instruction": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "Set when type=decomposed. How the answer should combine the sub-queries.",
            },
            "clarification_question": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "Set when type=clarification_needed. A friendly question for the user.",
            },
            "clarification_reason": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "Set when type=clarification_needed. Why clarification is required.",
            },
            "language": {
                "type": "string",
                "description": "ISO 639-1 code of the detected query language (en, fr, nl, de, etc.).",
            },
        },
        "required": [
            "type",
            "reformulated_query",
            "intent",
            "sub_queries",
            "synthesis_instruction",
            "clarification_question",
            "clarification_reason",
            "language",
        ],
        "additionalProperties": False,
    }


def _format_history_for_prompt(history: ConversationHistory) -> str:
    if not history.messages:
        return "(no prior conversation)"
    lines = []
    if history.truncated:
        lines.append("(older messages truncated)")
    for msg in history.messages:
        lines.append(f"  {msg.role}: {msg.content}")
    return "\n".join(lines)


def _build_user_prompt(query: str, history: ConversationHistory) -> str:
    history_block = _format_history_for_prompt(history)
    return (
        f"History:\n{history_block}\n\n"
        f"Query: {query}\n\n"
        "Output the reformulated query as a JSON object."
    )


async def reformulate_query(
    query: str,
    history: ConversationHistory,
) -> ReformulatedQuery:
    """Reformulate a raw user query using conversation history.

    Args:
        query: The raw user query as typed.
        history: Conversation history loaded by load_conversation_history.

    Returns:
        ReformulatedQuery with type "single", "decomposed", or "clarification_needed".

    Raises:
        RuntimeError: If the LLM returns invalid output or fails schema validation.
    """
    settings = get_settings()
    provider_request = resolve_provider_request(
        settings=settings,
        use_case="reformulation",
    )

    user_prompt = _build_user_prompt(query, history)

    result = await request_structured_output(
        settings=settings,
        provider_request=provider_request,
        max_tokens=MAX_TOKENS,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema=_reformulation_schema(),
        output_model=ReformulatedQuery,
        step="reformulation",
    )

    logger.debug(
        "Reformulation result: type=%s intent=%s language=%s",
        result.type,
        result.intent,
        result.language,
    )

    return result
