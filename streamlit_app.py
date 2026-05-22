"""Streamlit testing UI for the retrieval pipeline.

Run with: streamlit run streamlit_app.py

Set environment variables:
- API_BASE_URL (default: http://localhost:8000)
- TEST_CLIENT_ID
- TEST_COPILOT_ID
"""

import os

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
TEST_CLIENT_ID = os.getenv("TEST_CLIENT_ID", "")
TEST_COPILOT_ID = os.getenv("TEST_COPILOT_ID", "")


st.set_page_config(page_title="Cluebox Copilot Test UI", layout="wide")
st.title("Cluebox Copilot — Test UI")


# ============================================================
# Sidebar: configuration
# ============================================================

with st.sidebar:
    st.subheader("Configuration")
    client_id = st.text_input("Client ID", value=TEST_CLIENT_ID)
    copilot_id = st.text_input("Copilot ID", value=TEST_COPILOT_ID)
    api_url = st.text_input("API base URL", value=API_BASE_URL)
    st.divider()
    if st.button("Start new conversation"):
        st.session_state.pop("conversation_id", None)
        st.session_state.pop("messages", None)
        st.session_state.pop("pending_picker", None)
        st.rerun()


# ============================================================
# Conversation lifecycle
# ============================================================

def ensure_conversation() -> str:
    if "conversation_id" not in st.session_state:
        try:
            response = httpx.post(
                f"{api_url}/conversations",
                json={"client_id": client_id, "copilot_id": copilot_id},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            st.session_state["conversation_id"] = data["conversation_id"]
            st.session_state["messages"] = []
        except Exception as exc:
            st.error(f"Failed to create conversation: {exc}")
            st.stop()
    return st.session_state["conversation_id"]


def send_query(query_text: str, document_ids: list[str] | None = None) -> dict | None:
    conversation_id = ensure_conversation()
    payload = {
        "query": query_text,
        "conversation_id": conversation_id,
        "client_id": client_id,
        "copilot_id": copilot_id,
    }
    if document_ids:
        payload["document_ids"] = document_ids

    try:
        response = httpx.post(f"{api_url}/query", json=payload, timeout=120)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        st.error(f"API error {exc.response.status_code}: {exc.response.text}")
    except Exception as exc:
        st.error(f"Query failed: {exc}")
    return None


def _handle_query_response(result: dict, query_text: str) -> None:
    # Append user message
    st.session_state["messages"].append({
        "role": "user",
        "content": query_text,
    })

    # If picker needed, stash for next render
    if result.get("needs_picker"):
        st.session_state["pending_picker"] = {
            "candidates": result.get("picker_candidates", []),
            "original_query": query_text,
        }
        st.session_state["messages"].append({
            "role": "assistant",
            "content": result["answer"],
            "confidence": result.get("confidence"),
            "citations": [],
            "reformulated_query": result.get("reformulated_query"),
            "query_intent": result.get("query_intent"),
            "sub_queries": result.get("sub_queries"),
            "latency_ms": result.get("latency_ms"),
        })
    else:
        st.session_state["messages"].append({
            "role": "assistant",
            "content": result["answer"],
            "confidence": result.get("confidence"),
            "citations": result.get("citations", []),
            "reformulated_query": result.get("reformulated_query"),
            "query_intent": result.get("query_intent"),
            "sub_queries": result.get("sub_queries"),
            "latency_ms": result.get("latency_ms"),
        })


# ============================================================
# Conversation display
# ============================================================

if "messages" not in st.session_state:
    st.session_state["messages"] = []

if not client_id or not copilot_id:
    st.warning("Set Client ID and Copilot ID in the sidebar to begin.")
    st.stop()

st.caption(f"Conversation: {st.session_state.get('conversation_id', '(not yet created)')}")

# Render conversation history
for msg in st.session_state["messages"]:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(msg["content"])

            # Confidence badge
            confidence = msg.get("confidence", "none")
            if confidence and confidence != "none":
                badge_color = {"high": "green", "medium": "orange", "low": "red"}.get(confidence, "gray")
                st.caption(f"Confidence: :{badge_color}[{confidence}]")

            # Citations
            if msg.get("citations"):
                with st.expander(f"Citations ({len(msg['citations'])})"):
                    for i, cit in enumerate(msg["citations"], 1):
                        section_str = f" — {cit['section']}" if cit.get("section") else ""
                        st.markdown(
                            f"**[{i}]** {cit['document_name']}, "
                            f"page {cit['page']}{section_str}"
                        )

            # Debug info
            with st.expander("Debug"):
                st.write(f"**Reformulated query:** {msg.get('reformulated_query')}")
                st.write(f"**Query intent:** {msg.get('query_intent')}")
                if msg.get("sub_queries"):
                    st.write(f"**Sub-queries:** {msg['sub_queries']}")
                st.write(f"**Latency:** {msg.get('latency_ms')} ms")


# ============================================================
# Picker UI (when needs_picker=True)
# ============================================================

if "pending_picker" in st.session_state:
    picker_data = st.session_state["pending_picker"]
    st.info("Please pick which document(s) to search:")

    selected: list[str] = []
    for cand in picker_data["candidates"]:
        col1, col2 = st.columns([1, 10])
        with col1:
            checked = st.checkbox("", key=f"picker_{cand['document_id']}")
        with col2:
            st.markdown(f"**{cand['name']}** — {cand['short_description']}")
        if checked:
            selected.append(cand["document_id"])

    if st.button("Search selected documents") and selected:
        original_query = picker_data["original_query"]
        st.session_state.pop("pending_picker", None)
        with st.spinner("Searching..."):
            result = send_query(original_query, document_ids=selected)
        if result:
            _handle_query_response(result, original_query)
        st.rerun()


# ============================================================
# Query input
# ============================================================

query_input = st.chat_input("Ask a question about your documents...")

if query_input and "pending_picker" not in st.session_state:
    with st.spinner("Searching..."):
        result = send_query(query_input)
    if result:
        _handle_query_response(result, query_input)
    st.rerun()
