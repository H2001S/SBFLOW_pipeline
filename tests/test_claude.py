import asyncio
from types import SimpleNamespace

import httpx
import pytest

import services.claude as claude_service
from models.document import DocumentStructureManifest, DocumentSummaryOutput
from models.extraction import (
    DetectedFormat,
    ExtractedPage,
    ExtractionQualityMetrics,
    ExtractionQualityResult,
    ExtractionResult,
)
from services.claude import (
    ANTHROPIC_VERSION,
    _ClaudeProviderRequestError,
    _build_request_payload,
    _build_structure_context,
    _extract_response_text,
    _raise_for_status_with_body,
    request_structured_output,
    resolve_provider_request,
    _resolve_structure_manifest,
)


def testresolve_provider_request_prefers_openrouter_when_key_is_present() -> None:
    settings = SimpleNamespace(
        llm_provider="openrouter",
        openrouter_api_key="or-key",
        openrouter_api_url="https://openrouter.ai/api/v1/messages",
        openrouter_summary_model="anthropic/claude-sonnet-4.5",
        openrouter_strategy_model="anthropic/claude-sonnet-4.5",
        anthropic_key="anthropic-key",
        anthropic_api_url="https://api.anthropic.com/v1/messages",
        anthropic_summary_model="claude-sonnet-4-5-20250929",
        anthropic_strategy_model="claude-sonnet-4-5-20250929",
    )

    request = resolve_provider_request(settings=settings, use_case="summary")

    assert request.api_url == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer or-key"
    assert request.model_name == "anthropic/claude-sonnet-4.5"
    assert request.protocol == "openrouter_chat"


def testresolve_provider_request_falls_back_to_anthropic() -> None:
    settings = SimpleNamespace(
        llm_provider="openrouter",
        openrouter_api_key="",
        openrouter_api_url="https://openrouter.ai/api/v1/messages",
        openrouter_summary_model="anthropic/claude-sonnet-4.5",
        openrouter_strategy_model="anthropic/claude-sonnet-4.5",
        anthropic_key="anthropic-key",
        anthropic_api_url="https://api.anthropic.com/v1/messages",
        anthropic_summary_model="claude-sonnet-4-5-20250929",
        anthropic_strategy_model="claude-sonnet-4-5-20250929",
    )

    request = resolve_provider_request(settings=settings, use_case="strategy")

    assert request.api_url == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == "anthropic-key"
    assert request.headers["anthropic-version"] == ANTHROPIC_VERSION
    assert request.model_name == "claude-sonnet-4-5-20250929"
    assert request.protocol == "anthropic_messages"


def testresolve_provider_request_requires_one_provider_key() -> None:
    settings = SimpleNamespace(
        llm_provider="openrouter",
        openrouter_api_key="",
        openrouter_api_url="https://openrouter.ai/api/v1/messages",
        openrouter_summary_model="anthropic/claude-sonnet-4.5",
        openrouter_strategy_model="anthropic/claude-sonnet-4.5",
        anthropic_key="",
        anthropic_api_url="https://api.anthropic.com/v1/messages",
        anthropic_summary_model="claude-sonnet-4-5-20250929",
        anthropic_strategy_model="claude-sonnet-4-5-20250929",
    )

    with pytest.raises(RuntimeError):
        resolve_provider_request(settings=settings, use_case="summary")


def test_build_structure_context_includes_all_manifest_blocks() -> None:
    manifest = DocumentStructureManifest.model_validate(
        {
            "parser": "mineru:pipeline",
            "detected_format": "pdf",
            "page_count": 2,
            "total_blocks": 3,
            "total_chars": 120,
            "heading_count": 1,
            "table_count": 1,
            "image_count": 0,
            "block_type_counts": {"title": 1, "paragraph": 1, "table": 1},
            "headings": [
                {"block_id": "p1-b0", "page_number": 1, "level": 1, "title": "Overview"}
            ],
            "pages": [
                {
                    "page_number": 1,
                    "block_count": 2,
                    "char_count": 80,
                    "has_tables": False,
                    "has_images": False,
                    "headings": ["Overview"],
                    "blocks": [
                        {
                            "block_id": "p1-b0",
                            "page_number": 1,
                            "block_index": 0,
                            "block_type": "title",
                            "structural_role": "heading",
                            "heading_level": 1,
                            "heading_path": ["Overview"],
                            "text_preview": "Overview",
                            "char_count": 8,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b1",
                            "page_number": 1,
                            "block_index": 1,
                            "block_type": "paragraph",
                            "structural_role": "paragraph",
                            "heading_level": None,
                            "heading_path": ["Overview"],
                            "text_preview": "System setup summary",
                            "char_count": 20,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                    ],
                },
                {
                    "page_number": 2,
                    "block_count": 1,
                    "char_count": 40,
                    "has_tables": True,
                    "has_images": False,
                    "headings": [],
                    "blocks": [
                        {
                            "block_id": "p2-b0",
                            "page_number": 2,
                            "block_index": 0,
                            "block_type": "table",
                            "structural_role": "table",
                            "heading_level": None,
                            "heading_path": ["Overview"],
                            "text_preview": "| A | B |",
                            "char_count": 9,
                            "has_table": True,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        }
                    ],
                },
            ],
        }
    )

    context = _build_structure_context(manifest)

    assert "Full document structure manifest:" in context
    assert "Block type counts: paragraph=1, table=1, title=1" in context
    assert "p1-b1 type=paragraph" in context
    assert "p2-b0 type=table" in context


def test_build_structure_context_compact_caps_heading_outline_and_uses_page_level_digest() -> None:
    manifest = DocumentStructureManifest.model_validate(
        {
            "parser": "mineru:pipeline",
            "detected_format": "pdf",
            "page_count": 1,
            "total_blocks": 90,
            "total_chars": 900,
            "heading_count": 85,
            "table_count": 1,
            "image_count": 1,
            "block_type_counts": {"title": 85, "paragraph": 3, "table": 1, "image": 1},
            "headings": [
                {"block_id": f"p1-b{i}", "page_number": 1, "level": 2, "title": f"Heading {i}"}
                for i in range(85)
            ],
            "pages": [
                {
                    "page_number": 1,
                    "block_count": 90,
                    "char_count": 900,
                    "has_tables": True,
                    "has_images": True,
                    "headings": [f"Heading {i}" for i in range(5)],
                    "blocks": [
                        {
                            "block_id": "p1-b0",
                            "page_number": 1,
                            "block_index": 0,
                            "block_type": "title",
                            "structural_role": "heading",
                            "semantic_role": "heading",
                            "heading_level": 2,
                            "heading_path": ["Heading 0"],
                            "text_preview": "Heading 0",
                            "char_count": 10,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b1",
                            "page_number": 1,
                            "block_index": 1,
                            "block_type": "paragraph",
                            "structural_role": "paragraph",
                            "semantic_role": "procedure_step",
                            "heading_level": None,
                            "heading_path": ["Heading 0"],
                            "text_preview": "Step one",
                            "char_count": 30,
                            "has_table": False,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b2",
                            "page_number": 1,
                            "block_index": 2,
                            "block_type": "table",
                            "structural_role": "table",
                            "semantic_role": "table",
                            "heading_level": None,
                            "heading_path": ["Heading 0"],
                            "text_preview": "| A | B |",
                            "char_count": 40,
                            "has_table": True,
                            "has_image": False,
                            "bbox": None,
                            "image_relative_path": None,
                        },
                        {
                            "block_id": "p1-b3",
                            "page_number": 1,
                            "block_index": 3,
                            "block_type": "image",
                            "structural_role": "image",
                            "semantic_role": "image",
                            "heading_level": None,
                            "heading_path": ["Heading 0"],
                            "text_preview": "Device photo",
                            "char_count": 0,
                            "has_table": False,
                            "has_image": True,
                            "bbox": None,
                            "image_relative_path": "images/p1.png",
                        },
                    ],
                }
            ],
        }
    )

    context = _build_structure_context(manifest, compact=True)

    assert "Compact document structure digest:" in context
    assert "... 5 additional headings omitted for compact mode" in context
    assert "[PAGE 1] blocks=90" in context
    assert "roles=heading=1, image=1, procedure_step=1, table=1" in context
    assert "block_types=image=1, paragraph=1, table=1, title=1" in context
    assert "p1-b1 type=paragraph" not in context


def test_build_request_payload_uses_openrouter_response_format() -> None:
    provider_request = SimpleNamespace(
        api_url="https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": "Bearer or-key"},
        model_name="anthropic/claude-sonnet-4.5",
        protocol="openrouter_chat",
    )

    payload = _build_request_payload(
        provider_request=provider_request,
        max_tokens=220,
        system_prompt="system prompt",
        user_prompt="user prompt",
        schema={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        output_name="DocumentSummaryOutput",
    )

    assert payload["messages"][0] == {"role": "system", "content": "system prompt"}
    assert payload["messages"][1] == {"role": "user", "content": "user prompt"}
    assert payload["provider"] == {"require_parameters": True}
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["name"] == "documentsummaryoutput"
    assert payload["response_format"]["json_schema"]["strict"] is True


def test_extract_response_text_handles_openrouter_chat_shape() -> None:
    provider_request = SimpleNamespace(protocol="openrouter_chat")

    text = _extract_response_text(
        payload={
            "choices": [
                {
                    "message": {
                        "content": '{"summary":"First sentence. Second sentence. Third sentence."}'
                    }
                }
            ]
        },
        provider_request=provider_request,
    )

    assert text == '{"summary":"First sentence. Second sentence. Third sentence."}'


def test_extract_response_text_raises_on_openrouter_error_payload() -> None:
    provider_request = SimpleNamespace(protocol="openrouter_chat")

    with pytest.raises(_ClaudeProviderRequestError) as exc_info:
        _extract_response_text(
            payload={
                "error": {
                    "code": 502,
                    "message": "Provider disconnected unexpectedly",
                    "metadata": {
                        "provider_name": "Anthropic",
                        "raw": '{"error":{"message":"upstream reset"}}',
                    },
                }
            },
            provider_request=provider_request,
        )

    assert "HTTP 502: Provider disconnected unexpectedly" in str(exc_info.value)
    assert "provider=Anthropic" in str(exc_info.value)


def test_resolve_structure_manifest_falls_back_to_page_level_structure() -> None:
    extraction = ExtractionResult(
        detected_format=DetectedFormat.PDF,
        mime_type="application/pdf",
        parser="mineru:pipeline",
        pages=[
            ExtractedPage(
                page_number=1,
                text="First page",
                markdown="# First page",
                char_count=10,
                has_tables=False,
                has_images=False,
            )
        ],
        structured_text="[[PAGE 1]]\n# First page",
        images=[],
        quality=ExtractionQualityResult(
            quality_score=100,
            metrics=ExtractionQualityMetrics(
                avg_chars_per_page=10.0,
                garbled_char_ratio=0.0,
                has_tables_detected=False,
                has_images_detected=False,
                table_integrity_score=1.0,
            ),
        ),
    )

    manifest = _resolve_structure_manifest(
        detected_format=DetectedFormat.PDF,
        extraction=extraction,
    )

    assert manifest.page_count == 1
    assert manifest.total_blocks == 1
    assert manifest.pages[0].blocks[0].block_type == "page_text"


def test_raise_for_status_with_body_includes_openrouter_provider_metadata() -> None:
    response = httpx.Response(
        400,
        json={
            "error": {
                "message": "Provider returned error",
                "metadata": {
                    "provider_name": "Anthropic",
                    "raw": '{"error":{"message":"Request contains an invalid argument."}}',
                },
            }
        },
        request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
    )

    with pytest.raises(_ClaudeProviderRequestError) as exc_info:
        asyncio.run(_raise_for_status_with_body(response))

    message = str(exc_info.value)
    assert "Claude provider request failed with HTTP 400: Provider returned error" in message
    assert "provider=Anthropic" in message
    assert "Request contains an invalid argument." in message


def testrequest_structured_output_retries_transient_openrouter_provider_error(monkeypatch) -> None:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    responses = [
        httpx.Response(
            400,
            json={
                "error": {
                    "message": "Provider returned error",
                    "metadata": {
                        "provider_name": "Anthropic",
                        "raw": '{"error":{"message":"temporary upstream failure"}}',
                    },
                }
            },
            request=request,
        ),
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"summary":"First sentence. Second sentence. Third sentence."}'
                        }
                    }
                ]
            },
            request=request,
        ),
    ]
    post_calls: list[dict[str, object]] = []
    sleep_calls: list[int] = []

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            self._responses = list(responses)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, url: str, *, headers: dict[str, str], json: dict[str, object]) -> httpx.Response:
            post_calls.append({"url": url, "headers": headers, "json": json})
            return self._responses.pop(0)

    async def fake_sleep(seconds: int) -> None:
        sleep_calls.append(seconds)

    monkeypatch.setattr(claude_service.httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(claude_service.asyncio, "sleep", fake_sleep)

    result = asyncio.run(
        request_structured_output(
            settings=SimpleNamespace(anthropic_timeout_seconds=30),
            provider_request=SimpleNamespace(
                api_url="https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": "Bearer or-key"},
                model_name="anthropic/claude-sonnet-4.5",
                protocol="openrouter_chat",
            ),
            max_tokens=220,
            system_prompt="system prompt",
            user_prompt="user prompt",
            schema={
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
            output_model=DocumentSummaryOutput,
        )
    )

    assert result.summary == "First sentence. Second sentence. Third sentence."
    assert len(post_calls) == 2
    assert sleep_calls == [1]


def testrequest_structured_output_retries_openrouter_embedded_error_payload(monkeypatch) -> None:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    responses = [
        httpx.Response(
            200,
            json={
                "error": {
                    "code": 502,
                    "message": "Provider disconnected unexpectedly",
                    "metadata": {
                        "provider_name": "Anthropic",
                        "raw": '{"error":{"message":"upstream reset"}}',
                    },
                }
            },
            request=request,
        ),
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"summary":"First sentence. Second sentence. Third sentence."}'
                        }
                    }
                ]
            },
            request=request,
        ),
    ]
    post_calls: list[dict[str, object]] = []
    sleep_calls: list[int] = []

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            self._responses = list(responses)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, url: str, *, headers: dict[str, str], json: dict[str, object]) -> httpx.Response:
            post_calls.append({"url": url, "headers": headers, "json": json})
            return self._responses.pop(0)

    async def fake_sleep(seconds: int) -> None:
        sleep_calls.append(seconds)

    monkeypatch.setattr(claude_service.httpx, "AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(claude_service.asyncio, "sleep", fake_sleep)

    result = asyncio.run(
        request_structured_output(
            settings=SimpleNamespace(anthropic_timeout_seconds=30),
            provider_request=SimpleNamespace(
                api_url="https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": "Bearer or-key"},
                model_name="anthropic/claude-sonnet-4.5",
                protocol="openrouter_chat",
            ),
            max_tokens=220,
            system_prompt="system prompt",
            user_prompt="user prompt",
            schema={
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
                "additionalProperties": False,
            },
            output_model=DocumentSummaryOutput,
        )
    )

    assert result.summary == "First sentence. Second sentence. Third sentence."
    assert len(post_calls) == 2
    assert sleep_calls == [1]
