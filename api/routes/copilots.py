from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from models.auth import CurrentUser
from utils.auth import get_current_user, verify_copilot_access
from utils.config import get_settings
from utils.qdrant import copilot_collection_name, ensure_collection
from utils.supabase import get_supabase_client

router = APIRouter(tags=["copilots"])


class CopilotOut(BaseModel):
    copilot_id: UUID
    name: str
    created_at: str
    docs_count: int = 0


class ListCopilotsResponse(BaseModel):
    copilots: list[CopilotOut] = Field(default_factory=list)


class DocumentOut(BaseModel):
    document_id: UUID
    name: str | None = None
    detected_format: str | None = None
    page_count: int = 0
    relevance_score: float | None = None
    relevance_decision: str | None = None
    short_description: str | None = None
    created_at: str


class ListDocumentsResponse(BaseModel):
    documents: list[DocumentOut] = Field(default_factory=list)


class CreateCopilotRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)


class CreateCopilotResponse(BaseModel):
    copilot_id: str
    name: str
    created_at: str


@router.post("/copilots", response_model=CreateCopilotResponse, status_code=201)
async def create_copilot(
    body: CreateCopilotRequest,
    user: CurrentUser = Depends(get_current_user),
) -> CreateCopilotResponse:
    sb = get_supabase_client()
    result = (
        sb.table("copilots")
        .insert({"client_id": str(user.client_id), "name": body.name})
        .execute()
    )
    if not result.data:
        raise HTTPException(status_code=500, detail="Failed to create copilot")
    row = result.data[0]
    ensure_collection(copilot_collection_name(row["copilot_id"]))
    return CreateCopilotResponse(
        copilot_id=row["copilot_id"],
        name=row["name"],
        created_at=row["created_at"],
    )


@router.get("/copilots", response_model=ListCopilotsResponse)
async def list_copilots(
    user: CurrentUser = Depends(get_current_user),
) -> ListCopilotsResponse:
    sb = get_supabase_client()
    result = (
        sb.table("copilots")
        .select("copilot_id, name, created_at")
        .eq("client_id", str(user.client_id))
        .execute()
    )

    if not result.data:
        return ListCopilotsResponse(copilots=[])

    # Count documents per copilot
    copilot_ids = [row["copilot_id"] for row in result.data]
    docs_result = (
        sb.table("documents")
        .select("copilot_id")
        .eq("client_id", str(user.client_id))
        .in_("copilot_id", copilot_ids)
        .execute()
    )
    doc_counts: dict[str, int] = {}
    for doc in docs_result.data or []:
        cid = doc["copilot_id"]
        doc_counts[cid] = doc_counts.get(cid, 0) + 1

    return ListCopilotsResponse(
        copilots=[
            CopilotOut(
                copilot_id=UUID(row["copilot_id"]),
                name=row["name"],
                created_at=row["created_at"],
                docs_count=doc_counts.get(row["copilot_id"], 0),
            )
            for row in result.data
        ],
    )


@router.get("/copilots/{copilot_id}/documents", response_model=ListDocumentsResponse)
async def list_documents(
    copilot_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> ListDocumentsResponse:
    await verify_copilot_access(copilot_id, user.client_id)

    sb = get_supabase_client()
    result = (
        sb.table("documents")
        .select(
            "document_id, name, detected_format, page_count, "
            "relevance_score, relevance_decision, short_description, created_at"
        )
        .eq("client_id", str(user.client_id))
        .eq("copilot_id", copilot_id)
        .order("created_at", desc=True)
        .execute()
    )

    return ListDocumentsResponse(
        documents=[
            DocumentOut(
                document_id=UUID(row["document_id"]),
                name=row.get("name"),
                detected_format=row.get("detected_format"),
                page_count=row.get("page_count", 0),
                relevance_score=row.get("relevance_score"),
                relevance_decision=row.get("relevance_decision"),
                short_description=row.get("short_description"),
                created_at=row["created_at"],
            )
            for row in (result.data or [])
        ],
    )


class ChunkImageOut(BaseModel):
    path: str
    url: str
    description: str | None = None


class ChunkDetailOut(BaseModel):
    chunk_id: str
    text: str
    contextual_prefix: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    heading_path: list[str] | None = None
    has_images: bool = False
    has_tables: bool = False
    has_procedure: bool = False
    has_warning: bool = False
    has_specification: bool = False
    primary_intent: str | None = None
    image_urls: list[ChunkImageOut] = Field(default_factory=list)


@router.get("/chunks/{chunk_id}", response_model=ChunkDetailOut)
async def get_chunk_detail(
    chunk_id: str,
    user: CurrentUser = Depends(get_current_user),
) -> ChunkDetailOut:
    sb = get_supabase_client()
    settings = get_settings()

    result = (
        sb.table("chunks")
        .select(
            "chunk_id, text, contextual_prefix, page_start, page_end, "
            "heading_path, has_images, has_tables, has_procedure, has_warning, "
            "has_specification, primary_intent, image_storage_paths, "
            "image_descriptions, document_id"
        )
        .eq("chunk_id", chunk_id)
        .execute()
    )
    if not result.data:
        raise HTTPException(status_code=404, detail="Chunk not found")

    chunk = result.data[0]

    # Verify the chunk belongs to the user's client via documents table
    doc_result = (
        sb.table("documents")
        .select("client_id")
        .eq("document_id", chunk["document_id"])
        .eq("client_id", str(user.client_id))
        .execute()
    )
    if not doc_result.data:
        raise HTTPException(status_code=404, detail="Chunk not found")

    # Generate signed URLs for images
    image_urls: list[ChunkImageOut] = []
    storage_paths: list[str] = chunk.get("image_storage_paths") or []
    # image_descriptions is stored as dict {storage_path: description}
    descs_raw = chunk.get("image_descriptions") or {}
    descriptions: dict[str, str] = descs_raw if isinstance(descs_raw, dict) else {}

    if storage_paths:
        bucket = sb.storage.from_(settings.supabase_storage_bucket)
        try:
            signed_list = bucket.create_signed_urls(
                paths=storage_paths,
                expires_in=settings.supabase_signed_url_ttl,
            )
            for i, signed in enumerate(signed_list):
                url = signed.get("signedURL") or signed.get("signedUrl") or ""
                if signed.get("error") or not url:
                    continue
                image_urls.append(ChunkImageOut(
                    path=storage_paths[i],
                    url=url,
                    description=descriptions.get(storage_paths[i]),
                ))
        except Exception:
            pass

    return ChunkDetailOut(
        chunk_id=chunk["chunk_id"],
        text=chunk.get("text", ""),
        contextual_prefix=chunk.get("contextual_prefix"),
        page_start=chunk.get("page_start"),
        page_end=chunk.get("page_end"),
        heading_path=chunk.get("heading_path"),
        has_images=chunk.get("has_images", False),
        has_tables=chunk.get("has_tables", False),
        has_procedure=chunk.get("has_procedure", False),
        has_warning=chunk.get("has_warning", False),
        has_specification=chunk.get("has_specification", False),
        primary_intent=chunk.get("primary_intent"),
        image_urls=image_urls,
    )
