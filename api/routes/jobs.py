import asyncio
import hashlib
import json
import logging
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from models.auth import CurrentUser
from models.goal import GoalInput
from models.job import IngestResponse, JobProgressPayload
from services.documents import compute_unique_display_name, find_duplicate_document
from services.jobs import create_job, fetch_job, process_job, stream_job_progress
from utils.auth import get_current_user, verify_copilot_access

logger = logging.getLogger(__name__)

router = APIRouter(tags=["jobs"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    background_tasks: BackgroundTasks,
    user: CurrentUser = Depends(get_current_user),
    file: UploadFile = File(...),
    goal_input: Annotated[GoalInput, Depends(GoalInput.as_form)] = ...,
    copilot_id: str | None = Form(default=None),
) -> IngestResponse:
    client_id = str(user.client_id)

    try:
        # Verify copilot belongs to user's client
        if copilot_id:
            await verify_copilot_access(copilot_id, user.client_id)

        file_bytes = await file.read()
        await file.seek(0)
        file_name = file.filename or "upload.bin"

        # Compute content hash for duplicate detection
        content_hash = hashlib.sha256(file_bytes).hexdigest()

        # Check for duplicate document within client+copilot scope
        duplicate = await find_duplicate_document(
            content_hash=content_hash,
            client_id=client_id,
            copilot_id=copilot_id,
        )
        if duplicate:
            dup_name = duplicate.get("name") or duplicate.get("file_path", "unknown")
            logger.warning(
                "Duplicate document detected: content_hash=%s matches document_id=%s (%s)",
                content_hash[:12],
                duplicate.get("document_id"),
                dup_name,
            )

        # Compute unique display name
        display_name = await compute_unique_display_name(
            filename=file_name,
            client_id=client_id,
            copilot_id=copilot_id,
        )

        job = await create_job(
            file_name=file_name,
            file_bytes=file_bytes,
            content_type=file.content_type,
            client_id=client_id,
            copilot_id=copilot_id,
            goal_input=goal_input,
        )
        background_tasks.add_task(
            process_job,
            job_id=job["job_id"],
            file_name=file_name,
            file_bytes=file_bytes,
            goal_input=goal_input,
            client_id=client_id,
            copilot_id=copilot_id,
            file_path=job["file_path"],
            display_name=display_name,
            content_hash=content_hash,
        )
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - network/service failure
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(job_id=job["job_id"], status=job["status"])


@router.get("/job/{job_id}/progress")
async def job_progress(job_id: str) -> StreamingResponse:
    try:
        initial_job = await fetch_job(job_id)
    except Exception as exc:  # pragma: no cover - network/service failure
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if initial_job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_stream():
        last_relevance_decision: str | None = None
        initial_payload = _serialize_job_payload(initial_job)
        for event_name in _event_names_for_payload(
            initial_payload,
            previous_relevance_decision=last_relevance_decision,
        ):
            if event_name.startswith("relevance_"):
                last_relevance_decision = initial_payload.get("relevance_decision")
            yield _encode_sse_event(event_name, initial_payload)
        if initial_payload["status"] in {"completed", "failed"}:
            return

        async for payload in stream_job_progress(job_id):
            serialized_payload = _serialize_job_payload(payload)
            for event_name in _event_names_for_payload(
                serialized_payload,
                previous_relevance_decision=last_relevance_decision,
            ):
                if event_name.startswith("relevance_"):
                    last_relevance_decision = serialized_payload.get("relevance_decision")
                yield _encode_sse_event(event_name, serialized_payload)
            if payload["status"] in {"completed", "failed"}:
                break
            await asyncio.sleep(0)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


def _serialize_job_payload(payload: dict) -> dict:
    return JobProgressPayload.model_validate(payload).model_dump(mode="json")


def _event_names_for_payload(
    payload: dict,
    *,
    previous_relevance_decision: str | None,
) -> list[str]:
    names = ["progress"]
    current_relevance_decision = payload.get("relevance_decision")
    if (
        isinstance(current_relevance_decision, str)
        and current_relevance_decision
        and current_relevance_decision != previous_relevance_decision
    ):
        names.append(f"relevance_{current_relevance_decision}")
    return names


def _encode_sse_event(event_name: str, payload: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"
