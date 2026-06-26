import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from models.auth import CurrentUser
from models.conversation import ConversationNotFoundError
from models.retrieval import NoDocumentsError, QueryRequest, QueryResponse
from services.retriever.query_pipeline import process_query, process_query_streaming
from utils.auth import get_current_user, verify_copilot_access

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query_endpoint(
    request: QueryRequest,
    user: CurrentUser = Depends(get_current_user),
) -> QueryResponse:
    await verify_copilot_access(request.copilot_id, user.client_id)
    request.client_id = str(user.client_id)
    request.user_id = str(user.user_id)

    try:
        return await process_query(request)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NoDocumentsError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/query/stream")
async def query_stream_endpoint(
    request: QueryRequest,
    user: CurrentUser = Depends(get_current_user),
) -> StreamingResponse:
    await verify_copilot_access(request.copilot_id, user.client_id)
    request.client_id = str(user.client_id)
    request.user_id = str(user.user_id)

    async def event_generator():
        try:
            async for event in process_query_streaming(request):
                yield f"data: {json.dumps(event)}\n\n"
        except ConversationNotFoundError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
        except NoDocumentsError as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)[:200]})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
