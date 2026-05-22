import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)

from api.routes.conversations import router as conversations_router
from api.routes.jobs import router as jobs_router
from api.routes.query import router as query_router
from utils.qdrant import ensure_documents_collection


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_documents_collection()
    yield


app = FastAPI(
    title="Intel Copilot API",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(jobs_router)
app.include_router(conversations_router)
app.include_router(query_router)


@app.get("/health", tags=["system"])
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}

