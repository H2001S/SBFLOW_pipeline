import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)

from api.routes.conversations import router as conversations_router
from api.routes.copilots import router as copilots_router
from api.routes.jobs import router as jobs_router
from api.routes.query import router as query_router
import os


@asynccontextmanager
async def lifespan(_: FastAPI):
    from services.embedding import _get_sparse_model
    from utils.config import get_settings

    settings = get_settings()
    if settings.embedding_enabled:
        logging.info("Pre-loading sparse embedding model at startup...")
        await _get_sparse_model()
        logging.info("Sparse embedding model ready")
    yield


app = FastAPI(
    title="Intel Copilot API",
    version="0.1.0",
    lifespan=lifespan,
)
_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(jobs_router)
app.include_router(copilots_router)
app.include_router(conversations_router)
app.include_router(query_router)


@app.get("/health", tags=["system"])
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}

