from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from models.document import RelevanceDecision
from models.extraction import DetectedFormat, ExtractionResult
from models.goal import GoalInput


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class IngestResponse(BaseModel):
    job_id: str
    status: str


class JobProgressPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_id: str
    client_id: str | None = None
    copilot_id: str | None = None
    goal_input: GoalInput | None = None
    goal: str | None = None
    detected_format: DetectedFormat | None = None
    file_path: str | None = None
    document_id: str | None = None
    extraction_result: ExtractionResult | None = None
    warnings: list[str] | None = None
    status: JobStatus
    progress: int
    quality_score: float | None = None
    relevance_score: float | None = None
    relevance_decision: RelevanceDecision | None = None
    attempt: int
    error_message: str | None = None
    created_at: datetime | None = None
    completed_at: datetime | None = None
