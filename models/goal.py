from enum import StrEnum

from fastapi import Form
from pydantic import BaseModel


class UserRole(StrEnum):
    FOUNDER = "founder"
    RECRUITER = "recruiter"
    HIRING_MANAGER = "hiring_manager"
    OPERATIONS = "operations"


class PrimaryUseCase(StrEnum):
    CANDIDATE_SCREENING = "candidate_screening"
    TALENT_SOURCING = "talent_sourcing"
    JOB_DESCRIPTION_ANALYSIS = "job_description_analysis"
    PIPELINE_REPORTING = "pipeline_reporting"


class Priority(StrEnum):
    SPEED = "speed"
    QUALITY = "quality"
    BALANCED = "balanced"


class GoalInput(BaseModel):
    user_role: UserRole
    primary_use_case: PrimaryUseCase
    priority: Priority
    extra_context: str | None = None

    @classmethod
    def as_form(
        cls,
        user_role: UserRole = Form(...),
        primary_use_case: PrimaryUseCase = Form(...),
        priority: Priority = Form(...),
        extra_context: str | None = Form(default=None),
    ) -> "GoalInput":
        return cls(
            user_role=user_role,
            primary_use_case=primary_use_case,
            priority=priority,
            extra_context=extra_context,
        )
