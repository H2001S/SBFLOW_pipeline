from uuid import UUID

from pydantic import BaseModel


class CurrentUser(BaseModel):
    """Authenticated user context extracted from JWT + profiles table."""
    user_id: UUID
    client_id: UUID
    role: str
