"""Models for heading hierarchy reclassification."""

from pydantic import BaseModel, Field
from typing import Literal


class HeadingLevel(BaseModel):
    block_id: str
    level: Literal[1, 2, 3, 4, 5, 6]


class HierarchyOutput(BaseModel):
    headings: list[HeadingLevel]
