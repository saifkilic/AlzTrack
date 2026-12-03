from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ReviewCreate(BaseModel):
    decision: Literal["agree", "disagree", "uncertain"]
    notes: str | None = Field(default=None, max_length=4000)
