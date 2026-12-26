"""Common Pydantic schemas: error envelope, pagination, and agent status entries."""

from typing import Any

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str = Field(..., examples=["CAMPAIGN_NOT_FOUND"])
    message: str = Field(..., examples=["Campaign '8f2e...' was not found."])
    details: Any | None = None
    request_id: str | None = Field(default=None, examples=["req_9c4a1d2b3e5f"])


class ErrorResponse(BaseModel):
    error: ErrorDetail


class PaginationMeta(BaseModel):
    total: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    offset: int = Field(..., ge=0)
    has_more: bool


class AgentStatusEntry(BaseModel):
    status: str = Field(..., examples=["ok"])
    latency_ms: int = Field(..., ge=0)
    warnings: list[str] = Field(default_factory=list)
