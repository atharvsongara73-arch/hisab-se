"""Shared agent protocol, typed envelopes, and campaign brief context."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Generic, TypeVar

from app.core.constants import AgentStatus

T = TypeVar("T")


@dataclass(frozen=True)
class CampaignContext:
    """Immutable campaign brief snapshot passed into agents."""

    campaign_id: str
    name: str
    brief: str
    target_topics: tuple[str, ...]
    target_categories: tuple[str, ...]
    keywords: tuple[str, ...]
    objective: str
    budget_inr: int
    start_date: date
    duration_weeks: int

    @property
    def brief_document(self) -> str:
        """Combined text representation used for lexical/topic relevance matching."""
        topic_text = " ".join(t.replace("_", " ") for t in self.target_topics)
        cat_text = " ".join(c.replace("_", " ") for c in self.target_categories)
        kw_text = " ".join(self.keywords)
        return f"{self.name} {self.brief} {topic_text} {cat_text} {kw_text}".strip()


@dataclass
class AgentEnvelope(Generic[T]):
    """Standardized return wrapper enabling uniform validation and fault handling."""

    agent_name: str
    status: AgentStatus
    payload: T | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    latency_ms: int = 0


class BaseAgent(ABC):
    """Abstract interface for HISAB SE agents."""

    name: str = "base_agent"

    @abstractmethod
    def run(self, *args, **kwargs) -> AgentEnvelope:
        """Execute agent logic and return a typed AgentEnvelope."""

    @staticmethod
    def _elapsed_ms(start_perf: float) -> int:
        return max(0, int(round((time.perf_counter() - start_perf) * 1000.0)))
