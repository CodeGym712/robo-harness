"""Planner protocol and structured PlanResult."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..contracts import ToolCall


@dataclass(frozen=True)
class PlanResult:
    call: ToolCall
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    raw_text: str = ""
    used_fallback: bool = False


class PlannerProtocol(Protocol):
    def select_tool(self, context: dict[str, Any], step_idx: int) -> PlanResult: ...
