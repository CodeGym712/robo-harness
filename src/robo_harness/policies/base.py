"""Policy / Planner protocol returning a typed ToolCall + latency/token/model metadata."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ..contracts import ToolCall


@dataclass
class PlanResult:
    call: ToolCall
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_text: str = ""
    used_fallback: bool = False
    served_model: str = ""


class PlannerProtocol(Protocol):
    def select_tool(self, context: dict[str, Any], step_idx: int) -> PlanResult: ...
