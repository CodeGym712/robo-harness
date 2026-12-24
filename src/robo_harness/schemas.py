"""Day-1 Starter [1/4]: Core typed schemas for RoboHarness v2."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class RobotTelemetry:
    timestamp_ms: int
    eef_pos: tuple[float, float, float]
    gripper_width: float
    control_hz: float
    obs_age_ms: float
    estop: bool = False


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    step_idx: int


@dataclass(frozen=True)
class ArbiterDecision:
    allowed: bool
    status: Literal["allowed", "clamped", "blocked"]
    reason: str
    sanitized_args: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    ok: bool
    error_code: str | None
    message: str
    duration_ms: float
    telemetry: RobotTelemetry | None = None
    extra: dict[str, Any] = field(default_factory=dict)
