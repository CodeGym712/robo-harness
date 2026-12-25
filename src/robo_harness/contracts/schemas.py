"""Immutable core data contracts (inspired by X-Harness contracts & Agent-Lightning spans)."""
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
    holding_estimate: bool = False


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    permission: Literal["READ_ONLY", "MOTION", "SAFETY"]
    input_schema: dict[str, Any]
    timeout_s: float = 10.0
    idempotent: bool = False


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


@dataclass(frozen=True)
class DiagnosticEvent:
    fault_type: str
    severity: Literal["info", "warn", "critical"]
    recommended_recovery: Literal["none", "hold", "retract", "home"]
    detail: str


@dataclass(frozen=True)
class TraceSpan:
    episode_id: str
    turn: int
    timestamp_ms: int
    tool_name: str
    arguments: dict[str, Any]
    arbiter_status: str
    arbiter_reason: str
    exec_ok: bool
    fault_type: str
    message: str
    llm_latency_ms: float
    exec_latency_ms: float
    obs_age_ms: float
    control_hz: float
    eef_pos: tuple[float, float, float]


@dataclass
class EpisodeOutcome:
    episode_id: str
    task_name: str
    seed: int
    physical_success: bool
    failure_class: str
    turns: int
    recoveries: int
    clamped_calls: int
    blocked_calls: int
    prompt_tokens: int
    completion_tokens: int
    llm_latencies_ms: list[float] = field(default_factory=list)
    max_obs_age_ms: float = 0.0
    min_control_hz: float = 50.0
