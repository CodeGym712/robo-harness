"""Standard ToolSpec registry and RobotAdapter runtime contract."""
from __future__ import annotations

from typing import Any, Protocol

from .schemas import RobotTelemetry, ToolResult, ToolSpec


STANDARD_TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="get_telemetry",
        description="Read latest robot end-effector pose, gripper width, control frequency, and watchdog age.",
        permission="READ_ONLY",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        idempotent=True,
    ),
    ToolSpec(
        name="inspect_scene",
        description="Query perception summary (detected object position, target zone, obstacle flags; strictly zero success oracle).",
        permission="READ_ONLY",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        idempotent=True,
    ),
    ToolSpec(
        name="run_skill",
        description="Execute a bounded manipulation primitive (`pick`, `place`, `move`) under safety arbitration.",
        permission="MOTION",
        input_schema={
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "enum": ["pick", "place", "move"]},
                "target_pose": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "speed_scale": {"type": "number", "minimum": 0.15, "maximum": 1.0},
                "timeout_s": {"type": "number", "minimum": 0.5, "maximum": 30.0},
            },
            "required": ["skill_name"],
            "additionalProperties": False,
        },
        timeout_s=15.0,
        idempotent=False,
    ),
    ToolSpec(
        name="safe_recover",
        description="Execute forward-only physical safety recovery (`hold`, `retract`, or `home`).",
        permission="SAFETY",
        input_schema={
            "type": "object",
            "properties": {"mode": {"type": "string", "enum": ["hold", "retract", "home"]}},
            "required": ["mode"],
            "additionalProperties": False,
        },
        timeout_s=10.0,
        idempotent=True,
    ),
)


class RobotAdapter(Protocol):
    """3-method core runtime contract + telemetry/perception hooks."""

    def get_telemetry(self) -> RobotTelemetry: ...
    def inspect_scene(self) -> dict[str, Any]: ...
    def run_skill(
        self,
        skill_name: str,
        target_pose: tuple[float, float, float] | None,
        speed_scale: float,
        timeout_s: float,
    ) -> ToolResult: ...
    def safe_recover(self, mode: str) -> ToolResult: ...
    def step_idle(self) -> None: ...
    def check_physical_success_offline(self) -> bool: ...
