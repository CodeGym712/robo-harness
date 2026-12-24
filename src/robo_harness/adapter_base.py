"""Day-1 Starter [3/4]: Unified RobotAdapter protocol & deterministic MockAdapter for fast offline CI."""
from __future__ import annotations

import time
from typing import Any, Protocol

from .schemas import RobotTelemetry, ToolResult


class RobotAdapter(Protocol):
    def get_telemetry(self) -> RobotTelemetry: ...
    def run_skill(self, skill_name: str, target_pose: tuple[float, float, float] | None, speed_scale: float, timeout_s: float) -> ToolResult: ...
    def safe_recover(self, mode: str) -> ToolResult: ...


class MockRobotAdapter:
    """Fast, deterministic mock robot for unit testing safety, stall, and recovery logic."""

    def __init__(self, inject_stall: bool = False):
        self.eef_pos: tuple[float, float, float] = (0.0, 0.0, 0.25)
        self.gripper_width: float = 0.08
        self.estop: bool = False
        self.obs_age_ms: float = 12.0
        self.inject_stall: bool = inject_stall

    def get_telemetry(self) -> RobotTelemetry:
        return RobotTelemetry(
            timestamp_ms=int(time.time() * 1000),
            eef_pos=self.eef_pos,
            gripper_width=self.gripper_width,
            control_hz=50.0,
            obs_age_ms=self.obs_age_ms,
            estop=self.estop,
        )

    def run_skill(
        self,
        skill_name: str,
        target_pose: tuple[float, float, float] | None,
        speed_scale: float,
        timeout_s: float,
    ) -> ToolResult:
        t0 = time.perf_counter()
        if self.inject_stall:
            return ToolResult(
                call_id="mock",
                ok=False,
                error_code="EXEC_STALLED",
                message=f"Skill '{skill_name}' stalled with zero displacement.",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                telemetry=self.get_telemetry(),
            )
        if target_pose is not None:
            self.eef_pos = target_pose
        return ToolResult(
            call_id="mock",
            ok=True,
            error_code=None,
            message=f"Executed '{skill_name}' at speed={speed_scale}.",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            telemetry=self.get_telemetry(),
        )

    def safe_recover(self, mode: str) -> ToolResult:
        if mode == "retract":
            x, y, z = self.eef_pos
            self.eef_pos = (x, y, min(0.75, z + 0.15))
        elif mode == "home":
            self.eef_pos = (0.0, 0.0, 0.30)
            self.estop = False
        return ToolResult(
            call_id="recover",
            ok=True,
            error_code=None,
            message=f"Forward recovery '{mode}' completed.",
            duration_ms=1.0,
            telemetry=self.get_telemetry(),
        )
