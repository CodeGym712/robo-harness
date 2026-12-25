"""Deterministic CPU MockRobotAdapter for fast unit tests & offline CI."""
from __future__ import annotations

import time
from typing import Any

from ..contracts import RobotTelemetry, ToolResult


class MockRobotAdapter:
    def __init__(self, with_obstacle: bool = False, inject_disturbance: bool = False):
        self.eef_pos: tuple[float, float, float] = (0.0, 0.0, 0.25)
        self.gripper_width: float = 0.08
        self.estop: bool = False
        self.holding: bool = False
        self.placed_ok: bool = False
        self.with_obstacle = with_obstacle
        self.inject_disturbance = inject_disturbance
        self._disturbed_once = False
        self.idle_ticks: int = 0

    def step_idle(self) -> None:
        self.idle_ticks += 1

    def get_telemetry(self) -> RobotTelemetry:
        return RobotTelemetry(
            timestamp_ms=int(time.time() * 1000),
            eef_pos=self.eef_pos,
            gripper_width=0.04 if self.holding else 0.08,
            control_hz=50.0,
            obs_age_ms=8.0,
            estop=self.estop,
            holding_estimate=self.holding,
        )

    def inspect_scene(self) -> dict[str, Any]:
        return {
            "detected_block_xy": [-0.12, 0.0],
            "target_zone_xy": [0.28, 0.0],
            "obstacle_present": self.with_obstacle,
            "disturbance_zone": self.inject_disturbance,
        }

    def run_skill(
        self,
        skill_name: str,
        target_pose: tuple[float, float, float] | None,
        speed_scale: float,
        timeout_s: float,
    ) -> ToolResult:
        t0 = time.perf_counter()
        tz = float(target_pose[2]) if target_pose is not None else self.eef_pos[2]
        if skill_name == "pick":
            self.eef_pos = (-0.12, 0.0, max(0.18, tz))
            if self.inject_disturbance and not self._disturbed_once:
                self._disturbed_once = True
                self.holding = False
                return ToolResult("mock", False, "OBJECT_SLIP", "External disturbance knocked block loose.", 2.0, self.get_telemetry())
            self.holding = True
            return ToolResult("mock", True, None, "Picked block.", (time.perf_counter() - t0) * 1000, self.get_telemetry())

        if skill_name in ("place", "move"):
            if self.with_obstacle and tz < 0.24:
                return ToolResult("mock", False, "EXEC_STALLED", f"Collided with obstacle at z={tz:.2f}m.", 2.0, self.get_telemetry())
            self.eef_pos = (0.28, 0.0, max(0.22, tz))
            if skill_name == "place" and self.holding:
                self.holding = False
                self.placed_ok = True
            return ToolResult("mock", True, None, f"Completed {skill_name}.", (time.perf_counter() - t0) * 1000, self.get_telemetry())

        return ToolResult("mock", False, "UNKNOWN_SKILL", f"Unknown skill {skill_name}", 0.0, self.get_telemetry())

    def safe_recover(self, mode: str) -> ToolResult:
        x, y, z = self.eef_pos
        if mode == "retract":
            self.eef_pos = (x, y, max(0.28, z + 0.12))
        elif mode == "home":
            self.eef_pos = (0.0, 0.0, 0.28)
            self.holding = False
            self.estop = False
        return ToolResult("mock_rec", True, None, f"Forward recovery ({mode}) ok.", 1.0, self.get_telemetry())

    def check_physical_success_offline(self) -> bool:
        return self.placed_ok
