"""Deterministic CPU MockRobotAdapter for fast unit tests & offline CI (honors commanded XY/Z)."""
from __future__ import annotations

import math
import time
from typing import Any

from ..contracts import RobotTelemetry, ToolResult


class MockRobotAdapter:
    def __init__(self, with_obstacle: bool = False, inject_disturbance: bool = False, obstacle_height: float = 0.16):
        self.eef_pos: tuple[float, float, float] = (0.0, 0.0, 0.25)
        self.blk_xy: tuple[float, float] = (-0.12, 0.0)
        self.goal_xy: tuple[float, float] = (0.28, 0.0)
        self.gripper_width: float = 0.08
        self.estop: bool = False
        self.holding: bool = False
        self.placed_ok: bool = False
        self.with_obstacle = with_obstacle
        self.obstacle_height = obstacle_height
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
        # Strictly visually observable geometry — zero future disturbance oracle!
        return {
            "detected_block_xy": [round(self.blk_xy[0], 3), round(self.blk_xy[1], 3)],
            "target_zone_xy": [round(self.goal_xy[0], 3), round(self.goal_xy[1], 3)],
            "obstacle_detected": self.with_obstacle,
        }

    def run_skill(
        self,
        skill_name: str,
        target_pose: tuple[float, float, float] | None,
        speed_scale: float,
        timeout_s: float,
    ) -> ToolResult:
        t0 = time.perf_counter()
        if target_pose is None or len(target_pose) != 3:
            return ToolResult("mock", False, "INVALID_POSE", "target_pose [x,y,z] required.", 0.0, self.get_telemetry())
        tx, ty, tz = float(target_pose[0]), float(target_pose[1]), float(target_pose[2])

        if skill_name == "pick":
            if math.hypot(tx - self.blk_xy[0], ty - self.blk_xy[1]) > 0.04:
                self.eef_pos = (tx, ty, max(0.16, tz))
                self.holding = False
                return ToolResult("mock", False, "OBJECT_SLIP", f"Missed block at ({tx:.3f},{ty:.3f}).", 2.0, self.get_telemetry())
            self.eef_pos = (tx, ty, max(0.18, tz))
            self.holding = True
            return ToolResult("mock", True, None, "Picked block.", (time.perf_counter() - t0) * 1000, self.get_telemetry())

        if skill_name in ("place", "move"):
            clearance_needed = self.obstacle_height + 0.08
            if self.with_obstacle and tz < clearance_needed:
                return ToolResult("mock", False, "EXEC_STALLED", f"Collided with obstacle at transit z={tz:.2f}m.", 2.0, self.get_telemetry())
            if self.inject_disturbance and self.holding and not self._disturbed_once:
                self._disturbed_once = True
                self.holding = False
                self.blk_xy = (-0.06, 0.02)
                self.eef_pos = (tx, ty, tz)
                return ToolResult("mock", False, "OBJECT_SLIP", "External disturbance knocked block loose during transit.", 2.0, self.get_telemetry())
            self.eef_pos = (tx, ty, max(0.18, tz))
            if skill_name == "place" and self.holding:
                self.holding = False
                self.blk_xy = (tx, ty)
                if math.hypot(tx - self.goal_xy[0], ty - self.goal_xy[1]) <= 0.07:
                    self.placed_ok = True
            return ToolResult("mock", True, None, f"Completed {skill_name}.", (time.perf_counter() - t0) * 1000, self.get_telemetry())

        return ToolResult("mock", False, "UNKNOWN_SKILL", f"Unknown skill {skill_name}", 0.0, self.get_telemetry())

    def safe_recover(self, mode: str) -> ToolResult:
        x, y, z = self.eef_pos
        if mode == "retract":
            # Relative +0.06m lift only (never magically teleports to obstacle height!)
            self.eef_pos = (x, y, min(0.40, z + 0.06))
        elif mode == "home":
            self.eef_pos = (0.0, 0.0, 0.26)
            self.holding = False
            self.estop = False
        return ToolResult("mock_rec", True, None, f"Forward recovery ({mode}) ok.", 1.0, self.get_telemetry())

    def check_physical_success_offline(self) -> bool:
        return self.placed_ok
