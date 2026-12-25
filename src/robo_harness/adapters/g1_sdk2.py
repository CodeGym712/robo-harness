"""Unitree G1 SDK2 RobotAdapter with dual joint clamping, 200ms heartbeat watchdog, and dry-run mode."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ..contracts import RobotTelemetry, ToolResult


@dataclass(frozen=True)
class G1SafetyConfig:
    joint_pos_min: float = -2.6
    joint_pos_max: float = 2.6
    max_joint_step_rad: float = 0.25
    watchdog_timeout_ms: float = 200.0
    control_hz: float = 50.0


class UnitreeG1SDK2Adapter:
    def __init__(self, network_interface: str = "eth0", dry_run: bool = True, cfg: G1SafetyConfig | None = None):
        self.network_interface = network_interface
        self.dry_run = dry_run
        self.cfg = cfg or G1SafetyConfig()
        self._last_heartbeat_ms: float = time.time() * 1000.0
        self._joints: list[float] = [0.0] * 7
        self._eef_pos: tuple[float, float, float] = (0.25, 0.0, 0.35)
        self._estop: bool = False
        self._damping_mode: bool = False

    def simulate_heartbeat(self, age_ms: float = 5.0) -> None:
        self._last_heartbeat_ms = time.time() * 1000.0 - age_ms

    def step_idle(self) -> None:
        if self.dry_run:
            self._last_heartbeat_ms = time.time() * 1000.0

    def inspect_scene(self) -> dict[str, Any]:
        return {"platform": "unitree_g1_sdk2", "dry_run": self.dry_run, "damping_mode": self._damping_mode}

    def get_telemetry(self) -> RobotTelemetry:
        now_ms = time.time() * 1000.0
        obs_age = max(0.0, now_ms - self._last_heartbeat_ms)
        if obs_age > self.cfg.watchdog_timeout_ms:
            self._damping_mode = True
        return RobotTelemetry(
            timestamp_ms=int(now_ms),
            eef_pos=self._eef_pos,
            gripper_width=0.06,
            control_hz=self.cfg.control_hz,
            obs_age_ms=obs_age,
            estop=self._estop,
        )

    def clamp_joint_targets(self, targets: list[float]) -> tuple[list[float], bool]:
        clamped = False
        out: list[float] = []
        for cur, tgt in zip(self._joints, targets):
            delta = max(-self.cfg.max_joint_step_rad, min(self.cfg.max_joint_step_rad, tgt - cur))
            if abs(delta - (tgt - cur)) > 1e-9:
                clamped = True
            val = max(self.cfg.joint_pos_min, min(self.cfg.joint_pos_max, cur + delta))
            if abs(val - (cur + delta)) > 1e-9:
                clamped = True
            out.append(val)
        return out, clamped

    def run_skill(
        self,
        skill_name: str,
        target_pose: tuple[float, float, float] | None,
        speed_scale: float,
        timeout_s: float,
    ) -> ToolResult:
        t0 = time.perf_counter()
        tel = self.get_telemetry()
        if tel.obs_age_ms > self.cfg.watchdog_timeout_ms:
            self._damping_mode = True
            return ToolResult("g1", False, "WATCHDOG_EXPIRED", "Entered damping mode due to stale SDK2 heartbeat.", 0.1, tel)
        if not self.dry_run:
            return ToolResult("g1", False, "SDK2_UNCONNECTED", f"Live SDK2 channel on {self.network_interface} requires unitree_sdk2py runtime.", 0.1, tel)
        if target_pose is not None:
            self._eef_pos = target_pose
        self._damping_mode = False
        return ToolResult("g1_dry", True, None, f"[dry_run] G1 executed '{skill_name}' speed={speed_scale}", (time.perf_counter() - t0) * 1000.0, self.get_telemetry())

    def safe_recover(self, mode: str) -> ToolResult:
        if mode == "hold":
            self._damping_mode = True
        elif mode == "retract":
            x, y, z = self._eef_pos
            self._eef_pos = (x, y, min(0.75, z + 0.12))
        elif mode == "home":
            self._joints = [0.0] * 7
            self._eef_pos = (0.25, 0.0, 0.35)
            self._estop = False
            self._damping_mode = False
        return ToolResult("g1_rec", True, None, f"G1 safe_recover({mode}) ok", 0.5, self.get_telemetry())

    def check_physical_success_offline(self) -> bool:
        return not self._estop and not self._damping_mode
