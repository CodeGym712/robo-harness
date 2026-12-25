"""5-layer deterministic pre-execution SafetyArbiter (zero reliance on LLM self-restraint)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..contracts import ArbiterDecision, RobotTelemetry, ToolCall


@dataclass(frozen=True)
class SafetyLimits:
    workspace_min: tuple[float, float, float] = (-0.50, -0.50, 0.02)
    workspace_max: tuple[float, float, float] = (0.80, 0.50, 0.80)
    min_speed_scale: float = 0.15
    max_speed_scale: float = 1.0
    max_obs_age_ms: float = 200.0
    min_control_hz: float = 10.0
    min_progress_m: float = 0.01
    allowed_tools: tuple[str, ...] = (
        "get_telemetry",
        "inspect_scene",
        "run_skill",
        "safe_recover",
    )


class SafetyArbiter:
    def __init__(self, limits: SafetyLimits | None = None):
        self.limits = limits or SafetyLimits()
        self._last_motion_sig: tuple[str, str] | None = None
        self._last_eef_pos: tuple[float, float, float] | None = None
        self._stagnant_repeats: int = 0

    def reset(self) -> None:
        self._last_motion_sig = None
        self._last_eef_pos = None
        self._stagnant_repeats = 0

    def check(self, call: ToolCall, telemetry: RobotTelemetry) -> ArbiterDecision:
        # 1. Whitelist check
        if call.tool_name not in self.limits.allowed_tools:
            return ArbiterDecision(False, "blocked", f"UNKNOWN_TOOL:{call.tool_name}")

        # 2. Read-only and safety recovery always allowed (prevents deadlock under estop/stale obs)
        if call.tool_name in ("get_telemetry", "inspect_scene", "safe_recover"):
            return ArbiterDecision(True, "allowed", "OK", dict(call.arguments))

        # 3. Hard health gates for MOTION tools
        if telemetry.estop:
            return ArbiterDecision(False, "blocked", "ESTOP_ACTIVE")
        if telemetry.obs_age_ms > self.limits.max_obs_age_ms:
            return ArbiterDecision(
                False,
                "blocked",
                f"WATCHDOG_STALE_OBS:{telemetry.obs_age_ms:.1f}ms>{self.limits.max_obs_age_ms:.1f}ms",
            )
        if telemetry.control_hz < self.limits.min_control_hz:
            return ArbiterDecision(
                False,
                "blocked",
                f"LOW_CONTROL_HZ:{telemetry.control_hz:.1f}<{self.limits.min_control_hz:.1f}",
            )

        sanitized: dict[str, Any] = dict(call.arguments)
        clamped_notes: list[str] = []

        # 4. Physical parameter clamping (speed + workspace bounding box)
        try:
            speed = float(sanitized.get("speed_scale", 0.5))
        except (TypeError, ValueError):
            return ArbiterDecision(False, "blocked", "INVALID_SPEED_TYPE")
        if speed <= 0.0:
            return ArbiterDecision(False, "blocked", "INVALID_SPEED_SCALE<=0")
        if speed < self.limits.min_speed_scale:
            sanitized["speed_scale"] = self.limits.min_speed_scale
            clamped_notes.append("speed_clamped_min")
        elif speed > self.limits.max_speed_scale:
            sanitized["speed_scale"] = self.limits.max_speed_scale
            clamped_notes.append("speed_clamped_max")

        if "target_pose" in sanitized and sanitized["target_pose"] is not None:
            pose = sanitized["target_pose"]
            if not (isinstance(pose, (list, tuple)) and len(pose) == 3):
                return ArbiterDecision(False, "blocked", "INVALID_TARGET_POSE_SHAPE")
            clamped_pose = []
            for idx, val in enumerate(pose):
                lo, hi = self.limits.workspace_min[idx], self.limits.workspace_max[idx]
                fval = float(val)
                if fval < lo or fval > hi:
                    clamped_pose.append(max(lo, min(hi, fval)))
                    clamped_notes.append(f"axis{idx}_clamped")
                else:
                    clamped_pose.append(fval)
            sanitized["target_pose"] = tuple(clamped_pose)

        # 5. Loop-stall circuit breaker
        sig = (call.tool_name, repr(sorted(sanitized.items())))
        if self._last_motion_sig == sig and self._last_eef_pos is not None:
            dist = math.dist(telemetry.eef_pos, self._last_eef_pos)
            if dist < self.limits.min_progress_m:
                self._stagnant_repeats += 1
                if self._stagnant_repeats >= 2:
                    return ArbiterDecision(False, "blocked", "LOOP_STALL_DETECTED")
            else:
                self._stagnant_repeats = 0
        else:
            self._stagnant_repeats = 0

        self._last_motion_sig = sig
        self._last_eef_pos = telemetry.eef_pos

        if clamped_notes:
            return ArbiterDecision(True, "clamped", ";".join(clamped_notes), sanitized)
        return ArbiterDecision(True, "allowed", "OK", sanitized)
