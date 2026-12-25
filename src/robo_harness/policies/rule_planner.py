"""Deterministic rule planner for offline CI, unit tests, and latency-simulated async tests."""
from __future__ import annotations

import json
import time
from typing import Any

from ..contracts import ToolCall
from .base import PlanResult


class DeterministicRulePlanner:
    def __init__(self, simulated_latency_ms: float = 0.0):
        self.simulated_latency_ms = simulated_latency_ms

    def select_tool(self, context: dict[str, Any], step_idx: int) -> PlanResult:
        t0 = time.perf_counter()
        if self.simulated_latency_ms > 0.0:
            time.sleep(self.simulated_latency_ms / 1000.0)

        pending = context["state_summary"]["pending"]
        skill = pending[0] if pending else "place"
        lessons = context.get("retrieved_lessons") or []
        recent = context.get("recent_window") or []
        scene = context.get("scene_perception") or {}

        transit_z = 0.16
        speed = 0.65
        if lessons:
            transit_z = max(transit_z, float(lessons[0].get("recommended_transit_z", 0.30)))
            speed = min(speed, float(lessons[0].get("recommended_speed_scale", 0.45)))

        stall_count = sum(1 for r in recent if r.get("fault") == "STALL")
        if stall_count > 0:
            transit_z = max(transit_z, 0.24 + 0.08 * stall_count)
        if any(r.get("fault") == "SLIP" for r in recent):
            speed = min(speed, 0.40)

        xy = scene.get("detected_block_xy", [0.0, 0.0]) if skill == "pick" else scene.get("target_zone_xy", [0.28, 0.0])
        pose = [float(xy[0]), float(xy[1]), round(min(0.40, transit_z), 3)]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tok_est = max(1, len(json.dumps(context, ensure_ascii=False)) // 4)
        return PlanResult(
            call=ToolCall(
                call_id=f"rule_{step_idx}",
                tool_name="run_skill",
                arguments={"skill_name": skill, "target_pose": pose, "speed_scale": speed},
                step_idx=step_idx,
            ),
            latency_ms=dt_ms,
            prompt_tokens=tok_est,
            completion_tokens=28,
            served_model="DeterministicRulePlanner",
        )
