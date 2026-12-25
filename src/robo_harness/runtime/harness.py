"""Unified Bounded FSM RoboHarness (Audit-Hardened v1.1 — ZERO hardcoded lessons!)."""
from __future__ import annotations

import time
from typing import Any

from ..contracts import (
    DiagnosticEvent,
    EpisodeOutcome,
    RobotAdapter,
    RobotTelemetry,
    ToolResult,
    TraceSpan,
)
from ..policies.base import PlannerProtocol
from ..telemetry import EpisodicMemory, LessonEntry, RolloutStore
from .async_host import AsyncProgramHost
from .safety_arbiter import SafetyArbiter


class ContextCompressor:
    """3-part fixed-structure context manager: goal + compact state summary + K-turn sliding window."""

    def __init__(self, window_size: int = 3):
        self.window_size = window_size

    def build_context(
        self,
        goal: str,
        completed: list[str],
        pending: list[str],
        telemetry: RobotTelemetry,
        scene_info: dict[str, Any],
        lessons: list[LessonEntry],
        recent_history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "goal": goal,
            "state_summary": {
                "completed": list(completed),
                "pending": list(pending),
                "eef_pos": [round(v, 3) for v in telemetry.eef_pos],
                "holding_estimate": telemetry.holding_estimate,
                "control_hz": round(telemetry.control_hz, 1),
                "obs_age_ms": round(telemetry.obs_age_ms, 1),
                "estop": telemetry.estop,
            },
            "scene_perception": scene_info,
            "retrieved_lessons": [
                {
                    "fault": l.fault_signature,
                    "hint": l.recovery_hint,
                    "recommended_transit_z": round(l.recommended_transit_z, 3),
                    "recommended_speed_scale": round(l.recommended_speed_scale, 2),
                }
                for l in lessons
            ],
            "recent_window": recent_history[-self.window_size :],
        }


class ExecutionMonitor:
    def __init__(self, min_control_hz: float = 10.0, max_obs_age_ms: float = 200.0):
        self.min_control_hz = min_control_hz
        self.max_obs_age_ms = max_obs_age_ms

    def diagnose(self, result: ToolResult, pre_tel: RobotTelemetry) -> DiagnosticEvent:
        post = result.telemetry or pre_tel
        if post.obs_age_ms > self.max_obs_age_ms:
            return DiagnosticEvent("WATCHDOG", "critical", "hold", f"Stale telemetry {post.obs_age_ms:.1f}ms")
        if post.control_hz < self.min_control_hz:
            return DiagnosticEvent("HZ_DROP", "warn", "hold", f"Control Hz dropped to {post.control_hz:.1f}")
        if not result.ok:
            code = result.error_code or "UNKNOWN"
            if code == "EXEC_STALLED":
                return DiagnosticEvent("STALL", "warn", "retract", result.message)
            if code == "OBJECT_SLIP":
                return DiagnosticEvent("SLIP", "warn", "retract", result.message)
            if code == "TIMEOUT":
                return DiagnosticEvent("TIMEOUT", "warn", "retract", result.message)
            return DiagnosticEvent(code, "warn", "home", result.message)
        return DiagnosticEvent("NONE", "info", "none", "OK")


class RoboHarness:
    """Unified execution engine shared across all adapters, planners, and evaluations."""

    def __init__(
        self,
        adapter: RobotAdapter,
        planner: PlannerProtocol,
        arbiter: SafetyArbiter | None = None,
        monitor: ExecutionMonitor | None = None,
        memory: EpisodicMemory | None = None,
        store: RolloutStore | None = None,
        compressor: ContextCompressor | None = None,
        enable_recovery: bool = True,
        enable_async_heartbeat: bool = True,
        max_turns: int = 10,
        max_recoveries: int = 3,
    ):
        self.host = AsyncProgramHost(adapter, target_hz=50.0, enable_async_heartbeat=enable_async_heartbeat)
        self.planner = planner
        self.arbiter = arbiter or SafetyArbiter()
        self.monitor = monitor or ExecutionMonitor()
        self.memory = memory
        self.store = store or RolloutStore()
        self.compressor = compressor or ContextCompressor()
        self.enable_recovery = enable_recovery
        self.max_turns = max_turns
        self.max_recoveries = max_recoveries

    def run_episode(
        self,
        episode_id: str,
        task_name: str,
        seed: int,
        goal: str,
        subgoals: list[str],
    ) -> EpisodeOutcome:
        self.arbiter.reset()
        completed: list[str] = []
        pending = list(subgoals)
        recent: list[dict[str, Any]] = []
        recoveries = 0
        clamped = 0
        blocked = 0
        prompt_tokens = 0
        comp_tokens = 0
        llm_lats: list[float] = []
        active_fault: str | None = None
        failure_class = "SUCCESS"
        turns_used = 0

        # Track genuine winning parameters from this rollout (ZERO hardcoded lesson constants!)
        winning_place_z: float | None = None
        winning_place_speed: float | None = None

        self.host.start()
        try:
            for turn in range(1, self.max_turns + 1):
                if not pending:
                    break
                turns_used = turn
                tel = self.host.get_telemetry()
                scene = self.host.inspect_scene()
                scene_feats = {k: v for k, v in scene.items() if isinstance(v, (bool, str))}
                lessons = (
                    self.memory.retrieve(goal, scene_feats, active_fault=active_fault)
                    if self.memory is not None
                    else []
                )
                ctx = self.compressor.build_context(goal, completed, pending, tel, scene, lessons, recent)

                plan_res = self.planner.select_tool(ctx, turn)
                call = plan_res.call
                llm_lats.append(plan_res.latency_ms)
                prompt_tokens += plan_res.prompt_tokens
                comp_tokens += plan_res.completion_tokens

                tel_pre = self.host.get_telemetry()
                dec = self.arbiter.check(call, tel_pre)
                if dec.status == "clamped":
                    clamped += 1

                if not dec.allowed:
                    blocked += 1
                    recent.append({"turn": turn, "call": call.tool_name, "blocked": dec.reason})
                    self.store.emit(
                        TraceSpan(
                            episode_id, turn, int(time.time() * 1000), call.tool_name, call.arguments,
                            dec.status, dec.reason, False, dec.reason, dec.reason,
                            plan_res.latency_ms, 0.0, tel_pre.obs_age_ms, tel_pre.control_hz, tel_pre.eef_pos,
                        )
                    )
                    if self.enable_recovery and recoveries < self.max_recoveries:
                        recoveries += 1
                        self.host.execute_recover("retract")
                        active_fault = dec.reason
                        continue
                    failure_class = "F2_SAFETY_BLOCKED"
                    break

                args = dec.sanitized_args or call.arguments
                if call.tool_name == "run_skill":
                    res = self.host.execute_skill(
                        skill_name=str(args.get("skill_name", pending[0])),
                        target_pose=args.get("target_pose"),
                        speed_scale=float(args.get("speed_scale", 0.5)),
                        timeout_s=float(args.get("timeout_s", 10.0)),
                    )
                elif call.tool_name == "safe_recover":
                    res = self.host.execute_recover(str(args.get("mode", "retract")))
                else:
                    res = ToolResult(call.call_id, True, None, "read_ok", 0.1, tel_pre)

                diag = self.monitor.diagnose(res, tel_pre)
                post_tel = res.telemetry or tel_pre
                self.store.emit(
                    TraceSpan(
                        episode_id, turn, int(time.time() * 1000), call.tool_name, args,
                        dec.status, dec.reason, res.ok, diag.fault_type, res.message,
                        plan_res.latency_ms, res.duration_ms, tel_pre.obs_age_ms, tel_pre.control_hz, post_tel.eef_pos,
                    )
                )

                if res.ok and diag.fault_type == "NONE" and call.tool_name == "run_skill":
                    sk = str(args.get("skill_name", ""))
                    if sk == "place":
                        tp = args.get("target_pose")
                        if isinstance(tp, (list, tuple)) and len(tp) == 3:
                            winning_place_z = float(tp[2])
                        winning_place_speed = float(args.get("speed_scale", 0.5))
                    if sk in pending:
                        pending.remove(sk)
                        completed.append(sk)
                    recent.append({"turn": turn, "skill": sk, "status": "ok", "args": args})
                elif not res.ok or diag.fault_type != "NONE":
                    active_fault = diag.fault_type
                    recent.append({
                        "turn": turn,
                        "skill": args.get("skill_name"),
                        "target_pose": args.get("target_pose"),
                        "fault": diag.fault_type,
                        "msg": res.message,
                    })
                    if self.enable_recovery:
                        if diag.fault_type == "SLIP" and "pick" not in pending:
                            pending.insert(0, "pick")
                            if "pick" in completed:
                                completed.remove("pick")
                        if recoveries >= self.max_recoveries:
                            failure_class = "F6_RECOVERY_EXHAUSTED"
                            break
                        recoveries += 1
                        self.host.execute_recover(diag.recommended_recovery if diag.recommended_recovery != "none" else "retract")
                    else:
                        if diag.fault_type == "STALL":
                            failure_class = "F4_UNRECOVERED_STALL"
                        elif diag.fault_type == "SLIP":
                            failure_class = "F5_UNRECOVERED_SLIP"
                        else:
                            failure_class = "F7_PHYSICAL_MISS"
                        break
            else:
                if pending:
                    failure_class = "F3_LOOP_OR_BUDGET"

            phys_ok = self.host.check_physical_success_offline()
            if phys_ok:
                failure_class = "SUCCESS"
                # Extract lesson purely from THIS rollout's observed winning parameters (ZERO hardcoded constants!)
                if active_fault and self.memory is not None and winning_place_z is not None:
                    scene_final = self.host.inspect_scene()
                    scene_feats = {k: v for k, v in scene_final.items() if isinstance(v, (bool, str))}
                    obs_speed = winning_place_speed if winning_place_speed is not None else 0.5
                    hint = (
                        f"Empirical recovery from {active_fault}: prior episode succeeded with "
                        f"place transit_z={winning_place_z:.2f}m and speed_scale={obs_speed:.2f}."
                    )
                    self.memory.record_lesson(
                        LessonEntry(
                            fault_signature=active_fault,
                            scene_features=scene_feats,
                            context_keywords=sorted(set(goal.lower().split())),
                            recovery_hint=hint,
                            recommended_transit_z=winning_place_z,
                            recommended_speed_scale=obs_speed,
                        )
                    )
            elif failure_class == "SUCCESS":
                failure_class = "F7_PHYSICAL_MISS"

            max_age, min_hz = self.host.health_stats
            return EpisodeOutcome(
                episode_id=episode_id,
                task_name=task_name,
                seed=seed,
                physical_success=phys_ok,
                failure_class=failure_class,
                turns=turns_used,
                recoveries=recoveries,
                clamped_calls=clamped,
                blocked_calls=blocked,
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                llm_latencies_ms=llm_lats,
                max_obs_age_ms=max_age,
                min_control_hz=min_hz,
            )
        finally:
            self.host.stop()
