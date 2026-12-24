"""Bounded FSM AgentLoop, 3-part ContextCompressor, JSONL TraceLogger, and OpenAI-compatible planner."""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .adapter_base import RobotAdapter
from .memory import EpisodicMemory, LessonEntry
from .monitor_recovery import ExecutionMonitor, ForwardRecoveryHandler
from .safety_arbiter import SafetyArbiter
from .schemas import RobotTelemetry, ToolCall, ToolResult


@dataclass
class EpisodeSummary:
    episode_id: str
    task_family: str
    success: bool
    failure_code: str
    turns: int
    blocked_calls: int
    recoveries: int
    prompt_tokens_est: int


class ContextCompressor:
    """3-part context manager: fixed system rules + compact state summary + K-turn sliding window."""

    def __init__(self, window_size: int = 3):
        self.window_size = window_size

    def build_context(
        self,
        goal: str,
        completed_steps: list[str],
        pending_steps: list[str],
        telemetry: RobotTelemetry,
        lessons: list[LessonEntry],
        recent_history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        window = recent_history[-self.window_size :]
        return {
            "goal": goal,
            "state_summary": {
                "completed": completed_steps,
                "pending": pending_steps,
                "eef_pos": [round(v, 3) for v in telemetry.eef_pos],
                "control_hz": round(telemetry.control_hz, 1),
                "estop": telemetry.estop,
            },
            "retrieved_lessons": [
                {"fault": l.fault_signature, "hint": l.recovery_hint, "speed_scale": l.recommended_speed_scale}
                for l in lessons
            ],
            "recent_window": window,
        }


class TraceLogger:
    """Append-only JSONL logger for full offline trajectory replay and failure auditing."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.events: list[dict[str, Any]] = []

    def log(self, event: dict[str, Any]) -> None:
        self.events.append(event)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")


class Planner(Protocol):
    def select_tool(self, context: dict[str, Any], step_idx: int) -> ToolCall: ...


class OpenAICompatiblePlanner:
    """Zero-dependency OpenAI/Qwen/DeepSeek Chat Completions planner using stdlib urllib."""

    def __init__(self, api_base: str, api_key: str, model: str, timeout_s: float = 30.0):
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def select_tool(self, context: dict[str, Any], step_idx: int) -> ToolCall:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a Robotics Agent Harness planner. Output JSON with keys "
                        "`tool_name` (get_telemetry|capture_frame|run_skill|safe_recover) and `arguments`."
                    ),
                },
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
        }
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = json.loads(data["choices"][0]["message"]["content"])
        return ToolCall(
            call_id=f"llm_{step_idx}",
            tool_name=str(content["tool_name"]),
            arguments=dict(content.get("arguments") or {}),
            step_idx=step_idx,
        )


class AgentLoop:
    """Bounded FSM Agent Loop: Observe -> Compress -> Plan -> Arbitrate -> Execute -> Monitor -> Recover."""

    def __init__(
        self,
        adapter: RobotAdapter,
        planner: Planner,
        arbiter: SafetyArbiter,
        monitor: ExecutionMonitor | None = None,
        recovery: ForwardRecoveryHandler | None = None,
        memory: EpisodicMemory | None = None,
        compressor: ContextCompressor | None = None,
        trace_logger: TraceLogger | None = None,
        enable_safety_recovery: bool = True,
        max_turns: int = 12,
    ):
        self.adapter = adapter
        self.planner = planner
        self.arbiter = arbiter
        self.monitor = monitor or ExecutionMonitor()
        self.recovery = recovery or ForwardRecoveryHandler()
        self.memory = memory
        self.compressor = compressor or ContextCompressor()
        self.trace = trace_logger or TraceLogger()
        self.enable_safety_recovery = enable_safety_recovery
        self.max_turns = max_turns

    def run_episode(
        self,
        episode_id: str,
        task_family: str,
        goal: str,
        subgoals: list[dict[str, Any]],
    ) -> EpisodeSummary:
        self.recovery.reset()
        completed: list[str] = []
        pending = [s["skill_name"] for s in subgoals]
        recent_history: list[dict[str, Any]] = []
        blocked_calls = 0
        prompt_tokens_est = 0
        had_fault_signature: str | None = None

        for turn in range(1, self.max_turns + 1):
            if not pending:
                if had_fault_signature and self.memory is not None:
                    self.memory.record_lesson(
                        LessonEntry(
                            task_family=task_family,
                            fault_signature=had_fault_signature,
                            recovery_hint="Use reduced speed_scale=0.35 after retract recovery.",
                            recommended_speed_scale=0.35,
                        )
                    )
                return EpisodeSummary(episode_id, task_family, True, "NONE", turn - 1, blocked_calls, self.recovery.used_recoveries, prompt_tokens_est)

            tel = self.adapter.get_telemetry()
            lessons = self.memory.retrieve(task_family, had_fault_signature) if self.memory is not None else []
            ctx = self.compressor.build_context(goal, completed, pending, tel, lessons, recent_history)
            prompt_tokens_est += max(1, len(json.dumps(ctx, ensure_ascii=False)) // 4)

            call = self.planner.select_tool(ctx, turn)
            dec = self.arbiter.check(call, tel)
            if not dec.allowed:
                blocked_calls += 1
                recent_history.append({"turn": turn, "call": call.tool_name, "blocked": dec.reason})
                self.trace.log({"episode_id": episode_id, "turn": turn, "call": asdict(call), "arbiter": asdict(dec)})
                if self.enable_safety_recovery and self.recovery.can_recover():
                    self.recovery.recover(self.adapter, self.monitor.diagnose(ToolResult(call.call_id, False, dec.reason, dec.reason, 0.0, tel), tel))
                    had_fault_signature = dec.reason
                    continue
                return EpisodeSummary(episode_id, task_family, False, "F2_SAFETY_OR_BLOCKED", turn, blocked_calls, self.recovery.used_recoveries, prompt_tokens_est)

            args = dec.sanitized_args or call.arguments
            if call.tool_name == "run_skill":
                res = self.adapter.run_skill(
                    skill_name=str(args["skill_name"]),
                    target_pose=args.get("target_pose"),
                    speed_scale=float(args.get("speed_scale", 0.5)),
                    timeout_s=float(args.get("timeout_s", 5.0)),
                )
            elif call.tool_name == "safe_recover":
                res = self.adapter.safe_recover(str(args.get("mode", "retract")))
            else:
                res = ToolResult(call.call_id, True, None, "read_ok", 0.1, tel)

            diag = self.monitor.diagnose(res, tel)
            self.trace.log(
                {
                    "episode_id": episode_id,
                    "turn": turn,
                    "call": asdict(call),
                    "arbiter": asdict(dec),
                    "result_ok": res.ok,
                    "error_code": res.error_code,
                    "diag": asdict(diag),
                }
            )

            if res.ok and diag.fault_type == "NONE" and call.tool_name == "run_skill":
                done_name = pending.pop(0)
                completed.append(done_name)
                recent_history.append({"turn": turn, "skill": done_name, "status": "ok"})
            elif not res.ok or diag.fault_type != "NONE":
                had_fault_signature = diag.fault_type
                recent_history.append({"turn": turn, "skill": args.get("skill_name"), "fault": diag.fault_type})
                if self.enable_safety_recovery:
                    rec_res = self.recovery.recover(self.adapter, diag)
                    if not rec_res.ok:
                        return EpisodeSummary(episode_id, task_family, False, "F5_RECOVERY_EXHAUSTED", turn, blocked_calls, self.recovery.used_recoveries, prompt_tokens_est)
                else:
                    return EpisodeSummary(episode_id, task_family, False, f"F6_UNRECOVERED_{diag.fault_type}", turn, blocked_calls, 0, prompt_tokens_est)

        return EpisodeSummary(episode_id, task_family, False, "F3_MAX_TURNS_EXCEEDED", self.max_turns, blocked_calls, self.recovery.used_recoveries, prompt_tokens_est)
