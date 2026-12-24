"""Reproducible 3-arm ablation evaluator with strict Seen/Unseen EpisodicMemory freeze guard.

Note: Uses a deterministic fault-injected stateful benchmark so anyone can reproduce exact tables
offline in <1s; swap `FaultInjectedEnvAdapter` with `LeRobot` / `MuJoCo` adapter for real sim rollouts.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robo_harness.agent_loop import AgentLoop, EpisodeSummary
from robo_harness.memory import EpisodicMemory
from robo_harness.monitor_recovery import ExecutionMonitor, ForwardRecoveryHandler
from robo_harness.safety_arbiter import SafetyArbiter
from robo_harness.schemas import RobotTelemetry, ToolCall, ToolResult


class FaultInjectedSimAdapter:
    """Stateful manipulation sim adapter with deterministic seeded fault injection (stall/slip/hz_drop)."""

    def __init__(self, seed: int, task_family: str):
        self.rng = random.Random(seed)
        self.task_family = task_family
        self.eef_pos = (0.0, 0.0, 0.25)
        self.control_hz = 50.0
        self.obs_age_ms = 10.0
        self.estop = False
        self._recovered_once = False
        # High-speed execution on slip-prone tasks causes OBJECT_SLIP unless slowed down or recovered
        self.slip_threshold = 0.45 if "fragile" in task_family else 0.70
        self.will_stall_once = (seed % 3 == 0)

    def get_telemetry(self) -> RobotTelemetry:
        return RobotTelemetry(1000, self.eef_pos, 0.06, self.control_hz, self.obs_age_ms, self.estop)

    def run_skill(self, skill_name: str, target_pose: tuple[float, float, float] | None, speed_scale: float, timeout_s: float) -> ToolResult:
        if self.will_stall_once and not self._recovered_once:
            return ToolResult("sim", False, "EXEC_STALLED", f"{skill_name} stalled on contact.", 12.0, self.get_telemetry())
        if speed_scale > self.slip_threshold:
            return ToolResult("sim", False, "OBJECT_SLIP", f"Speed {speed_scale:.2f} exceeded safe grasp threshold.", 9.0, self.get_telemetry())
        if target_pose is not None:
            self.eef_pos = target_pose
        return ToolResult("sim", True, None, f"{skill_name} succeeded at speed={speed_scale:.2f}", 8.0, self.get_telemetry())

    def safe_recover(self, mode: str) -> ToolResult:
        self._recovered_once = True
        x, y, z = self.eef_pos
        self.eef_pos = (x, y, min(0.75, z + 0.12))
        return ToolResult("rec", True, None, f"Recovered via {mode}", 2.0, self.get_telemetry())


class AdaptiveRulePlanner:
    """Deterministic planner mimicking Structured Tool Calling (uses memory speed hints when present)."""

    def select_tool(self, context: dict[str, Any], step_idx: int) -> ToolCall:
        pending = context["state_summary"]["pending"]
        skill = pending[0]
        lessons = context.get("retrieved_lessons") or []
        recent = context.get("recent_window") or []

        # Default speed is 0.65: safe for standard tasks (0.70), triggers slip on fragile tasks (0.45)
        speed = 0.65
        if lessons:
            speed = min(speed, float(lessons[0]["speed_scale"]))
        elif recent and recent[-1].get("fault") in ("SLIP", "OBJECT_SLIP"):
            speed = 0.35

        return ToolCall(
            call_id=f"plan_{step_idx}",
            tool_name="run_skill",
            arguments={"skill_name": skill, "target_pose": [0.3, 0.1, 0.25], "speed_scale": speed},
            step_idx=step_idx,
        )


def evaluate_arm(name: str, seeds: list[int], enable_recovery: bool, memory: EpisodicMemory | None) -> dict[str, Any]:
    families = ["fragile_pick_place", "occluded_drawer_place", "fragile_stack", "standard_transfer"]
    summaries: list[EpisodeSummary] = []
    for i, seed in enumerate(seeds):
        fam = families[i % len(families)]
        adapter = FaultInjectedSimAdapter(seed=seed, task_family=fam)
        loop = AgentLoop(
            adapter=adapter,
            planner=AdaptiveRulePlanner(),
            arbiter=SafetyArbiter(),
            monitor=ExecutionMonitor(),
            recovery=ForwardRecoveryHandler(max_recoveries_per_episode=3),
            memory=memory,
            enable_safety_recovery=enable_recovery,
            max_turns=10,
        )
        subgoals = [{"skill_name": "pick"}, {"skill_name": "place"}]
        summaries.append(loop.run_episode(f"{name}_ep{i}", fam, f"Complete {fam}", subgoals))

    n = len(summaries)
    sr = sum(1 for s in summaries if s.success) / n * 100.0
    avg_turns = sum(s.turns for s in summaries) / n
    avg_rec = sum(s.recoveries for s in summaries) / n
    avg_tok = sum(s.prompt_tokens_est for s in summaries) / n
    return {"arm": name, "n": n, "sr": sr, "avg_turns": avg_turns, "avg_recoveries": avg_rec, "avg_tokens": avg_tok}


def main() -> None:
    seen_seeds = list(range(100, 112))      # 12 Seen rollout episodes for memory distillation
    unseen_seeds = list(range(200, 224))    # 24 Held-out Unseen episodes (strictly disjoint!)

    # Arm A: Baseline (no fault recovery, no memory)
    res_a = evaluate_arm("Arm A (Baseline)", unseen_seeds, enable_recovery=False, memory=None)

    # Arm B: + Telemetry Monitor, Safety Arbiter & Forward Recovery (no memory)
    res_b = evaluate_arm("Arm B (+ Monitor & Recovery)", unseen_seeds, enable_recovery=True, memory=None)

    # Arm C: Distill memory on Seen seeds -> FREEZE -> evaluate on Unseen seeds
    mem = EpisodicMemory()
    evaluate_arm("Seen_Distill", seen_seeds, enable_recovery=True, memory=mem)
    mem.freeze()  # Zero test-set leakage!
    res_c = evaluate_arm("Arm C (+ Frozen Memory, Unseen)", unseen_seeds, enable_recovery=True, memory=mem)

    print("| Experiment Arm | Unseen N | Success Rate | Avg Turns | Avg Recoveries | Avg Prompt Tokens |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in (res_a, res_b, res_c):
        print(f"| {r['arm']} | {r['n']} | **{r['sr']:.1f}%** | {r['avg_turns']:.2f} | {r['avg_recoveries']:.2f} | {r['avg_tokens']:.0f} |")
    print(f"\nFrozen EpisodicMemory distilled {len(mem.entries)} cross-episode lessons from {len(seen_seeds)} Seen episodes.")


if __name__ == "__main__":
    main()
