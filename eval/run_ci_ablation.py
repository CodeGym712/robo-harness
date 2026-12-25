"""Zero-dependency offline CI ablation using the Unified RoboHarness directly.

Verifies:
  1. Arm S (Sync blocking with 230ms planner delay) -> trips 200ms Watchdog (F2_SAFETY_BLOCKED).
  2. Arm A (Async 50 Hz, no recovery) -> passes standard tasks, fails obstacle/disturbance.
  3. Arm B (Async 50 Hz + SafetyArbiter + ExecutionMonitor + Non-Monotonic Recovery).
  4. Arm C (Arm B + Frozen Feature-Based EpisodicMemory trained on Seen seeds, tested on Unseen tasks).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robo_harness.adapters import MockRobotAdapter
from robo_harness.policies import DeterministicRulePlanner
from robo_harness.runtime import RoboHarness
from robo_harness.telemetry import EpisodicMemory, exact_mcnemar_pvalue, summarize_outcomes


UNSEEN_SUITE = [
    ("standard_unseen", "Transfer orange cargo to green target pad", False, False),
    ("obstacle_unseen", "Lift payload above middle divider onto destination", True, False),
    ("disturb_unseen", "Carry fragile block across vibration zone to goal", False, True),
    ("combo_unseen", "Clear barrier and recover from mid-transit knock", True, True),
]


def main() -> None:
    # Train EpisodicMemory on 2 disjoint Seen tasks, then freeze()
    memory = EpisodicMemory()
    for idx, (obs, dist) in enumerate([(True, False), (False, True)]):
        adapter = MockRobotAdapter(with_obstacle=obs, inject_disturbance=dist)
        h = RoboHarness(adapter=adapter, planner=DeterministicRulePlanner(), memory=memory, enable_recovery=True)
        h.run_episode(f"seen_{idx}", "seen_train", idx, "Pick and place block safely", ["pick", "place"])
    memory.freeze()

    arms: dict[str, list] = {"Arm_S_Sync": [], "Arm_A_AsyncNoRec": [], "Arm_B_Recovery": [], "Arm_C_FrozenMem": []}

    for seed in range(100, 103):
        for tname, goal, obs, dist in UNSEEN_SUITE:
            # Arm S: Sync blocking (230ms simulated planner delay)
            h_s = RoboHarness(
                adapter=MockRobotAdapter(obs, dist),
                planner=DeterministicRulePlanner(simulated_latency_ms=230.0),
                enable_recovery=False,
                enable_async_heartbeat=False,
            )
            arms["Arm_S_Sync"].append(h_s.run_episode(f"s_{tname}_{seed}", tname, seed, goal, ["pick", "place"]))

            # Arm A: Async 50 Hz, no recovery
            h_a = RoboHarness(
                adapter=MockRobotAdapter(obs, dist),
                planner=DeterministicRulePlanner(simulated_latency_ms=20.0),
                enable_recovery=False,
                enable_async_heartbeat=True,
            )
            arms["Arm_A_AsyncNoRec"].append(h_a.run_episode(f"a_{tname}_{seed}", tname, seed, goal, ["pick", "place"]))

            # Arm B: Async 50 Hz + Recovery
            h_b = RoboHarness(
                adapter=MockRobotAdapter(obs, dist),
                planner=DeterministicRulePlanner(simulated_latency_ms=20.0),
                enable_recovery=True,
                enable_async_heartbeat=True,
            )
            arms["Arm_B_Recovery"].append(h_b.run_episode(f"b_{tname}_{seed}", tname, seed, goal, ["pick", "place"]))

            # Arm C: Async 50 Hz + Recovery + Frozen EpisodicMemory
            h_c = RoboHarness(
                adapter=MockRobotAdapter(obs, dist),
                planner=DeterministicRulePlanner(simulated_latency_ms=20.0),
                memory=memory,
                enable_recovery=True,
                enable_async_heartbeat=True,
            )
            arms["Arm_C_FrozenMem"].append(h_c.run_episode(f"c_{tname}_{seed}", tname, seed, goal, ["pick", "place"]))

    report = {
        "protocol": "Offline CI Unified RoboHarness Check (N=12 Unseen, 4 task families)",
        "summaries": {k: summarize_outcomes(k, v) for k, v in arms.items()},
        "mcnemar_A_vs_B": exact_mcnemar_pvalue(
            [o.physical_success for o in arms["Arm_A_AsyncNoRec"]],
            [o.physical_success for o in arms["Arm_B_Recovery"]],
        ),
        "mcnemar_S_vs_B": exact_mcnemar_pvalue(
            [o.physical_success for o in arms["Arm_S_Sync"]],
            [o.physical_success for o in arms["Arm_B_Recovery"]],
        ),
        "frozen_memory_lessons": len(memory.entries),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    # Hard CI assertions
    assert report["summaries"]["Arm_S_Sync"]["sr_pct"] == 0.0, "Sync mode should trip watchdog!"
    assert report["summaries"]["Arm_A_AsyncNoRec"]["sr_pct"] < 50.0
    assert report["summaries"]["Arm_B_Recovery"]["sr_pct"] == 100.0
    assert report["summaries"]["Arm_C_FrozenMem"]["sr_pct"] == 100.0
    assert report["summaries"]["Arm_C_FrozenMem"]["avg_recoveries"] < report["summaries"]["Arm_B_Recovery"]["avg_recoveries"]
    print("CI_ABLATION_PASS")


if __name__ == "__main__":
    main()
