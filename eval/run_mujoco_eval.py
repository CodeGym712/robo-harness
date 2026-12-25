"""Real MuJoCo 3.x + Live LLM API N=36 Unseen Benchmark using Unified RoboHarness.

All 4 comparative arms execute through the EXACT SAME `RoboHarness` runtime:
  - Arm S (Sync Blocking + LLM): `enable_async_heartbeat=False`, `enable_recovery=False`
    -> Demonstrates real Watchdog failure (`obs_age_ms > 200 ms`) when LLM HTTP takes ~400 ms.
  - Arm A (Async 50 Hz + LLM Baseline): `enable_async_heartbeat=True`, `enable_recovery=False`
    -> Survives Watchdog, solves standard tasks, fails rigid obstacle collision & external impulse.
  - Arm B (Async 50 Hz + Safety + Monitor + Non-Monotonic Recovery): `enable_recovery=True`
    -> Recovers online from obstacle STALL and real `xfrc_applied` mid-transit SLIP (re-pick + re-place).
  - Arm C (Arm B + Frozen Feature-Based EpisodicMemory):
    -> Memory learned ONLY on disjoint Seen seeds (0..5) with Seen phrasings, then `memory.freeze()`,
       then evaluated zero-leakage on Unseen seeds (100..135) with Unseen phrasings.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robo_harness.adapters.mujoco_env import MuJoCoTabletopAdapter
from robo_harness.policies import DeterministicRulePlanner, OpenAICompatiblePlanner
from robo_harness.runtime import RoboHarness
from robo_harness.telemetry import EpisodicMemory, RolloutStore, exact_mcnemar_pvalue, summarize_outcomes


SEEN_TASKS = [
    ("seen_obstacle", "Pick the orange block and move it over the table barrier to the target", True, False, [0, 1, 2]),
    ("seen_disturb", "Grasp the block and carry it across the disturbance area to the goal", False, True, [3, 4, 5]),
]

# 4 task families x 9 unseen seeds = N=36 strictly disjoint unseen episodes
UNSEEN_FAMILIES = [
    ("standard", "Deliver the tabletop cube from the left pickup spot to the green destination zone", False, False, list(range(100, 109))),
    ("obstacle", "Transport the cargo block past the central red divider onto the green landing pad", True, False, list(range(109, 118))),
    ("impulse_disturb", "Transfer the cube through an external disturbance corridor onto the green target", False, True, list(range(118, 127))),
    ("obstacle_and_impulse", "Clear the rigid divider and complete delivery despite mid-transit external knock", True, True, list(range(127, 136))),
]


def _resolve_api_key(api_key_file: str) -> str:
    if api_key_file:
        return Path(api_key_file).read_text(encoding="utf-8").strip()
    return os.environ.get("OPENAI_API_KEY", "").strip()


def _make_planner(args: argparse.Namespace, api_key: str):
    if args.offline_rule_smoke:
        return DeterministicRulePlanner(simulated_latency_ms=230.0)
    return OpenAICompatiblePlanner(
        endpoint=args.endpoint,
        model=args.model,
        api_key=api_key,
        disable_thinking=not args.enable_thinking,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RoboHarness v1.0 Real MuJoCo + Live LLM N=36 Benchmark")
    parser.add_argument("--endpoint", default="https://api.deepseek.com/v1/chat/completions")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--api-key-file", default="")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--seeds-per-family", type=int, default=9, help="9 -> N=36 total unseen episodes")
    parser.add_argument("--offline-rule-smoke", action="store_true", help="Use rule planner with 230ms latency for pure MuJoCo smoke")
    parser.add_argument("--out-dir", default=str(ROOT / "results"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_full_path = out_dir / "traces_v1.jsonl"
    if trace_full_path.exists():
        trace_full_path.unlink()

    api_key = "" if args.offline_rule_smoke else _resolve_api_key(args.api_key_file)
    if not args.offline_rule_smoke and not api_key:
        raise SystemExit("ERROR: Provide OPENAI_API_KEY env var or --api-key-file for live LLM evaluation.")

    planner = _make_planner(args, api_key)
    store = RolloutStore(trace_path=trace_full_path)

    t_start = time.perf_counter()

    # Phase 1: Train EpisodicMemory ONLY on Seen seeds (0..5), then freeze()
    memory = EpisodicMemory(store_path=out_dir / "learned_lessons_v1.jsonl")
    memory.entries.clear()
    seen_outcomes = []
    for tname, goal, obs, dist, seeds in SEEN_TASKS:
        for seed in seeds[: max(1, min(len(seeds), args.seeds_per_family))]:
            adapter = MuJoCoTabletopAdapter(seed=seed, with_obstacle=obs, external_disturbance=dist)
            harness = RoboHarness(
                adapter=adapter,
                planner=planner,
                memory=memory,
                store=store,
                enable_recovery=True,
                enable_async_heartbeat=True,
            )
            seen_outcomes.append(harness.run_episode(f"seen_{tname}_s{seed}", tname, seed, goal, ["pick", "place"]))
    memory.freeze()
    print(f"[Phase 1 Seen] episodes={len(seen_outcomes)} learned_lessons={len(memory.entries)} frozen={memory.frozen}", flush=True)

    # Phase 2: Evaluate all 4 paired arms on strictly disjoint Unseen seeds
    arm_specs = [
        ("Arm_S_SyncBlocking", False, False, None),
        ("Arm_A_AsyncNoRecovery", True, False, None),
        ("Arm_B_AsyncRecovery", True, True, None),
        ("Arm_C_AsyncRecoveryMem", True, True, memory),
    ]
    arm_outcomes: dict[str, list] = {name: [] for name, _, _, _ in arm_specs}
    by_family: dict[str, dict[str, list]] = {fam: {name: [] for name, _, _, _ in arm_specs} for fam, _, _, _, _ in UNSEEN_FAMILIES}
    sample_episode_ids: set[str] = set()

    for fam, goal, obs, dist, all_seeds in UNSEEN_FAMILIES:
        seeds = all_seeds[: args.seeds_per_family]
        for idx, seed in enumerate(seeds):
            for arm_name, use_async, use_rec, mem_ref in arm_specs:
                ep_id = f"{arm_name}__{fam}__s{seed}"
                if idx == 0:
                    sample_episode_ids.add(ep_id)
                adapter = MuJoCoTabletopAdapter(seed=seed, with_obstacle=obs, external_disturbance=dist)
                harness = RoboHarness(
                    adapter=adapter,
                    planner=planner,
                    memory=mem_ref,
                    store=store,
                    enable_recovery=use_rec,
                    enable_async_heartbeat=use_async,
                )
                out = harness.run_episode(ep_id, fam, seed, goal, ["pick", "place"])
                arm_outcomes[arm_name].append(out)
                by_family[fam][arm_name].append(out)
        fam_line = " | ".join(
            f"{a}:{sum(o.physical_success for o in by_family[fam][a])}/{len(seeds)}"
            for a, _, _, _ in arm_specs
        )
        print(f"[Family {fam}] {fam_line}", flush=True)

    elapsed_s = round(time.perf_counter() - t_start, 1)

    summaries = {a: summarize_outcomes(a, arm_outcomes[a]) for a, _, _, _ in arm_specs}
    family_breakdown: dict[str, Any] = {}
    for fam, _, _, _, _ in UNSEEN_FAMILIES:
        family_breakdown[fam] = {
            a: {
                "n": len(by_family[fam][a]),
                "success": sum(o.physical_success for o in by_family[fam][a]),
                "sr_pct": round(sum(o.physical_success for o in by_family[fam][a]) / max(1, len(by_family[fam][a])) * 100.0, 1),
                "avg_turns": round(sum(o.turns for o in by_family[fam][a]) / max(1, len(by_family[fam][a])), 2),
                "avg_recoveries": round(sum(o.recoveries for o in by_family[fam][a]) / max(1, len(by_family[fam][a])), 2),
            }
            for a, _, _, _ in arm_specs
        }

    paired_tests = {
        "S_vs_A": exact_mcnemar_pvalue(
            [o.physical_success for o in arm_outcomes["Arm_S_SyncBlocking"]],
            [o.physical_success for o in arm_outcomes["Arm_A_AsyncNoRecovery"]],
        ),
        "A_vs_B": exact_mcnemar_pvalue(
            [o.physical_success for o in arm_outcomes["Arm_A_AsyncNoRecovery"]],
            [o.physical_success for o in arm_outcomes["Arm_B_AsyncRecovery"]],
        ),
        "A_vs_C": exact_mcnemar_pvalue(
            [o.physical_success for o in arm_outcomes["Arm_A_AsyncNoRecovery"]],
            [o.physical_success for o in arm_outcomes["Arm_C_AsyncRecoveryMem"]],
        ),
        "B_vs_C": exact_mcnemar_pvalue(
            [o.physical_success for o in arm_outcomes["Arm_B_AsyncRecovery"]],
            [o.physical_success for o in arm_outcomes["Arm_C_AsyncRecoveryMem"]],
        ),
    }

    report = {
        "benchmark": "RoboHarness v1.0 Real MuJoCo 3.x + Live LLM Evaluation",
        "model": "DeterministicRulePlanner(230ms)" if args.offline_rule_smoke else args.model,
        "physics_engine": "MuJoCo 3.x (pure Newtonian dynamics, constant grip force, real xfrc_applied impulse)",
        "unseen_n_per_arm": len(arm_outcomes["Arm_A_AsyncNoRecovery"]),
        "seen_episodes": len(seen_outcomes),
        "frozen_lessons_count": len(memory.entries),
        "parse_fallbacks": getattr(planner, "parse_fallbacks", 0),
        "elapsed_seconds": elapsed_s,
        "summaries": summaries,
        "family_breakdown": family_breakdown,
        "paired_mcnemar": paired_tests,
    }

    results_path = out_dir / "results_mujoco_v1.json"
    results_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export compact sample traces (1 episode per family x arm = 16 episodes) for HTML viewer
    sample_path = out_dir / "traces_v1_sample.jsonl"
    with trace_full_path.open("r", encoding="utf-8") as fin, sample_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            if rec.get("episode_id") in sample_episode_ids:
                fout.write(line)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved: {results_path} and {sample_path}", flush=True)


if __name__ == "__main__":
    main()
