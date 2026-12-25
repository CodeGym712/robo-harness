"""Audit-Hardened Real MuJoCo 3.x + Live LLM N=40 Benchmark (5 Disjoint Stress Families).

Eliminates every benchmark loophole:
  1. Verifies & logs the ACTUAL `served_model` returned by the inference server (`reply["model"]`).
  2. MuJoCo strictly executes LLM-commanded `(x, y, z)` (zero secret coordinate teleportation!).
  3. Zero future-disturbance oracle flags in `inspect_scene()` (only visually observable geometry + sensor noise).
  4. Variable obstacle heights (`0.13m - 0.21m`), noisy perception (`±1.6 cm`), and an `extreme_combo`
     stress family (tall obstacle + noisy perception + up to 2 lateral-scatter external impulses) that
     genuinely probes bounded recovery limits rather than saturating at an artificial 100%.
  5. EpisodicMemory learns strictly from empirical winning TraceSpan parameters (zero hardcoded hints!).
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


# Phase 1: Strictly disjoint Seen warm-up seeds (0..5)
SEEN_SPECS = [
    # (name, goal, with_obs, obs_h_range, dist_count, noise_std, strong_scatter, seeds)
    ("seen_var_obstacle", "Pick the orange block and carry it over the barrier to the target", True, (0.17, 0.21), 0, 0.002, False, [0, 1, 2]),
    ("seen_impulse", "Grasp the block and move it cleanly to the destination pad", False, (0.14, 0.16), 1, 0.002, False, [3, 4, 5]),
]

# Phase 2: 5 strictly disjoint Unseen stress families x 8 seeds = N=40 paired episodes/arm (seeds 100..139)
UNSEEN_FAMILIES = [
    ("standard", "Deliver the tabletop cube from the pickup spot to the green destination zone", False, (0.14, 0.16), 0, 0.002, False, list(range(100, 108))),
    ("var_obstacle", "Transport the cargo block past the central red divider onto the green landing pad", True, (0.14, 0.21), 0, 0.002, False, list(range(108, 116))),
    ("impulse_disturb", "Transfer the cube smoothly across the workbench onto the green target", False, (0.14, 0.16), 1, 0.002, False, list(range(116, 124))),
    ("noisy_perception", "Locate the block under camera jitter and deliver it over the divider to the pad", True, (0.14, 0.19), 0, 0.015, False, list(range(124, 132))),
    ("extreme_combo", "Complete cargo delivery over a tall barrier under sensor jitter and repeated knocks", True, (0.17, 0.21), 2, 0.014, True, list(range(132, 140))),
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
    parser = argparse.ArgumentParser(description="RoboHarness v1.1 Audit-Hardened Real MuJoCo + Live LLM Benchmark")
    parser.add_argument("--endpoint", default="https://api.deepseek.com/v1/chat/completions")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--api-key-file", default="")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--seeds-per-family", type=int, default=8, help="8 -> N=40 total unseen episodes/arm")
    parser.add_argument("--offline-rule-smoke", action="store_true")
    parser.add_argument("--out-dir", default=str(ROOT / "results"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_full_path = out_dir / "traces_v11.jsonl"
    if trace_full_path.exists():
        trace_full_path.unlink()

    api_key = "" if args.offline_rule_smoke else _resolve_api_key(args.api_key_file)
    if not args.offline_rule_smoke and not api_key:
        raise SystemExit("ERROR: Provide OPENAI_API_KEY env var or --api-key-file.")

    planner = _make_planner(args, api_key)
    store = RolloutStore(trace_path=trace_full_path)
    t_start = time.perf_counter()

    # Phase 1: Train EpisodicMemory strictly on Seen seeds (0..5), then freeze()
    memory = EpisodicMemory(store_path=out_dir / "learned_lessons_v11.jsonl")
    memory.entries.clear()
    seen_outcomes = []
    for tname, goal, obs, oh_range, dcnt, nstd, scatter, seeds in SEEN_SPECS:
        for seed in seeds[: max(1, min(len(seeds), args.seeds_per_family))]:
            adapter = MuJoCoTabletopAdapter(
                seed=seed,
                with_obstacle=obs,
                obstacle_height_range=oh_range,
                disturbance_count=dcnt,
                perception_noise_std=nstd,
                strong_lateral_scatter=scatter,
            )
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
    by_family: dict[str, dict[str, list]] = {fam: {name: [] for name, _, _, _ in arm_specs} for fam, *_ in UNSEEN_FAMILIES}
    sample_episode_ids: set[str] = set()
    sample_geometries: dict[str, Any] = {}

    for fam, goal, obs, oh_range, dcnt, nstd, scatter, all_seeds in UNSEEN_FAMILIES:
        seeds = all_seeds[: args.seeds_per_family]
        for idx, seed in enumerate(seeds):
            for arm_name, use_async, use_rec, mem_ref in arm_specs:
                ep_id = f"{arm_name}__{fam}__s{seed}"
                adapter = MuJoCoTabletopAdapter(
                    seed=seed,
                    with_obstacle=obs,
                    obstacle_height_range=oh_range,
                    disturbance_count=dcnt,
                    perception_noise_std=nstd,
                    strong_lateral_scatter=scatter,
                )
                init_geom = adapter.get_offline_debug_geometry()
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
                if idx == 0:
                    sample_episode_ids.add(ep_id)
                    sample_geometries[ep_id] = {
                        "initial": init_geom,
                        "final": adapter.get_offline_debug_geometry(),
                        "physical_success": out.physical_success,
                        "failure_class": out.failure_class,
                    }
        fam_line = " | ".join(
            f"{a}:{sum(o.physical_success for o in by_family[fam][a])}/{len(seeds)}"
            for a, _, _, _ in arm_specs
        )
        print(f"[Family {fam}] {fam_line}", flush=True)

    elapsed_s = round(time.perf_counter() - t_start, 1)
    summaries = {a: summarize_outcomes(a, arm_outcomes[a]) for a, _, _, _ in arm_specs}
    family_breakdown: dict[str, Any] = {}
    for fam, *_ in UNSEEN_FAMILIES:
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

    served_models = sorted(getattr(planner, "served_models_seen", {"DeterministicRulePlanner"}))
    report = {
        "benchmark": "RoboHarness v1.1 Audit-Hardened Real MuJoCo 3.x + Live LLM Evaluation",
        "requested_model": "DeterministicRulePlanner(230ms)" if args.offline_rule_smoke else args.model,
        "served_models_verified": served_models,
        "physics_engine": "MuJoCo 3.x (LLM-commanded XY/Z, constant grip, variable 0.14-0.21m obstacle, Gaussian perception noise, real xfrc_applied impulses)",
        "unseen_n_per_arm": len(arm_outcomes["Arm_A_AsyncNoRecovery"]),
        "seen_episodes": len(seen_outcomes),
        "frozen_lessons_count": len(memory.entries),
        "parse_fallbacks": getattr(planner, "parse_fallbacks", 0),
        "elapsed_seconds": elapsed_s,
        "summaries": summaries,
        "family_breakdown": family_breakdown,
        "paired_mcnemar": paired_tests,
    }

    results_path = out_dir / "results_mujoco_v11.json"
    results_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    geom_path = out_dir / "sample_geometries_v11.json"
    geom_path.write_text(json.dumps(sample_geometries, indent=2, ensure_ascii=False), encoding="utf-8")

    sample_path = out_dir / "traces_v11_sample.jsonl"
    with trace_full_path.open("r", encoding="utf-8") as fin, sample_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            if rec.get("episode_id") in sample_episode_ids:
                fout.write(line)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved: {results_path}, {sample_path}, {geom_path}", flush=True)


if __name__ == "__main__":
    main()
