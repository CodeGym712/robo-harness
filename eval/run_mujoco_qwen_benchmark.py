#!/usr/bin/env python3
"""Real Physics (MuJoCo 3.3) + Real OpenAI-Compatible LLM API (Qwen / DeepSeek) 3-Arm Benchmark.

Strict Zero-Oracle protocol:
  - `check_physical_success_offline()` is ONLY called after episode termination for scoring.
  - `EpisodicMemory.freeze()` is called before evaluating Unseen seeds (zero test-set leakage).
  - Measures real physical SR, real LLM P50/P95 latency, real tokens, and SafetyArbiter interventions.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robo_harness.agent_loop import ContextCompressor, TraceLogger
from robo_harness.memory import EpisodicMemory, LessonEntry
from robo_harness.monitor_recovery import ExecutionMonitor, ForwardRecoveryHandler
from robo_harness.mujoco_adapter import MuJoCoTabletopAdapter
from robo_harness.safety_arbiter import SafetyArbiter
from robo_harness.schemas import ToolCall, ToolResult


SYSTEM_PROMPT = """You are a Robotics Agent Harness controller operating a 3-DOF MuJoCo tabletop robot.
Reply with ONLY a single valid JSON object (no markdown, no extra text):
{"tool_name": "run_skill" | "safe_recover", "arguments": {...}}

Available tools:
1. run_skill: arguments = {
     "skill_name": "pick" | "place",
     "target_pose": [x, y, z],
     "speed_scale": float in [0.2, 1.0]
   }
   - Execute "pick" first if "pick" is in state_summary.pending; then execute "place".
   - Choose target_pose [x, y, z] and speed_scale based on scene_hint, recent_window faults, and retrieved_lessons.
2. safe_recover: arguments = {"mode": "retract" | "home"}
"""


class LiveOpenAIHTTPPlanner:
    """Real OpenAI-compatible HTTP planner (Qwen vLLM / DeepSeek / OpenAI) with latency & token telemetry."""

    def __init__(self, endpoint: str, model: str, api_key: str, timeout_s: float = 60.0):
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.latencies_ms: list[float] = []
        self.prompt_tokens: list[int] = []
        self.completion_tokens: list[int] = []
        self.parse_fallbacks: int = 0

    def select_tool(self, context: dict[str, Any], step_idx: int) -> tuple[ToolCall, str]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            "temperature": 0.0,
            "max_tokens": 160,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        }
        raw_req = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=raw_req,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with self.opener.open(req, timeout=self.timeout_s) as resp:
            reply = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.perf_counter() - t0) * 1000.0

        raw = str(reply["choices"][0]["message"]["content"]).strip()
        usage = reply.get("usage") or {}
        self.latencies_ms.append(dt_ms)
        self.prompt_tokens.append(int(usage.get("prompt_tokens", 0)))
        self.completion_tokens.append(int(usage.get("completion_tokens", 0)))

        parsed = None
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None

        if not isinstance(parsed, dict) or "tool_name" not in parsed:
            self.parse_fallbacks += 1
            pending = context["state_summary"]["pending"]
            parsed = {"tool_name": "run_skill", "arguments": {"skill_name": pending[0] if pending else "place", "speed_scale": 0.6}}

        return (
            ToolCall(
                call_id=f"llm_{step_idx}",
                tool_name=str(parsed.get("tool_name", "")),
                arguments=dict(parsed.get("arguments") or {}),
                step_idx=step_idx,
            ),
            raw,
        )


def run_single_episode(
    ep_id: str,
    seed: int,
    task_family: str,
    with_obstacle: bool,
    low_friction: bool,
    planner: LiveOpenAIHTTPPlanner,
    enable_harness: bool,
    memory: EpisodicMemory | None,
    trace_logger: TraceLogger,
    max_turns: int = 8,
) -> dict[str, Any]:
    env = MuJoCoTabletopAdapter(
        seed=seed,
        task_family=task_family,
        with_obstacle=with_obstacle,
        low_friction=low_friction,
    )
    arbiter = SafetyArbiter()
    monitor = ExecutionMonitor()
    recovery = ForwardRecoveryHandler(max_recoveries_per_episode=3)
    compressor = ContextCompressor(window_size=3)

    completed: list[str] = []
    pending = ["pick", "place"]
    recent: list[dict[str, Any]] = []
    clamped_cnt = 0
    blocked_cnt = 0
    fault_sig: str | None = None
    turns_used = 0

    for turn in range(1, max_turns + 1):
        if not pending:
            break
        turns_used = turn
        tel = env.get_telemetry()
        lessons = memory.retrieve(task_family, fault_sig) if memory is not None else []
        ctx = compressor.build_context(
            goal=f"Pick the block and place it onto target_zone_xy ({task_family})",
            completed_steps=completed,
            pending_steps=pending,
            telemetry=tel,
            lessons=lessons,
            recent_history=recent,
        )
        ctx["scene_hint"] = env.get_scene_hint()

        call, raw_llm = planner.select_tool(ctx, turn)
        dec = arbiter.check(call, tel)
        if dec.status == "clamped":
            clamped_cnt += 1
        if not dec.allowed:
            blocked_cnt += 1
            recent.append({"turn": turn, "call": call.tool_name, "blocked": dec.reason})
            trace_logger.log({"ep": ep_id, "turn": turn, "raw": raw_llm, "blocked": dec.reason})
            if enable_harness and recovery.can_recover():
                recovery.recover(env, monitor.diagnose(ToolResult(call.call_id, False, dec.reason, dec.reason, 0.0, tel), tel))
                fault_sig = dec.reason
                continue
            break

        args = dec.sanitized_args or call.arguments
        if call.tool_name == "run_skill":
            res = env.run_skill(
                skill_name=str(args.get("skill_name", pending[0])),
                target_pose=args.get("target_pose"),
                speed_scale=float(args.get("speed_scale", 0.65)),
                timeout_s=float(args.get("timeout_s", 5.0)),
            )
        elif call.tool_name == "safe_recover":
            res = env.safe_recover(str(args.get("mode", "retract")))
        else:
            res = ToolResult(call.call_id, True, None, "read_ok", 0.1, tel)

        diag = monitor.diagnose(res, tel)
        trace_logger.log(
            {
                "ep": ep_id,
                "turn": turn,
                "tool": call.tool_name,
                "args": args,
                "arbiter": dec.status,
                "ok": res.ok,
                "fault": diag.fault_type,
                "msg": res.message,
            }
        )

        if res.ok and diag.fault_type == "NONE" and call.tool_name == "run_skill":
            sk = str(args.get("skill_name", ""))
            if sk in pending:
                pending.remove(sk)
                completed.append(sk)
            recent.append({"turn": turn, "skill": sk, "status": "ok"})
        elif not res.ok or diag.fault_type != "NONE":
            fault_sig = diag.fault_type
            recent.append({"turn": turn, "skill": args.get("skill_name"), "fault": diag.fault_type, "msg": res.message})
            if enable_harness:
                # Non-monotonic drop recovery: if block slipped during place, re-queue pick
                if diag.fault_type == "SLIP" and "pick" not in pending:
                    pending.insert(0, "pick")
                    if "pick" in completed:
                        completed.remove("pick")
                rec_res = recovery.recover(env, diag)
                if not rec_res.ok:
                    break
            else:
                break

    phys_ok = env.check_physical_success_offline()
    if phys_ok and fault_sig and memory is not None:
        hint = "Lift transit_z >= 0.28 to clear obstacles and use speed_scale=0.35 on low-friction blocks."
        memory.record_lesson(LessonEntry(task_family, fault_sig, hint, recommended_speed_scale=0.35))

    return {
        "ep_id": ep_id,
        "task_family": task_family,
        "seed": seed,
        "physical_success": phys_ok,
        "turns": turns_used,
        "recoveries": recovery.used_recoveries,
        "clamped": clamped_cnt,
        "blocked": blocked_cnt,
        "last_fault": fault_sig or "NONE",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=os.environ.get("OPENAI_API_BASE", "https://api.deepseek.com/v1/chat/completions"))
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "deepseek-chat"))
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/mujoco_llm_v05"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key and args.api_key_file and Path(args.api_key_file).exists():
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
    if not api_key:
        raise RuntimeError("Missing API key: set OPENAI_API_KEY or pass --api-key-file.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    planner = LiveOpenAIHTTPPlanner(args.endpoint, args.model, api_key)

    seen_specs = [
        (101, "standard_transfer", False, False),
        (102, "obstacle_transfer", True, False),
        (103, "low_friction_pick", False, True),
        (104, "obstacle_low_friction", True, True),
    ]
    unseen_specs = [
        (201, "standard_transfer", False, False),
        (202, "standard_transfer", False, False),
        (203, "obstacle_transfer", True, False),
        (204, "obstacle_transfer", True, False),
        (205, "obstacle_transfer", True, False),
        (206, "low_friction_pick", False, True),
        (207, "low_friction_pick", False, True),
        (208, "low_friction_pick", False, True),
        (209, "obstacle_low_friction", True, True),
        (210, "obstacle_low_friction", True, True),
        (211, "obstacle_low_friction", True, True),
        (212, "obstacle_low_friction", True, True),
    ]
    if args.smoke:
        seen_specs = seen_specs[:1]
        unseen_specs = unseen_specs[:2]

    trace = TraceLogger(args.out_dir / "traces_mujoco_qwen_v05.jsonl")

    def run_arm(arm_name: str, specs: list[tuple[int, str, bool, bool]], enable_harness: bool, mem: EpisodicMemory | None):
        rows = []
        for idx, (seed, fam, obs, fric) in enumerate(specs):
            r = run_single_episode(f"{arm_name}_ep{idx}", seed, fam, obs, fric, planner, enable_harness, mem, trace)
            rows.append(r)
            print(f"[{arm_name}] ep{idx:02d} ({fam}, seed={seed}): phys_ok={r['physical_success']} turns={r['turns']} rec={r['recoveries']} clamp={r['clamped']} fault={r['last_fault']}", flush=True)
        n = len(rows)
        return {
            "arm": arm_name,
            "n": n,
            "sr": round(sum(1 for r in rows if r["physical_success"]) / n * 100.0, 1),
            "avg_turns": round(sum(r["turns"] for r in rows) / n, 2),
            "avg_recoveries": round(sum(r["recoveries"] for r in rows) / n, 2),
            "clamped_total": sum(r["clamped"] for r in rows),
            "blocked_total": sum(r["blocked"] for r in rows),
            "episodes": rows,
        }

    res_a = run_arm("ArmA_Bare_LLM", unseen_specs, enable_harness=False, mem=None)
    res_b = run_arm("ArmB_Harness_Monitor_Recovery", unseen_specs, enable_harness=True, mem=None)

    mem = EpisodicMemory(store_path=args.out_dir / "episodic_memory_seen.jsonl")
    run_arm("Seen_Distill", seen_specs, enable_harness=True, mem=mem)
    mem.freeze()
    res_c = run_arm("ArmC_FrozenMemory_Unseen", unseen_specs, enable_harness=True, mem=mem)

    lats = sorted(planner.latencies_ms)
    p50 = statistics.median(lats) if lats else 0.0
    p95 = lats[int(0.95 * (len(lats) - 1))] if lats else 0.0

    summary = {
        "model": args.model,
        "simulator": "MuJoCo 3.3.0 (rigid-body gravity=-9.81, friction, obstacle contact)",
        "llm_calls": len(lats),
        "p50_latency_ms": round(p50, 1),
        "p95_latency_ms": round(p95, 1),
        "avg_prompt_tokens": round(sum(planner.prompt_tokens) / max(1, len(planner.prompt_tokens)), 1),
        "avg_completion_tokens": round(sum(planner.completion_tokens) / max(1, len(planner.completion_tokens)), 1),
        "parse_fallbacks": planner.parse_fallbacks,
        "distilled_lessons": len(mem.entries),
        "arms": [res_a, res_b, res_c],
    }

    out_json = args.out_dir / "results_mujoco_qwen_v05.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== REAL MUJOCO 3.3 + LIVE QWEN API BENCHMARK SUMMARY ===", flush=True)
    print(f"Model={args.model} | Calls={len(lats)} | P50={p50:.1f}ms | P95={p95:.1f}ms | AvgPrompt={summary['avg_prompt_tokens']} tok | AvgComp={summary['avg_completion_tokens']} tok | ParseFallbacks={planner.parse_fallbacks}", flush=True)
    print("| Arm | Unseen N | Physical SR | Avg Turns | Avg Recoveries | Clamped | Blocked |", flush=True)
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |", flush=True)
    for r in (res_a, res_b, res_c):
        print(f"| {r['arm']} | {r['n']} | **{r['sr']:.1f}%** | {r['avg_turns']:.2f} | {r['avg_recoveries']:.2f} | {r['clamped_total']} | {r['blocked_total']} |", flush=True)


if __name__ == "__main__":
    main()
