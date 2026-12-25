# RoboHarness v1.0

**Dual-Rate Safety-Bounded Embodied Agent Harness** with a Spec-Compliant **MCP `stdio` JSON-RPC 2.0 Server**, **50 Hz `AsyncProgramHost` Watchdog Isolation**, **Pure-Physics MuJoCo 3.x Evaluation**, and **Frozen Feature-Based Episodic Memory**.

[![CI](https://github.com/CodeGym712/robo-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/CodeGym712/robo-harness/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Zero Core Deps](https://img.shields.io/badge/Core_Dependencies-stdlib_only-22c55e)
![MCP](https://img.shields.io/badge/MCP-JSON--RPC_2.0_stdio-0ea5e9)

> **Interactive Trace Replay Dashboard (16 Live MuJoCo + Qwen3.8-27B Episodes):**
> [https://codegym712.github.io/robo-harness-trace.html](https://codegym712.github.io/robo-harness-trace.html) (or open [`docs/trace_replay_demo.html`](docs/trace_replay_demo.html) locally)

---

## Why RoboHarness v1.0?

Standard LLM tool-use loops break immediately on physical robots for three concrete systems reasons:
1. **Control-Rate vs. Planning-Rate Mismatch**: A live LLM API call takes `~400–600 ms`, which freezes a synchronous control loop and trips standard `200 ms` robot safety watchdogs (`obs_age_ms > 200 ms`).
2. **Unbounded Tool Calls & Physical Faults**: LLMs emit out-of-bounds poses/speeds, ignore rigid obstacle collisions (`STALL`), and fail to re-queue prior steps after mid-transit object drops (`SLIP`).
3. **Evaluation Leakage & Fragile Memory**: Task-name-keyed memory does not generalize to unseen instructions and leaks test-time experience unless explicitly frozen.

**Architectural References** (clean-room modular design):
- **Policy-Host Contract & Bounded Execution** inspired by [`google-research/x-as-policies`](https://github.com/google-research/x-as-policies) (`X-Harness`): single-source-of-truth `RoboHarness` runtime shared across CLI, CI, MCP, and MuJoCo evaluations.
- **Structured Rollout Telemetry & Offline Replay** inspired by [`microsoft/agent-lightning`](https://github.com/microsoft/agent-lightning): append-only JSONL `RolloutStore` (`TraceSpan`) + standalone HTML Trace Replay Dashboard.
- **Standardized Robot Tool Interface** inspired by [`robotmcp/ros-mcp-server`](https://github.com/robotmcp/ros-mcp-server): runnable `python -m robo_harness.mcp.server` implementing MCP `2025-06-18` `stdio` JSON-RPC 2.0 (`initialize`, `notifications/initialized`, `tools/list`, `tools/call` with `SafetyArbiter` enforcement).

---

## Architecture

```
                         ┌───────────────────────────────────────────────┐
                         │  LLM Policy (Qwen / DeepSeek / OpenAI API)    │
                         │  ~2 Hz HTTP JSON Tool Calling (430ms P50)     │
                         └───────────────────────┬───────────────────────┘
                                                 │ ContextCompressor (Goal + Summary + K=3 Window)
                                                 │ + Frozen Feature/Jaccard EpisodicMemory
                                                 ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│  Unified RoboHarness Runtime (src/robo_harness/runtime/harness.py)                              │
│                                                                                                 │
│  [1] 5-Layer SafetyArbiter  ──▶ Whitelist │ E-Stop │ 200ms Watchdog │ Pose/Speed Clamp │ Loop   │
│  [2] ExecutionMonitor       ──▶ Diagnoses STALL / SLIP / WATCHDOG / HZ_DROP                     │
│  [3] Non-Monotonic Recovery ──▶ Retract + Re-queue `pick` on mid-transit SLIP (bounded budget)  │
│  [4] RolloutStore (JSONL)   ──▶ Emits TraceSpan per turn (args, arbiter, latency, obs_age, eef) │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │ Thread-Safe Command & State Lock
                                                 ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│  Dual-Rate AsyncProgramHost (src/robo_harness/runtime/async_host.py)                            │
│  Background 50 Hz Heartbeat & Physics-Hold Thread (`step_idle()` every 20ms)                    │
│  Keeps `obs_age_ms <= 20ms` & `control_hz ~ 50Hz` continuously during ~430ms LLM HTTP waits     │
└──────────────┬─────────────────────────────────┬────────────────────────────────┬───────────────┘
               ▼                                 ▼                                ▼
  MuJoCoTabletopAdapter               UnitreeG1SDK2Adapter              MCPStdioServer (stdio)
  Pure Newtonian MuJoCo 3.x           Dual Joint Clamping +             python -m robo_harness.mcp.server
  Constant grip force (no cheats)     200ms Watchdog Damping            JSON-RPC 2.0 `tools/list|call`
  Real `xfrc_applied` knock impulse   (dry_run + SDK2 boundary)
```

---

## Verified Benchmark: Real MuJoCo 3.3 + Live `Qwen/Qwen3.8-27B-FP8` (`N = 36` Paired Unseen)

All 4 comparative arms execute through the **exact same `RoboHarness` runtime** on identical paired seeds (`100..135`, strictly disjoint from the `6` Seen warm-up seeds `0..5`) with **100% pure Newtonian MuJoCo physics** (constant grip command `0.032`, zero speed-based grip cheats, rigid `0.15 m` obstacle collision, genuine `-32 N` `data.xfrc_applied` external knock impulse during transit) and **zero LLM parse fallbacks (`ParseFallbacks = 0`)**:

| Arm | Unseen SR (`N=36`) | Wilson 95% CI | Avg Turns | Avg Recoveries | P50 / P95 LLM (ms) | Max `obs_age_ms` | Min Control Hz | Failure Taxonomy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Arm S** (Sync Blocking + LLM) | **0.0%** (0/36) | `[0.0%, 9.6%]` | 1.00 | 0.00 | 429.1 / 458.6 | **498.9 ms** (FAIL) | **2.0 Hz** | `F2_SAFETY_BLOCKED: 36` |
| **Arm A** (50 Hz Async, No Recovery) | **25.0%** (9/36) | `[13.8%, 41.1%]` | 2.00 | 0.00 | 430.2 / 492.6 | **19.9 ms** (OK) | **49.8 Hz** | `SUCCESS: 9, F4_STALL: 16, F5_SLIP: 11` |
| **Arm B** (+Safety + Monitor + Non-Monotonic Recovery) | **100.0%** (36/36) | `[90.4%, 100.0%]` | 3.50 | 1.00 | 433.1 / 484.0 | **20.1 ms** (OK) | **49.7 Hz** | `SUCCESS: 36` |
| **Arm C** (+Frozen Feature `EpisodicMemory`) | **100.0%** (36/36) | `[90.4%, 100.0%]` | **3.00** | **0.50 (-50%)** | 438.1 / 489.5 | **20.2 ms** (OK) | **49.7 Hz** | `SUCCESS: 36` |

### Exact Paired McNemar Tests & Per-Family Breakdown (`9` Unseen Seeds / Family)

- **Sync (`Arm S`) → 50 Hz Async (`Arm A`)**: `b_only = 9, a_only = 0`, **`p = 0.0039`** — eliminates 100% of Watchdog timeouts (`498.9 ms → 19.9 ms`, `2.0 Hz → 49.8 Hz`).
- **Async No-Recovery (`Arm A`) → Bounded Recovery (`Arm B`)**: `b_only = 27, a_only = 0`, **`p = 1.49 × 10^-8` (`< 1e-7`)** — recovers from both rigid obstacle stalls and mid-transit external impulses.
- **Online Recovery (`Arm B`) → + Frozen Memory (`Arm C`)**: slashes total recovery interventions by **50.0%** (`36 → 18`, `avg_recoveries: 1.00 → 0.50`) and eliminates **18/18 (100%)** unseen obstacle collisions zero-shot across unseen task phrasings.

| Task Family (`n = 9` / arm) | Arm S (Sync) | Arm A (Async NoRec) | Arm B (+Recovery) | Arm C (+Frozen Mem) |
| :--- | :---: | :---: | :---: | :---: |
| `standard` | 0/9 (0.0%) | 9/9 (100.0%) · 2.0t / 0.0r | 9/9 (100.0%) · 2.0t / 0.0r | 9/9 (100.0%) · 2.0t / 0.0r |
| `obstacle` (`0.15m` rigid divider) | 0/9 (0.0%) | 0/9 (0.0%) | 9/9 (100.0%) · 3.0t / 1.0r | **9/9 (100.0%) · 2.0t / 0.0r** |
| `impulse_disturb` (`-32N` `xfrc_applied`) | 0/9 (0.0%) | 0/9 (0.0%) | 9/9 (100.0%) · 4.0t / 1.0r | 9/9 (100.0%) · 4.0t / 1.0r |
| `obstacle_and_impulse` (combined stress) | 0/9 (0.0%) | 0/9 (0.0%) | 9/9 (100.0%) · 5.0t / 2.0r | **9/9 (100.0%) · 4.0t / 1.0r** |

*(Raw verified artifacts: [`results/results_mujoco_v1.json`](results/results_mujoco_v1.json), [`results/traces_v1_sample.jsonl`](results/traces_v1_sample.jsonl), [`results/learned_lessons_v1.jsonl`](results/learned_lessons_v1.jsonl).)*

---

## Repository Structure

```text
robo-harness/
├── src/robo_harness/
│   ├── contracts/          # Typed schemas + RobotAdapter Protocol + MCP ToolSpecs
│   ├── runtime/
│   │   ├── async_host.py   # 50 Hz Dual-Rate AsyncProgramHost (Watchdog isolation)
│   │   ├── safety_arbiter.py # 5-layer deterministic pre-execution SafetyArbiter
│   │   └── harness.py      # Single-source-of-truth RoboHarness FSM + Monitor + Compressor
│   ├── mcp/
│   │   └── server.py       # Spec-compliant MCP stdio JSON-RPC 2.0 server
│   ├── policies/           # OpenAI-compatible HTTP planner (Qwen/DeepSeek) + Rule planner
│   ├── adapters/
│   │   ├── mujoco_env.py   # Pure Newtonian MuJoCo 3.x manipulation adapter + RGB renderer
│   │   ├── g1_sdk2.py      # Unitree G1 SDK2 adapter (dual joint clamping + 200ms watchdog)
│   │   └── base.py         # Deterministic CPU MockRobotAdapter for fast CI
│   └── telemetry/
│       ├── store.py        # Feature/Jaccard EpisodicMemory (`freeze()`) + JSONL RolloutStore
│       └── taxonomy.py     # 7-class failure taxonomy, Wilson 95% CI, exact paired McNemar
├── tests/
│   └── test_v1_architecture.py  # 11 tests: Safety, 50Hz Async vs Sync, real subprocess MCP stdio, G1
├── eval/
│   ├── run_ci_ablation.py       # Zero-dep offline CI benchmark via Unified RoboHarness
│   └── run_mujoco_eval.py       # Real MuJoCo 3.x + Live LLM N=36 paired benchmark
├── tools/
│   └── render_trace_html.py     # Standalone HTML Trace Replay & Diagnostic Dashboard generator
├── docs/
│   └── trace_replay_demo.html   # Interactive replay of 16 real MuJoCo + Qwen3.8-27B episodes
└── results/                     # Verified N=36 JSON results, sample JSONL traces, frozen lessons
```

---

## Quickstart

### 1. Run Unit & Integration Tests (Zero External Dependencies)
Verifies the 5-layer `SafetyArbiter`, Sync vs. 50 Hz Async Watchdog isolation, real `subprocess` MCP `stdio` JSON-RPC 2.0 handshake, feature-based `EpisodicMemory` generalization + `freeze()`, and Unitree G1 clamping/watchdog:
```bash
python -m unittest discover -s tests -v
python eval/run_ci_ablation.py
```

### 2. Run the Standalone MCP `stdio` Server
Compatible with any MCP JSON-RPC 2.0 client (Claude Desktop, Cursor, custom Python clients):
```bash
PYTHONPATH=src python -m robo_harness.mcp.server
```

### 3. Run the Real MuJoCo 3.x + Live LLM Benchmark
```bash
pip install mujoco numpy
export OPENAI_API_KEY="your-api-key"

python eval/run_mujoco_eval.py \
  --endpoint https://api.deepseek.com/v1/chat/completions \
  --model deepseek-chat \
  --seeds-per-family 9 \
  --out-dir results

# Render interactive HTML Trace Replay Dashboard
python tools/render_trace_html.py \
  --results results/results_mujoco_v1.json \
  --traces results/traces_v1_sample.jsonl \
  --out docs/trace_replay_demo.html
```

---

## Honest Engineering Boundaries

- **Perception Interface**: `MuJoCoTabletopAdapter.inspect_scene()` returns structured object/target coordinates and coarse scene flags (`obstacle_present`, `disturbance_prone`) to isolate **agent orchestration, dual-rate real-time safety, and closed-loop fault recovery** from visual perception noise; it never exposes ground-truth task success flags to the planner (`check_physical_success_offline()` is strictly post-episode).
- **Hardware Adapter**: `UnitreeG1SDK2Adapter` implements dual joint clamping (`±0.25 rad/step`, `±2.6 rad` absolute bounds) and `200 ms` heartbeat damping, verified in `dry_run=True` unit tests; live physical G1 deployment requires a real `unitree_sdk2py` DDS network interface (`dry_run=False`).
- **Low-Level Motion Primitives**: MuJoCo skills use PD-controlled Cartesian waypoints; integrating learned neural VLA action chunks (e.g., $\pi_{0.5}$ / LeRobot policies) into `RobotAdapter.run_skill()` is the planned `v1.1` step.

## License
MIT
