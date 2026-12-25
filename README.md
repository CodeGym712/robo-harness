# RoboHarness v1.1

**Audit-Hardened Dual-Rate Embodied Agent Harness** with a Spec-Compliant **MCP `stdio` JSON-RPC 2.0 Server**, **50 Hz `AsyncProgramHost` Watchdog Isolation**, **Pure-Physics MuJoCo 3.x Evaluation (`qwen4-35b-a3b-ud-q6_k_xl`)**, and **Empirical Frozen Episodic Memory**.

[![CI](https://github.com/CodeGym712/robo-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/CodeGym712/robo-harness/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Zero Core Deps](https://img.shields.io/badge/Core_Dependencies-stdlib_only-22c55e)
![MCP](https://img.shields.io/badge/MCP-JSON--RPC_2.0_stdio-0ea5e9)

> **Interactive MuJoCo X–Z Trajectory SVG & Trace Replay Dashboard (20 Live `qwen4-35b-a3b` Episodes):**
> [https://codegym712.github.io/robo-harness-trace.html](https://codegym712.github.io/robo-harness-trace.html) (or open [`docs/trace_replay_demo.html`](docs/trace_replay_demo.html) locally)

---

## Why RoboHarness?

Standard LLM tool-use loops fail immediately on physical robots for three concrete systems reasons:
1. **Control-Rate vs. Planning-Rate Mismatch**: A live LLM API call takes `~450 ms`, which freezes a synchronous control loop and trips standard `200 ms` robot watchdogs (`obs_age_ms > 200 ms`).
2. **Unbounded Tool Calls & Physical Faults**: LLMs emit unsafe poses/speeds, stall against obstacles of unknown height (`STALL`), and fail to re-queue `pick` at updated coordinates after mid-transit object drops (`SLIP`).
3. **Evaluation Shortcuts & Memory Leakage**: Toy robotics benchmarks often hide secret coordinate teleports, hardcoded recovery hints, future-disturbance flags, or test-time memory leakage.

**Architectural References** (clean-room modular design):
- **Policy-Host Contract & Bounded Execution** inspired by [`google-research/x-as-policies`](https://github.com/google-research/x-as-policies) (`X-Harness`): single-source-of-truth `RoboHarness` runtime shared across CLI, CI, MCP, and MuJoCo evaluations.
- **Structured Rollout Telemetry & Offline Replay** inspired by [`microsoft/agent-lightning`](https://github.com/microsoft/agent-lightning): append-only JSONL `RolloutStore` (`TraceSpan`) + standalone HTML SVG Trajectory & Span Replay Dashboard.
- **Standardized Robot Tool Interface** inspired by [`robotmcp/ros-mcp-server`](https://github.com/robotmcp/ros-mcp-server): runnable `python -m robo_harness.mcp.server` implementing MCP `2025-06-18` `stdio` JSON-RPC 2.0 (`initialize`, `notifications/initialized`, `tools/list`, `tools/call` with `SafetyArbiter` enforcement).

---

## Audit-Hardened Anti-Cheat Guarantees (`v1.1`)

Every evaluation in `v1.1` enforces five verifiable anti-cheat invariants (covered by unit tests in [`tests/test_v1_architecture.py`](tests/test_v1_architecture.py)):
1. **Strict Commanded XY/Z Execution**: `MuJoCoTabletopAdapter.run_skill("pick" / "place")` moves strictly to the LLM-commanded `target_pose [x, y, z]` — zero secret lookup of ground-truth block or target coordinates. Wrong XY physically misses the grasp or drops off-target.
2. **Constant Grip Force & Pure Newtonian Physics**: Finger actuator command is constant (`0.032`); rigid obstacles vary in height (`0.14–0.21 m`); mid-transit drops come strictly from real MuJoCo external impulses (`data.xfrc_applied`).
3. **Zero Future-Disturbance Oracle in Perception**: `inspect_scene()` returns only visually observable geometry (`detected_block_xy` with Gaussian sensor noise, `target_zone_xy`, `obstacle_detected` bool) — never exact obstacle height, never whether an unannounced impulse will fire, and never ground-truth task success.
4. **Zero Hardcoded Recovery Lessons**: `EpisodicMemory` extracts `recommended_transit_z` and `recommended_speed_scale` strictly from empirical winning `TraceSpan` parameters during Seen warm-up episodes (e.g., `qwen4-35b-a3b` empirically discovered `transit_z = 0.35 m`), then locks via `memory.freeze()`.
5. **HTTP Served-Model Verification**: `OpenAICompatiblePlanner` records `reply["model"]` from every HTTP response so reported model identities are server-verified, not assumed from CLI arguments.

---

## Architecture

```
                         ┌───────────────────────────────────────────────┐
                         │  LLM Policy (Qwen-35B / DeepSeek / OpenAI)    │
                         │  ~2 Hz HTTP JSON Tool Calling (450ms P50)     │
                         └───────────────────────┬───────────────────────┘
                                                 │ ContextCompressor (Goal + Summary + K=3 Window)
                                                 │ + Frozen Empirical Feature/Jaccard EpisodicMemory
                                                 ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│  Unified RoboHarness Runtime (src/robo_harness/runtime/harness.py)                              │
│                                                                                                 │
│  [1] 5-Layer SafetyArbiter  ──▶ Whitelist │ E-Stop │ 200ms Watchdog │ Pose/Speed Clamp │ Loop   │
│  [2] ExecutionMonitor       ──▶ Diagnoses STALL / SLIP / WATCHDOG / HZ_DROP                     │
│  [3] Non-Monotonic Recovery ──▶ Relative +6cm retract + Re-queue `pick` on SLIP (bounded = 3)   │
│  [4] RolloutStore (JSONL)   ──▶ Emits TraceSpan per turn (args, arbiter, latency, obs_age, eef) │
└────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                 │ Thread-Safe Command & State Lock
                                                 ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│  Dual-Rate AsyncProgramHost (src/robo_harness/runtime/async_host.py)                            │
│  Background 50 Hz Heartbeat & Physics-Hold Thread (`step_idle()` every 20ms)                    │
│  Keeps `obs_age_ms <= 20ms` & `control_hz ~ 50Hz` continuously during ~450ms LLM HTTP waits     │
└──────────────┬─────────────────────────────────┬────────────────────────────────┬───────────────┘
               ▼                                 ▼                                ▼
  MuJoCoTabletopAdapter               UnitreeG1SDK2Adapter              MCPStdioServer (stdio)
  Pure Newtonian MuJoCo 3.x           Dual Joint Clamping +             python -m robo_harness.mcp.server
  LLM-commanded XY/Z + noise          200ms Watchdog Damping            JSON-RPC 2.0 `tools/list|call`
  Variable obstacle + xfrc impulse    (dry_run + SDK2 boundary)
```

---

## Verified Benchmark: Real MuJoCo 3.3 + Live `qwen4-35b-a3b-ud-q6_k_xl` (`N = 40` Paired Unseen)

All 4 comparative arms run through the **exact same `RoboHarness` runtime** across **5 strictly disjoint Unseen stress families × 8 seeds = `N = 40` paired episodes/arm** (`160` unseen + `6` seen = `166` live MuJoCo + LLM episodes, `ParseFallbacks = 0`, HTTP-verified `served_models = ["qwen4-35b-a3b-ud-q6_k_xl"]`):

| Arm | Unseen SR (`N=40`) | Wilson 95% CI | Avg Turns | Avg Recoveries | P50 / P95 LLM (ms) | Max `obs_age_ms` | Min Control Hz | Failure Taxonomy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Arm S** (Sync Blocking + Qwen-35B) | **0.0%** (0/40) | `[0.0%, 8.8%]` | 1.00 | 0.00 | 454.2 / 485.4 | **534.1 ms** (FAIL) | **1.9 Hz** | `F2_SAFETY_BLOCKED: 40` |
| **Arm A** (50 Hz Async, No Recovery) | **37.5%** (15/40) | `[24.2%, 53.0%]` | 2.00 | 0.00 | 452.0 / 531.8 | **20.1 ms** (OK) | **49.7 Hz** | `SUCCESS: 15, F4_STALL: 12, F5_SLIP: 13` |
| **Arm B** (+Safety + Monitor + Non-Monotonic Recovery) | **92.5%** (37/40) | `[80.1%, 97.4%]` | 3.35 | 0.93 | 450.3 / 492.2 | **20.2 ms** (OK) | **49.8 Hz** | `SUCCESS: 37, F6_RECOVERY_EXHAUSTED: 3` |
| **Arm C** (+Frozen Empirical `EpisodicMemory`) | **90.0%** (36/40) | `[76.9%, 96.0%]` | **3.25** | **0.75 (-19.4%)** | 464.9 / 533.9 | **20.0 ms** (OK) | **49.6 Hz** | `SUCCESS: 36, F6_RECOVERY_EXHAUSTED: 3, F7_PHYSICAL_MISS: 1` |

### Exact Paired McNemar Tests & 5-Family Stress Breakdown (`8` Unseen Seeds / Family)

- **Sync (`Arm S`) → 50 Hz Async (`Arm A`)**: `b_only = 15, a_only = 0`, **`p = 6.1 × 10^-5`** — eliminates 100% of Watchdog timeouts (`534.1 ms → 20.1 ms`, `1.9 Hz → 49.7 Hz`).
- **Async No-Recovery (`Arm A`) → Bounded Recovery (`Arm B`)**: `b_only = 22, a_only = 0`, **`p = 4.77 × 10^-7`** — achieves **100% (32/32)** across `standard`, `var_obstacle`, `impulse_disturb`, and `noisy_perception`, and **62.5% (5/8)** on `extreme_combo` with bounded `F6_RECOVERY_EXHAUSTED` halts on unrecoverable extreme scatters.
- **Online Recovery (`Arm B`) vs. + Frozen Memory (`Arm C`) (Honest Trade-Off)**: `Arm C` empirically learned `transit_z = 0.35 m` from Seen warm-up trajectories without hardcoded constants, cutting obstacle recovery interventions from **`0.50 → 0.00` (100% elimination across `var_obstacle` + `noisy_perception`)** and overall recoveries by **19.4%** (`0.93 → 0.75`); on `extreme_combo` (tall obstacle + ±1.4 cm noise + 2 lateral-scatter knocks), `Arm B` (5/8) and `Arm C` (4/8, 1 `F7_PHYSICAL_MISS`) are statistically tied (`p = 1.0`).

| Stress Family (`n = 8` / arm) | Arm S (Sync) | Arm A (Async NoRec) | Arm B (+Recovery) | Arm C (+Frozen Mem) |
| :--- | :---: | :---: | :---: | :---: |
| `standard` (±2 mm noise) | 0/8 (0.0%) | 8/8 (100.0%) · 2.0t / 0.0r | 8/8 (100.0%) · 2.0t / 0.0r | 8/8 (100.0%) · 2.0t / 0.0r |
| `var_obstacle` (0.14–0.21 m divider) | 0/8 (0.0%) | 4/8 (50.0%) · 2.0t / 0.0r | 8/8 (100.0%) · 2.5t / 0.5r | **8/8 (100.0%) · 2.0t / 0.0r** |
| `impulse_disturb` (-32 N `xfrc_applied`) | 0/8 (0.0%) | 0/8 (0.0%) · 2.0t / 0.0r | 8/8 (100.0%) · 4.0t / 1.0r | 8/8 (100.0%) · 4.0t / 1.0r |
| `noisy_perception` (±1.5 cm + obstacle) | 0/8 (0.0%) | 3/8 (37.5%) · 2.0t / 0.0r | 8/8 (100.0%) · 2.5t / 0.5r | **8/8 (100.0%) · 2.0t / 0.0r** |
| `extreme_combo` (tall + noise + 2× scatter) | 0/8 (0.0%) | 0/8 (0.0%) · 2.0t / 0.0r | **5/8 (62.5%) · 5.75t / 2.62r** | 4/8 (50.0%) · 6.25t / 2.75r |

*(Raw verified artifacts: [`results/results_mujoco_v11.json`](results/results_mujoco_v11.json), [`results/traces_v11_sample.jsonl`](results/traces_v11_sample.jsonl), [`results/sample_geometries_v11.json`](results/sample_geometries_v11.json), [`results/learned_lessons_v11.jsonl`](results/learned_lessons_v11.jsonl).)*

---

## Quickstart

### 1. Run 13 Unit, Integration & Anti-Cheat Audit Tests (Zero External Dependencies)
```bash
python -m unittest discover -s tests -v
python eval/run_ci_ablation.py
```

### 2. Run the Standalone MCP `stdio` JSON-RPC 2.0 Server
```bash
PYTHONPATH=src python -m robo_harness.mcp.server
```

### 3. Run the Audit-Hardened MuJoCo 3.x + Live LLM Benchmark
```bash
pip install mujoco numpy
export OPENAI_API_KEY="your-api-key"

python eval/run_mujoco_eval.py \
  --endpoint https://api.deepseek.com/v1/chat/completions \
  --model deepseek-chat \
  --seeds-per-family 8 \
  --out-dir results

python tools/render_trace_html.py \
  --results results/results_mujoco_v11.json \
  --traces results/traces_v11_sample.jsonl \
  --geometries results/sample_geometries_v11.json \
  --out docs/trace_replay_demo.html
```

---

## Honest Engineering Boundaries

- **Perception Interface**: `MuJoCoTabletopAdapter.inspect_scene()` injects realistic Gaussian XY localization noise (`±2 mm` standard, `±15 mm` noisy stress) and hides obstacle height & external disturbances, isolating **agent orchestration, dual-rate real-time safety, and closed-loop fault recovery** from raw RGB vision training.
- **Hardware Adapter**: `UnitreeG1SDK2Adapter` implements dual joint clamping (`±0.25 rad/step`, `±2.6 rad` absolute bounds) and `200 ms` heartbeat damping, verified in `dry_run=True` unit tests; live physical G1 deployment requires a real `unitree_sdk2py` DDS network interface (`dry_run=False`).
- **Low-Level Motion Primitives**: MuJoCo skills execute PD-controlled Cartesian waypoints to LLM-commanded `(x, y, z)`; swapping `RobotAdapter.run_skill()` to dispatch learned neural VLA policies (e.g., $\pi_{0.5}$ / LeRobot) is the next planned milestone.

## License
MIT
