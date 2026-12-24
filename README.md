# RoboHarness (v0.5)

Lightweight **Robot-Use Agent Harness** for embodied manipulation & robotics deployment — featuring an **MCP-compatible Tool Contract**, **5-Layer Deterministic Safety Arbitration**, **Execution Telemetry Monitoring & Forward Recovery**, **Seen/Unseen Cross-Episode Episodic Memory**, **Real MuJoCo 3.3 Physics Adapter**, and **Unitree G1 SDK2 Safe Adapter**.

> **Design Philosophy & Honesty Boundary**:
> - Clean **Sim/Real decoupling** with zero private lab weights (`pip install mujoco` runs real 3D physics out of the box).
> - Physical robots cannot "rollback" reality — this harness strictly separates **offline JSONL trace replay** from **forward-only physical recovery** (`hold` / `retract` / `home`).
> - Live physics + LLM benchmark results below are strictly **Zero-Oracle** (`check_physical_success_offline()` is only called after episode termination) with `EpisodicMemory.freeze()` enforced before evaluating disjoint `Unseen` seeds.

---

## Architecture

```text
User Goal + LLM Planner (OpenAI-Compatible HTTP: Qwen / DeepSeek / OpenAI)
                         │
                         ▼
┌───────────────────────────────────────────────────────────────────┐
│  Bounded FSM AgentLoop (Observe → Compress → Plan → Arbitrate)    │
│   ├─ ContextCompressor   : Fixed rules + compact state + K-window │
│   ├─ SafetyArbiter       : Whitelist, E-Stop, 200ms Watchdog,     │
│   │                        Hz<10 guard, Workspace/Speed Clamp,    │
│   │                        Loop-Stall Circuit Breaker             │
│   ├─ ExecutionMonitor    : Detects STALL / SLIP / TIMEOUT / HZ    │
│   ├─ ForwardRecovery     : Bounded hold / retract / home          │
│   ├─ EpisodicMemory      : Seen-write -> freeze() -> Unseen-read  │
│   └─ TraceLogger         : Append-only JSONL replay audit log     │
└────────────────────────┬───────────────────────┬──────────────────┘
                         │ MCP / JSON-RPC 2.0    │ RobotAdapter Protocol
                         ▼                       ▼
              [MCPToolBridge]         [MuJoCo 3.3 / Mock / Unitree G1 SDK2]
          (tools/list, tools/call)     (Real Rigid-Body Physics / Joint Clamp)
```

---

## Benchmark 1: Real MuJoCo 3.3 Physics + Live `Qwen/Qwen3.8-27B-FP8` API (Unseen N=12)

Evaluated on a self-contained **MuJoCo 3.3.0** 3-DOF Cartesian arm + 2-finger parallel gripper tabletop environment (`gravity = -9.81 m/s²`, real rigid-body contact friction, and `0.15 m` obstacle pillar) across 4 task families (`standard_transfer`, `obstacle_transfer`, `low_friction_pick`, `obstacle_low_friction`). Raw JSON log: [`eval/results_mujoco_qwen_v05.json`](eval/results_mujoco_qwen_v05.json).

- **Live LLM Telemetry** (`108` HTTP calls, zero parse fallbacks): **P50 = `429.7 ms`**, **P95 = `481.5 ms`**, Avg Prompt = `467.6` tokens, Avg Completion = `52.0` tokens.
- **Zero-Leakage Protocol**: Arm C distills lessons on 4 `Seen` seeds (`101–104`), calls `memory.freeze()`, and is evaluated read-only on 12 strictly disjoint `Unseen` seeds (`201–212`).

| Experiment Arm | Unseen N | Physical SR (MuJoCo) | Avg Turns | Avg Recoveries | Safety Clamps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm A** (Bare Qwen-27B, no monitor/recovery) | 12 | **16.7%** (2/12) | 1.42 | 0.00 | 8 |
| **Arm B** (+ SafetyArbiter + Monitor + Forward Recovery) | 12 | **75.0%** (9/12) | 3.75 | 1.75 | 8 |
| **Arm C** (+ Frozen EpisodicMemory, Unseen) | 12 | **83.3%** (10/12) | **2.67** (-28.8%) | **0.67** (-61.7%) | **3** |

*Key finding*: On the hardest combined `obstacle_low_friction` tasks, physical SR improved from **0/4 (Arm A) → 1/4 (Arm B) → 4/4 (Arm C)** via frozen cross-episode memory without updating model weights, while `SafetyArbiter` safely clamped 19 out-of-bounds Z/workspace coordinates emitted by the LLM across runs.

---

## Benchmark 2: Offline CI Fault-Injection Suite (Zero Deps, <1s)

```bash
# 1. Run full unit & integration test suite (9 tests, pure Python stdlib)
python -m unittest discover -s tests -v

# 2. Run deterministic offline 3-arm ablation (Unseen N=24)
python eval/run_ablation.py

# 3. Run real MuJoCo 3.3 + OpenAI-compatible LLM benchmark (requires `pip install mujoco` & OPENAI_API_KEY)
OPENAI_API_BASE="https://api.deepseek.com/v1/chat/completions" \
OPENAI_MODEL="deepseek-chat" \
OPENAI_API_KEY="sk-..." \
python eval/run_mujoco_qwen_benchmark.py
```

---

## Module Map

| File | Responsibility |
| :--- | :--- |
| `src/robo_harness/schemas.py` | Frozen dataclasses for `RobotTelemetry`, `ToolCall`, `ArbiterDecision`, `ToolResult` |
| `src/robo_harness/safety_arbiter.py` | 5-layer deterministic pre-execution safety arbitration & loop-stall circuit breaker |
| `src/robo_harness/monitor_recovery.py` | Post-step fault diagnostics (`STALL`, `SLIP`, `HZ_DROP`, `WATCHDOG`) & bounded forward recovery |
| `src/robo_harness/memory.py` | Cross-episode JSONL `EpisodicMemory` with `freeze()` leakage guard |
| `src/robo_harness/agent_loop.py` | Bounded FSM `AgentLoop`, 3-part `ContextCompressor`, `TraceLogger`, `OpenAICompatiblePlanner` |
| `src/robo_harness/mcp_bridge.py` | MCP-compatible JSON-RPC 2.0 `tools/list` & `tools/call` server bridge |
| `src/robo_harness/mujoco_adapter.py` | Real MuJoCo 3.3 3-DOF + 2-finger rigid-body tabletop manipulation adapter |
| `src/robo_harness/g1_sdk2_adapter.py` | Unitree G1 SDK2 adapter with joint step/range clamping, 200ms watchdog, and `dry_run` mode |
| `eval/run_mujoco_qwen_benchmark.py` | Real MuJoCo 3.3 + live OpenAI-compatible LLM 3-arm benchmark |
| `tests/` | Offline CI unit & integration test suite (GitHub Actions enabled) |
