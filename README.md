# RoboHarness

Lightweight, zero-dependency **Robot-Use Agent Harness** for embodied manipulation & robotics deployment — featuring an **MCP-compatible Tool Contract**, **Deterministic Safety Arbitration**, **Execution Telemetry Monitoring & Forward Recovery**, **Seen/Unseen Cross-Episode Episodic Memory**, and **Unitree G1 SDK2 Safe Adapter**.

> **Design Philosophy & Honesty Boundary**:
> - Built for clean **Sim/Real decoupling** without private lab weights.
> - Physical robots cannot "rollback" reality — this harness strictly separates **offline JSONL trace replay** from **forward-only physical recovery** (`hold` / `retract` / `home`).
> - The built-in 3-arm benchmark below runs on a **deterministic fault-injected stateful environment** for instant, reproducible offline CI verification; `OpenAICompatiblePlanner` and `UnitreeG1SDK2Adapter` provide drop-in hooks for live LLM APIs (Qwen / DeepSeek / OpenAI) and real SDK2/MuJoCo backends.

---

## Architecture

```text
User Goal + Policy/LLM Planner (OpenAI-Compatible or Deterministic)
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
              [MCPToolBridge]         [Mock / Sim / UnitreeG1SDK2Adapter]
          (tools/list, tools/call)     (Joint Clamp + 200ms Heartbeat Watchdog)
```

---

## Quick Start (Runs in <1s, Pure Python 3.10+)

```bash
# 1. Run full unit & integration test suite (9 tests covering all 8 modules)
python -m unittest discover -s tests -v

# 2. Run reproducible 3-arm Seen/Unseen fault-injection ablation
python eval/run_ablation.py
```

---

## Deterministic Fault-Injection Benchmark (Offline CI, Unseen N=24)

All 3 arms use identical structured tool calling and fixed seeds across 4 task families (`fragile_pick_place`, `occluded_drawer_place`, `fragile_stack`, `standard_transfer`). For **Arm C**, `EpisodicMemory` distills lessons on 12 `Seen` episodes and calls `memory.freeze()` before evaluating on 24 strictly disjoint `Unseen` seeds (zero test-set leakage).

| Experiment Arm | Unseen N | Success Rate | Avg Turns | Avg Recoveries | Avg Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm A** (Baseline, no recovery/memory) | 24 | **33.3%** | 1.33 | 0.00 | 75 |
| **Arm B** (+ Telemetry Monitor & Forward Recovery) | 24 | **100.0%** | 3.33 | 1.33 | 227 |
| **Arm C** (+ Frozen Episodic Memory, Unseen) | 24 | **100.0%** | **2.33** (-30%) | **0.33** (-75%) | 231 |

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
| `src/robo_harness/adapter_base.py` | Unified `RobotAdapter` protocol + deterministic `MockRobotAdapter` |
| `src/robo_harness/g1_sdk2_adapter.py` | Unitree G1 SDK2 adapter with joint step/range clamping, 200ms watchdog, and `dry_run` mode |
| `eval/run_ablation.py` | Fixed-seed 3-arm Seen/Unseen evaluation script |
| `tests/` | Full offline CI test suite (GitHub Actions enabled) |

---

## Roadmap (Next Steps)
- [ ] Plug `LeRobot` (`PushT` / `LIBERO`) public pretrained policies into `SimAdapter`
- [ ] Run live Qwen/DeepSeek `OpenAICompatiblePlanner` comparison logs on MuJoCo tasks
- [ ] Record sync vs. monitored forward-recovery demo GIFs
