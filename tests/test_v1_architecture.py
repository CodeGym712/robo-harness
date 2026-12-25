"""Unit & integration tests for RoboHarness v1.0 architecture."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robo_harness.adapters import MockRobotAdapter, UnitreeG1SDK2Adapter
from robo_harness.contracts import RobotTelemetry, ToolCall
from robo_harness.policies import DeterministicRulePlanner
from robo_harness.runtime import ExecutionMonitor, RoboHarness, SafetyArbiter, SafetyLimits
from robo_harness.telemetry import EpisodicMemory, LessonEntry, RolloutStore, exact_mcnemar_pvalue, wilson_ci_95


def _tel(
    eef=(0.0, 0.0, 0.25),
    control_hz=50.0,
    obs_age_ms=10.0,
    estop=False,
    holding=False,
) -> RobotTelemetry:
    return RobotTelemetry(
        timestamp_ms=1000,
        eef_pos=eef,
        gripper_width=0.04 if holding else 0.08,
        control_hz=control_hz,
        obs_age_ms=obs_age_ms,
        estop=estop,
        holding_estimate=holding,
    )


class TestSafetyArbiter(unittest.TestCase):
    def test_whitelist_blocks_unknown_tool(self):
        arb = SafetyArbiter()
        dec = arb.check(ToolCall("1", "exec_python", {"code": "rm -rf /"}, 1), _tel())
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.status, "blocked")
        self.assertIn("UNKNOWN_TOOL", dec.reason)

    def test_estop_blocks_motion_but_allows_safe_recover(self):
        arb = SafetyArbiter()
        tel = _tel(estop=True)
        d1 = arb.check(ToolCall("1", "run_skill", {"skill_name": "pick", "speed_scale": 0.5}, 1), tel)
        d2 = arb.check(ToolCall("2", "safe_recover", {"mode": "home"}, 2), tel)
        self.assertFalse(d1.allowed)
        self.assertEqual(d1.reason, "ESTOP_ACTIVE")
        self.assertTrue(d2.allowed)

    def test_watchdog_blocks_stale_telemetry(self):
        arb = SafetyArbiter(SafetyLimits(max_obs_age_ms=200.0))
        dec = arb.check(ToolCall("1", "run_skill", {"skill_name": "pick", "speed_scale": 0.5}, 1), _tel(obs_age_ms=260.0))
        self.assertFalse(dec.allowed)
        self.assertIn("WATCHDOG_STALE_OBS", dec.reason)

    def test_clamps_speed_and_workspace_bounds(self):
        arb = SafetyArbiter()
        call = ToolCall("1", "run_skill", {"skill_name": "place", "target_pose": [2.5, -1.2, -0.5], "speed_scale": 3.5}, 1)
        dec = arb.check(call, _tel())
        self.assertTrue(dec.allowed)
        self.assertEqual(dec.status, "clamped")
        self.assertEqual(dec.sanitized_args["speed_scale"], 1.0)
        self.assertEqual(dec.sanitized_args["target_pose"], (0.8, -0.5, 0.02))

    def test_loop_stall_circuit_breaker(self):
        arb = SafetyArbiter()
        call = ToolCall("1", "run_skill", {"skill_name": "place", "target_pose": [0.3, 0.0, 0.2], "speed_scale": 0.5}, 1)
        self.assertTrue(arb.check(call, _tel(eef=(0.1, 0.0, 0.2))).allowed)
        self.assertTrue(arb.check(call, _tel(eef=(0.1, 0.0, 0.2))).allowed)
        d3 = arb.check(call, _tel(eef=(0.1, 0.0, 0.2)))
        self.assertFalse(d3.allowed)
        self.assertEqual(d3.reason, "LOOP_STALL_DETECTED")


class TestDualRateAsyncHost(unittest.TestCase):
    def test_sync_mode_trips_watchdog_while_async_50hz_survives(self):
        """Core systems proof: 240ms planner latency trips 200ms watchdog in Sync mode,
        but 50 Hz AsyncProgramHost keeps obs_age_ms fresh and completes the task."""
        slow_planner = DeterministicRulePlanner(simulated_latency_ms=240.0)

        # 1. Synchronous blocking mode: MUST fail watchdog safety check
        sync_adapter = MockRobotAdapter(with_obstacle=False, inject_disturbance=False)
        sync_harness = RoboHarness(
            adapter=sync_adapter,
            planner=slow_planner,
            enable_recovery=False,
            enable_async_heartbeat=False,
        )
        sync_out = sync_harness.run_episode("sync_1", "standard", 1, "Pick and place block", ["pick", "place"])
        self.assertFalse(sync_out.physical_success)
        self.assertEqual(sync_out.failure_class, "F2_SAFETY_BLOCKED")
        self.assertGreater(sync_out.max_obs_age_ms, 200.0)
        self.assertEqual(sync_adapter.idle_ticks, 0)

        # 2. Dual-rate 50 Hz AsyncProgramHost mode: MUST stay fresh & succeed
        async_adapter = MockRobotAdapter(with_obstacle=False, inject_disturbance=False)
        async_harness = RoboHarness(
            adapter=async_adapter,
            planner=slow_planner,
            enable_recovery=True,
            enable_async_heartbeat=True,
        )
        async_out = async_harness.run_episode("async_1", "standard", 1, "Pick and place block", ["pick", "place"])
        self.assertTrue(async_out.physical_success)
        self.assertEqual(async_out.failure_class, "SUCCESS")
        self.assertLess(async_out.max_obs_age_ms, 150.0)
        self.assertGreater(async_adapter.idle_ticks, 5)


class TestMCPStdioSubprocess(unittest.TestCase):
    def test_real_subprocess_mcp_jsonrpc_handshake(self):
        """Spawns `python -m robo_harness.mcp.server` over real stdin/stdout pipes."""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.Popen(
            [sys.executable, "-m", "robo_harness.mcp.server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "get_telemetry", "arguments": {}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "run_skill", "arguments": {"skill_name": "pick", "target_pose": [0.0, 0.0, 0.25], "speed_scale": 5.0}},
                },
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "shell_exec", "arguments": {"cmd": "whoami"}},
                },
            ]
            payload = "\n".join(json.dumps(r) for r in requests) + "\n"
            stdout, stderr = proc.communicate(payload, timeout=10)
            self.assertEqual(proc.returncode, 0, f"MCP server stderr: {stderr}")
            lines = [json.loads(line) for line in stdout.strip().splitlines() if line.strip()]
            # 5 responses expected (notifications/initialized returns no reply)
            self.assertEqual(len(lines), 5)
            self.assertEqual(lines[0]["id"], 1)
            self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "robo-harness-mcp")
            tool_names = [t["name"] for t in lines[1]["result"]["tools"]]
            self.assertIn("run_skill", tool_names)
            self.assertFalse(lines[2]["result"]["isError"])
            # Call 4 should succeed with arbiter clamping speed_scale=5.0 -> 1.0
            call4_body = json.loads(lines[3]["result"]["content"][0]["text"])
            self.assertEqual(call4_body["arbiter_status"], "clamped")
            self.assertFalse(lines[3]["result"]["isError"])
            # Call 5 unknown tool should return MCP isError=True
            self.assertTrue(lines[4]["result"]["isError"])
        finally:
            if proc.poll() is None:
                proc.kill()


class TestEpisodicMemoryAndRecovery(unittest.TestCase):
    def test_feature_jaccard_generalizes_to_unseen_task_and_respects_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            mem = EpisodicMemory(Path(td) / "lessons.jsonl")
            recorded = mem.record_lesson(
                LessonEntry(
                    fault_signature="STALL",
                    scene_features={"obstacle_present": True},
                    context_keywords=["pick", "move", "block", "over", "barrier"],
                    recovery_hint="Raise transit_z >= 0.28 over obstacle.",
                    recommended_transit_z=0.28,
                    recommended_speed_scale=0.35,
                )
            )
            self.assertTrue(recorded)
            mem.freeze()
            # Frozen memory MUST block new writes (zero eval-time leakage)
            blocked = mem.record_lesson(
                LessonEntry("SLIP", {"disturbance_zone": True}, ["test"], "should not write")
            )
            self.assertFalse(blocked)
            self.assertEqual(len(mem.entries), 1)

            # Retrieve using a brand-new unseen task phrasing sharing physical scene feature
            hits = mem.retrieve(
                goal_text="Transfer orange cargo past tall divider onto green pad",
                scene_features={"obstacle_present": True},
            )
            self.assertEqual(len(hits), 1)
            self.assertGreaterEqual(hits[0].recommended_transit_z, 0.28)

    def test_non_monotonic_drop_recovery_and_trace_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            trace_path = Path(td) / "trace.jsonl"
            adapter = MockRobotAdapter(with_obstacle=True, inject_disturbance=True)
            store = RolloutStore(trace_path=trace_path)
            harness = RoboHarness(
                adapter=adapter,
                planner=DeterministicRulePlanner(),
                store=store,
                enable_recovery=True,
                enable_async_heartbeat=True,
            )
            out = harness.run_episode("ep_rec", "combo", 7, "Move block over obstacle under disturbance", ["pick", "place"])
            self.assertTrue(out.physical_success)
            self.assertGreaterEqual(out.recoveries, 1)
            self.assertTrue(trace_path.exists())
            lines = trace_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreaterEqual(len(lines), 3)


class TestUnitreeG1AdapterAndStats(unittest.TestCase):
    def test_g1_dual_clamping_and_watchdog(self):
        g1 = UnitreeG1SDK2Adapter(dry_run=True)
        clamped_targets, was_clamped = g1.clamp_joint_targets([1.5, -1.5, 0.1, 0.0, 0.0, 0.0, 0.0])
        self.assertTrue(was_clamped)
        self.assertAlmostEqual(clamped_targets[0], 0.25)
        self.assertAlmostEqual(clamped_targets[1], -0.25)

        g1.simulate_heartbeat(age_ms=350.0)
        res = g1.run_skill("pick", (0.3, 0.0, 0.35), 0.5, 5.0)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "WATCHDOG_EXPIRED")
        self.assertTrue(g1.inspect_scene()["damping_mode"])

    def test_wilson_and_mcnemar(self):
        lo, hi = wilson_ci_95(36, 36)
        self.assertGreater(lo, 90.0)
        self.assertEqual(hi, 100.0)
        mc = exact_mcnemar_pvalue([False] * 12 + [True] * 4, [True] * 16)
        self.assertEqual(mc["b_only"], 12)
        self.assertEqual(mc["a_only"], 0)
        self.assertLess(mc["p_value"], 0.001)


if __name__ == "__main__":
    unittest.main()
