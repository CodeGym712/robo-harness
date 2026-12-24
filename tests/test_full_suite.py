"""Full offline unit & integration test suite for RoboHarness v2 (all 8 core modules)."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robo_harness.adapter_base import MockRobotAdapter
from robo_harness.agent_loop import AgentLoop, ContextCompressor, TraceLogger
from robo_harness.g1_sdk2_adapter import UnitreeG1SDK2Adapter
from robo_harness.mcp_bridge import MCPToolBridge
from robo_harness.memory import EpisodicMemory, LessonEntry
from robo_harness.monitor_recovery import ExecutionMonitor, ForwardRecoveryHandler
from robo_harness.safety_arbiter import SafetyArbiter
from robo_harness.schemas import ToolCall


class TestRoboHarnessFullSuite(unittest.TestCase):
    def test_low_control_hz_blocked(self):
        arb = SafetyArbiter()
        bot = MockRobotAdapter()
        tel = bot.get_telemetry()
        low_hz_tel = type(tel)(tel.timestamp_ms, tel.eef_pos, tel.gripper_width, 5.0, tel.obs_age_ms, False)
        dec = arb.check(ToolCall("c1", "run_skill", {"skill_name": "pick"}, 1), low_hz_tel)
        self.assertFalse(dec.allowed)
        self.assertIn("LOW_CONTROL_HZ", dec.reason)

    def test_mcp_bridge_list_and_call(self):
        bot = MockRobotAdapter()
        bridge = MCPToolBridge(bot, SafetyArbiter())
        list_resp = bridge.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertIn("run_skill", names)
        self.assertIn("safe_recover", names)

        call_resp = bridge.handle_jsonrpc({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "run_skill", "arguments": {"skill_name": "pick", "target_pose": [0.2, 0.1, 0.3], "speed_scale": 0.5}},
        })
        self.assertFalse(call_resp["result"]["isError"])

    def test_g1_adapter_joint_clamping_and_watchdog(self):
        g1 = UnitreeG1SDK2Adapter(dry_run=True)
        g1.simulate_heartbeat(age_ms=5.0)
        clamped, was_clamped = g1.clamp_joint_targets([1.5, -1.5, 0.1, 0.0, 0.0, 0.0, 0.0])
        self.assertTrue(was_clamped)
        self.assertAlmostEqual(clamped[0], 0.25)
        self.assertAlmostEqual(clamped[1], -0.25)

        g1.simulate_heartbeat(age_ms=300.0)  # stale > 200ms
        res = g1.run_skill("pick", None, 0.5, 5.0)
        self.assertFalse(res.ok)
        self.assertEqual(res.error_code, "WATCHDOG_EXPIRED")

    def test_episodic_memory_freeze_prevents_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mem.jsonl"
            mem = EpisodicMemory(store_path=p)
            self.assertTrue(mem.record_lesson(LessonEntry("fragile", "OBJECT_SLIP", "Slow down", 0.35)))
            mem.freeze()
            self.assertFalse(mem.record_lesson(LessonEntry("unseen", "STALL", "Should not write", 0.2)))
            self.assertEqual(len(mem.entries), 1)
            reloaded = EpisodicMemory(store_path=p)
            self.assertEqual(len(reloaded.retrieve("fragile", "OBJECT_SLIP")), 1)

    def test_agent_loop_trace_logging(self):
        class OneShotPlanner:
            def select_tool(self, ctx, step_idx):
                skill = ctx["state_summary"]["pending"][0]
                return ToolCall(f"p_{step_idx}", "run_skill", {"skill_name": skill, "speed_scale": 0.5}, step_idx)

        with tempfile.TemporaryDirectory() as td:
            trace_file = Path(td) / "trace.jsonl"
            loop = AgentLoop(
                adapter=MockRobotAdapter(),
                planner=OneShotPlanner(),
                arbiter=SafetyArbiter(),
                monitor=ExecutionMonitor(),
                recovery=ForwardRecoveryHandler(),
                compressor=ContextCompressor(window_size=2),
                trace_logger=TraceLogger(trace_file),
            )
            summary = loop.run_episode("ep0", "demo", "pick and place", [{"skill_name": "pick"}, {"skill_name": "place"}])
            self.assertTrue(summary.success)
            self.assertEqual(summary.turns, 2)
            self.assertTrue(trace_file.exists())
            self.assertEqual(len(trace_file.read_text(encoding="utf-8").strip().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
