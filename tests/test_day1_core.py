"""Day-1 Starter [4/4]: Unit tests for SafetyArbiter & MockRobotAdapter (stdlib unittest, zero deps)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robo_harness.adapter_base import MockRobotAdapter
from robo_harness.safety_arbiter import SafetyArbiter
from robo_harness.schemas import ToolCall


class TestDay1Core(unittest.TestCase):
    def test_unknown_tool_blocked(self):
        arb = SafetyArbiter()
        bot = MockRobotAdapter()
        dec = arb.check(ToolCall("c1", "rm_rf_robot", {}, 0), bot.get_telemetry())
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.status, "blocked")

    def test_estop_and_watchdog_block_motion_but_allow_recover(self):
        arb = SafetyArbiter()
        bot = MockRobotAdapter()
        bot.estop = True
        dec_move = arb.check(ToolCall("c2", "run_skill", {"skill_name": "pick"}, 1), bot.get_telemetry())
        dec_rec = arb.check(ToolCall("c3", "safe_recover", {"mode": "home"}, 2), bot.get_telemetry())
        self.assertFalse(dec_move.allowed)
        self.assertEqual(dec_move.reason, "ESTOP_ACTIVE")
        self.assertTrue(dec_rec.allowed)

        bot.estop = False
        bot.obs_age_ms = 350.0  # stale heartbeat > 200ms
        dec_stale = arb.check(ToolCall("c4", "run_skill", {"skill_name": "pick"}, 3), bot.get_telemetry())
        self.assertFalse(dec_stale.allowed)
        self.assertIn("WATCHDOG_STALE_OBS", dec_stale.reason)

    def test_workspace_and_speed_clamping(self):
        arb = SafetyArbiter()
        bot = MockRobotAdapter()
        call = ToolCall("c5", "run_skill", {"skill_name": "move", "target_pose": [2.5, -1.0, -0.3], "speed_scale": 3.0}, 1)
        dec = arb.check(call, bot.get_telemetry())
        self.assertTrue(dec.allowed)
        self.assertEqual(dec.status, "clamped")
        self.assertEqual(dec.sanitized_args["target_pose"], (0.8, -0.5, 0.02))
        self.assertEqual(dec.sanitized_args["speed_scale"], 1.0)

    def test_loop_stall_circuit_breaker(self):
        arb = SafetyArbiter()
        bot = MockRobotAdapter(inject_stall=True)
        call = ToolCall("c6", "run_skill", {"skill_name": "push", "target_pose": [0.2, 0.1, 0.2]}, 1)
        self.assertTrue(arb.check(call, bot.get_telemetry()).allowed)
        self.assertTrue(arb.check(call, bot.get_telemetry()).allowed)
        # 3rd identical call with zero displacement triggers circuit breaker
        dec3 = arb.check(call, bot.get_telemetry())
        self.assertFalse(dec3.allowed)
        self.assertEqual(dec3.reason, "LOOP_STALL_DETECTED")


if __name__ == "__main__":
    unittest.main()
