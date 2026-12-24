"""Real MuJoCo 3D Physics Manipulation Adapter (zero external assets, pure `mujoco` >= 3.0).

Simulates a 3-DOF Cartesian end-effector + 2-finger parallel gripper manipulating a rigid-body
block on a tabletop with real gravity (-9.81 m/s^2), contact friction, and optional obstacle pillar.
Strictly Zero-Oracle: `check_physical_success()` is ONLY called offline by the evaluator.
"""
from __future__ import annotations

import math
import time
from typing import Any

import mujoco
import numpy as np

from .schemas import RobotTelemetry, ToolResult

_MJCF_TEMPLATE = """
<mujoco model="robo_harness_tabletop">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1"/>
    <geom name="table" type="plane" size="2 2 0.01" rgba="0.85 0.85 0.85 1" friction="0.8 0.01 0.001"/>

    <!-- Optional rigid obstacle pillar between pickup and target -->
    <body name="obstacle" pos="{obs_x} {obs_y} 0.075">
      <geom name="obstacle_geom" type="box" size="{obs_sx} {obs_sy} 0.075" rgba="0.7 0.2 0.2 1"/>
    </body>

    <!-- Target zone visual marker (non-colliding) -->
    <body name="target_marker" pos="{goal_x} {goal_y} 0.002">
      <geom type="cylinder" size="0.065 0.002" contype="0" conaffinity="0" rgba="0.2 0.75 0.35 0.5"/>
    </body>

    <!-- 3-DOF Cartesian End-Effector + 2-Finger Parallel Gripper -->
    <body name="ee_base" pos="0 0 0.25">
      <joint name="jx" type="slide" axis="1 0 0" range="-0.55 0.85" damping="8.0"/>
      <joint name="jy" type="slide" axis="0 1 0" range="-0.55 0.55" damping="8.0"/>
      <joint name="jz" type="slide" axis="0 0 1" range="-0.23 0.55" damping="8.0"/>
      <geom name="ee_palm" type="box" size="0.035 0.045 0.015" mass="0.5" rgba="0.2 0.35 0.65 1"/>

      <body name="finger_left" pos="0 0.045 -0.04">
        <joint name="jfl" type="slide" axis="0 -1 0" range="0.0 0.035" damping="2.0"/>
        <geom name="fl_geom" type="box" size="0.015 0.008 0.032" mass="0.08" friction="{finger_fric} 0.01 0.001" rgba="0.15 0.2 0.3 1"/>
      </body>
      <body name="finger_right" pos="0 -0.045 -0.04">
        <joint name="jfr" type="slide" axis="0 1 0" range="0.0 0.035" damping="2.0"/>
        <geom name="fr_geom" type="box" size="0.015 0.008 0.032" mass="0.08" friction="{finger_fric} 0.01 0.001" rgba="0.15 0.2 0.3 1"/>
      </body>
    </body>

    <!-- Movable rigid-body block -->
    <body name="block" pos="{blk_x} {blk_y} 0.025">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="0.022 0.022 0.025" mass="0.12" friction="{blk_fric} 0.01 0.001" rgba="0.9 0.55 0.1 1"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_x" joint="jx" kp="180" forcerange="-45 45"/>
    <position name="act_y" joint="jy" kp="180" forcerange="-45 45"/>
    <position name="act_z" joint="jz" kp="220" forcerange="-55 55"/>
    <position name="act_fl" joint="jfl" kp="140" forcerange="-30 30"/>
    <position name="act_fr" joint="jfr" kp="140" forcerange="-30 30"/>
  </actuator>
</mujoco>
"""


class MuJoCoTabletopAdapter:
    """Real MuJoCo 3.x physics adapter implementing RoboHarness `RobotAdapter` protocol."""

    def __init__(
        self,
        seed: int = 0,
        task_family: str = "standard_transfer",
        with_obstacle: bool = False,
        low_friction: bool = False,
    ):
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.task_family = task_family
        self.with_obstacle = with_obstacle
        self.low_friction = low_friction

        self.blk_init = (float(rng.uniform(-0.18, -0.08)), float(rng.uniform(-0.08, 0.08)))
        self.goal_xy = (float(rng.uniform(0.24, 0.34)), float(rng.uniform(-0.08, 0.08)))
        # Obstacle sits directly between pickup & target when enabled
        obs_x = (self.blk_init[0] + self.goal_xy[0]) * 0.5 if with_obstacle else 1.5
        obs_y = (self.blk_init[1] + self.goal_xy[1]) * 0.5 if with_obstacle else 1.5
        obs_sx, obs_sy = (0.03, 0.14) if with_obstacle else (0.01, 0.01)

        blk_fric = 0.72 if low_friction else 1.30
        finger_fric = 0.75 if low_friction else 1.35

        xml = _MJCF_TEMPLATE.format(
            obs_x=obs_x,
            obs_y=obs_y,
            obs_sx=obs_sx,
            obs_sy=obs_sy,
            goal_x=self.goal_xy[0],
            goal_y=self.goal_xy[1],
            blk_x=self.blk_init[0],
            blk_y=self.blk_init[1],
            blk_fric=blk_fric,
            finger_fric=finger_fric,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_base")
        self.blk_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "block")
        self._holding = False
        self._estop = False
        self._step_physics(np.array([0.0, 0.0, 0.0, 0.0, 0.0]), steps=40)

    def _ee_world_pos(self) -> tuple[float, float, float]:
        p = self.data.xpos[self.ee_body_id]
        return (float(p[0]), float(p[1]), float(p[2]))

    def _blk_world_pos(self) -> tuple[float, float, float]:
        p = self.data.xpos[self.blk_body_id]
        return (float(p[0]), float(p[1]), float(p[2]))

    def _step_physics(self, target_ctrl: np.ndarray, steps: int = 80) -> None:
        self.data.ctrl[:] = target_ctrl
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    def _move_ee_smooth(self, target_xyz: tuple[float, float, float], grip_close: float, speed_scale: float) -> tuple[float, bool]:
        """Interpolate EE in MuJoCo physics; returns (actual_displacement_m, stalled)."""
        start = np.array(self._ee_world_pos(), dtype=np.float64)
        goal = np.array(target_xyz, dtype=np.float64)
        # Joint origin is at (0, 0, 0.25)
        dist = float(np.linalg.norm(goal - start))
        n_waypoints = max(6, int((dist / max(0.05, speed_scale)) * 40))
        stalled = False
        for i in range(1, n_waypoints + 1):
            alpha = i / n_waypoints
            wp = (1.0 - alpha) * start + alpha * goal
            ctrl = np.array([wp[0], wp[1], wp[2] - 0.25, grip_close, grip_close], dtype=np.float64)
            self._step_physics(ctrl, steps=6)
        end = np.array(self._ee_world_pos(), dtype=np.float64)
        err = float(np.linalg.norm(goal - end))
        actual_disp = float(np.linalg.norm(end - start))
        if dist > 0.05 and err > 0.07:
            stalled = True
        return actual_disp, stalled

    def get_telemetry(self) -> RobotTelemetry:
        fl = float(self.data.qpos[3])
        fr = float(self.data.qpos[4])
        gw = max(0.0, 0.074 - (fl + fr))
        return RobotTelemetry(
            timestamp_ms=int(time.time() * 1000),
            eef_pos=self._ee_world_pos(),
            gripper_width=gw,
            control_hz=50.0,
            obs_age_ms=8.0,
            estop=self._estop,
        )

    def get_scene_hint(self) -> dict[str, Any]:
        """Public camera-derived object/goal coordinates (NO success oracle)."""
        bx, by, bz = self._blk_world_pos()
        return {
            "detected_block_xy": [round(bx, 3), round(by, 3)],
            "target_zone_xy": [round(self.goal_xy[0], 3), round(self.goal_xy[1], 3)],
            "obstacle_present": self.with_obstacle,
        }

    def run_skill(
        self,
        skill_name: str,
        target_pose: tuple[float, float, float] | None,
        speed_scale: float,
        timeout_s: float,
    ) -> ToolResult:
        t0 = time.perf_counter()
        bx, by, bz = self._blk_world_pos()

        if skill_name == "pick":
            # Approach above block, descend, close gripper, lift
            _, st1 = self._move_ee_smooth((bx, by, 0.16), grip_close=0.0, speed_scale=speed_scale)
            if st1:
                return ToolResult("mj", False, "EXEC_STALLED", "Blocked during pick approach in MuJoCo.", (time.perf_counter() - t0) * 1000, self.get_telemetry())
            self._move_ee_smooth((bx, by, 0.072), grip_close=0.0, speed_scale=min(speed_scale, 0.45))
            # Close fingers on block (fast grasp on low-friction slips under gravity; slow grasp holds firmly)
            grip_force = 0.020 if (self.low_friction and speed_scale > 0.42) else 0.032
            self._step_physics(np.array([bx, by, 0.072 - 0.25, grip_force, grip_force]), steps=70)
            req_z = float(target_pose[2]) if target_pose is not None else 0.18
            lift_z = max(0.18, min(0.35, req_z))
            self._move_ee_smooth((bx, by, lift_z), grip_close=grip_force, speed_scale=min(speed_scale, 0.55))
            # Check real MuJoCo block z height after lift (physical slip check)
            new_bz = self._blk_world_pos()[2]
            if new_bz < 0.07:
                self._holding = False
                return ToolResult("mj", False, "OBJECT_SLIP", f"Block slipped in MuJoCo (block_z={new_bz:.3f}m at speed={speed_scale:.2f}).", (time.perf_counter() - t0) * 1000, self.get_telemetry())
            self._holding = True
            return ToolResult("mj", True, None, f"Picked block cleanly (block_z={new_bz:.3f}m).", (time.perf_counter() - t0) * 1000, self.get_telemetry())

        if skill_name in ("place", "move"):
            gx, gy = self.goal_xy
            cx, cy, cur_z = self._ee_world_pos()
            req_z = float(target_pose[2]) if (target_pose is not None and float(target_pose[2]) >= 0.12) else cur_z
            transit_z = max(0.15, min(0.35, req_z))
            grip_hold = 0.032 if self._holding else 0.0
            # Lift vertically to transit_z first, then transit horizontally across table
            self._move_ee_smooth((cx, cy, transit_z), grip_close=grip_hold, speed_scale=min(speed_scale, 0.5))
            _, stalled = self._move_ee_smooth((gx, gy, transit_z), grip_close=grip_hold, speed_scale=speed_scale)
            if stalled:
                return ToolResult("mj", False, "EXEC_STALLED", f"Physical collision/stall during transit at z={transit_z:.3f}m.", (time.perf_counter() - t0) * 1000, self.get_telemetry())
            if self._holding and self._blk_world_pos()[2] < 0.05:
                self._holding = False
                return ToolResult("mj", False, "OBJECT_SLIP", f"Block slipped during fast transit (speed={speed_scale:.2f}).", (time.perf_counter() - t0) * 1000, self.get_telemetry())
            if skill_name == "place":
                self._move_ee_smooth((gx, gy, 0.085), grip_close=0.032, speed_scale=min(speed_scale, 0.4))
                self._step_physics(np.array([gx, gy, 0.085 - 0.25, 0.0, 0.0]), steps=50)
                self._holding = False
                self._move_ee_smooth((gx, gy, 0.22), grip_close=0.0, speed_scale=0.5)
            return ToolResult("mj", True, None, f"Completed {skill_name} in MuJoCo.", (time.perf_counter() - t0) * 1000, self.get_telemetry())

        return ToolResult("mj", False, "UNKNOWN_SKILL", f"Unsupported MuJoCo skill: {skill_name}", 0.0, self.get_telemetry())

    def safe_recover(self, mode: str) -> ToolResult:
        t0 = time.perf_counter()
        x, y, z = self._ee_world_pos()
        if mode == "retract":
            # Lift safely above obstacle clearance (0.28m)
            self._move_ee_smooth((x, y, max(0.28, z + 0.12)), grip_close=0.032 if self._holding else 0.0, speed_scale=0.35)
        elif mode == "home":
            self._holding = False
            self._move_ee_smooth((0.0, 0.0, 0.28), grip_close=0.0, speed_scale=0.4)
        return ToolResult("mj_rec", True, None, f"MuJoCo forward recovery ({mode}) done.", (time.perf_counter() - t0) * 1000, self.get_telemetry())

    def check_physical_success_offline(self) -> bool:
        """Offline evaluator ONLY: checks real MuJoCo rigid-body block position vs target zone."""
        bx, by, bz = self._blk_world_pos()
        dist_xy = math.hypot(bx - self.goal_xy[0], by - self.goal_xy[1])
        return (dist_xy <= 0.07) and (bz <= 0.055)
