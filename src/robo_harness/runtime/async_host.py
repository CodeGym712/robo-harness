"""Dual-Rate Async ProgramHost (50 Hz background control/heartbeat thread vs ~2 Hz LLM planning).

Solves the fundamental robotics systems mismatch:
  - In synchronous blocking execution, a 430 ms LLM HTTP call freezes the control loop and trips a
    200 ms Watchdog (`obs_age_ms > 200 ms`).
  - `AsyncProgramHost` runs a thread-safe background 50 Hz heartbeat & physics-hold loop that keeps
    `obs_age_ms < 25 ms` and `control_hz ~ 50 Hz` continuously while slow LLM calls execute.
"""
from __future__ import annotations

import threading
import time
from typing import Any

from ..contracts import RobotAdapter, RobotTelemetry, ToolResult


class AsyncProgramHost:
    def __init__(self, adapter: RobotAdapter, target_hz: float = 50.0, enable_async_heartbeat: bool = True):
        self.adapter = adapter
        self.target_hz = target_hz
        self.enable_async_heartbeat = enable_async_heartbeat
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        now = time.perf_counter()
        self._last_tick_perf = now
        self._measured_hz = target_hz
        self._latest_tel: RobotTelemetry = self.adapter.get_telemetry()
        self._max_obs_age_seen: float = 0.0
        self._min_hz_seen: float = target_hz
        self._sync_last_poll_perf: float = now

    def start(self) -> None:
        self._sync_last_poll_perf = time.perf_counter()
        if not self.enable_async_heartbeat:
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="robo_harness_50hz", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _loop(self) -> None:
        period = 1.0 / self.target_hz
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            with self._lock:
                self.adapter.step_idle()
                dt = max(1e-4, t0 - self._last_tick_perf)
                self._last_tick_perf = t0
                inst_hz = min(self.target_hz * 1.2, 1.0 / dt)
                self._measured_hz = 0.8 * self._measured_hz + 0.2 * inst_hz
                base = self.adapter.get_telemetry()
                self._latest_tel = RobotTelemetry(
                    timestamp_ms=base.timestamp_ms,
                    eef_pos=base.eef_pos,
                    gripper_width=base.gripper_width,
                    control_hz=self._measured_hz,
                    obs_age_ms=0.0,
                    estop=base.estop,
                    holding_estimate=base.holding_estimate,
                )
            elapsed = time.perf_counter() - t0
            sleep_s = max(0.001, period - elapsed)
            self._stop_evt.wait(sleep_s)

    def get_telemetry(self) -> RobotTelemetry:
        now = time.perf_counter()
        with self._lock:
            if self.enable_async_heartbeat:
                age_ms = max(0.0, (now - self._last_tick_perf) * 1000.0)
                tel = RobotTelemetry(
                    timestamp_ms=int(time.time() * 1000),
                    eef_pos=self._latest_tel.eef_pos,
                    gripper_width=self._latest_tel.gripper_width,
                    control_hz=self._measured_hz,
                    obs_age_ms=age_ms,
                    estop=self._latest_tel.estop,
                    holding_estimate=self._latest_tel.holding_estimate,
                )
            else:
                # Synchronous mode: elapsed wait time since last poll reflects real blocking staleness
                age_ms = max(0.0, (now - self._sync_last_poll_perf) * 1000.0)
                base = self.adapter.get_telemetry()
                eff_hz = 1000.0 / max(20.0, age_ms)
                tel = RobotTelemetry(
                    timestamp_ms=int(time.time() * 1000),
                    eef_pos=base.eef_pos,
                    gripper_width=base.gripper_width,
                    control_hz=min(self.target_hz, eff_hz),
                    obs_age_ms=age_ms,
                    estop=base.estop,
                    holding_estimate=base.holding_estimate,
                )
                self._sync_last_poll_perf = now

            self._max_obs_age_seen = max(self._max_obs_age_seen, tel.obs_age_ms)
            self._min_hz_seen = min(self._min_hz_seen, tel.control_hz)
            return tel

    def inspect_scene(self) -> dict[str, Any]:
        with self._lock:
            return self.adapter.inspect_scene()

    def execute_skill(
        self,
        skill_name: str,
        target_pose: tuple[float, float, float] | None,
        speed_scale: float,
        timeout_s: float,
    ) -> ToolResult:
        with self._lock:
            res = self.adapter.run_skill(skill_name, target_pose, speed_scale, timeout_s)
            self._last_tick_perf = time.perf_counter()
            self._sync_last_poll_perf = self._last_tick_perf
            if res.telemetry is not None:
                self._latest_tel = res.telemetry
            return res

    def execute_recover(self, mode: str) -> ToolResult:
        with self._lock:
            res = self.adapter.safe_recover(mode)
            self._last_tick_perf = time.perf_counter()
            self._sync_last_poll_perf = self._last_tick_perf
            if res.telemetry is not None:
                self._latest_tel = res.telemetry
            return res

    def check_physical_success_offline(self) -> bool:
        with self._lock:
            return self.adapter.check_physical_success_offline()

    @property
    def health_stats(self) -> tuple[float, float]:
        return (self._max_obs_age_seen, self._min_hz_seen)
