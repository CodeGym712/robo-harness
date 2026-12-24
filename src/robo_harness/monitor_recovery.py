"""Execution telemetry monitor and bounded forward-recovery handler."""
from __future__ import annotations

from dataclasses import dataclass

from .adapter_base import RobotAdapter
from .schemas import RobotTelemetry, ToolResult


@dataclass(frozen=True)
class DiagnosticEvent:
    fault_type: str  # "NONE" | "STALL" | "TIMEOUT" | "HZ_DROP" | "WATCHDOG" | "SLIP"
    severity: str    # "info" | "warn" | "critical"
    recommended_recovery: str  # "none" | "retract" | "hold" | "home"
    detail: str


class ExecutionMonitor:
    """Inspects post-execution telemetry & results to emit structured fault diagnostics."""

    def __init__(self, min_control_hz: float = 10.0, max_obs_age_ms: float = 200.0):
        self.min_control_hz = min_control_hz
        self.max_obs_age_ms = max_obs_age_ms

    def diagnose(self, result: ToolResult, pre_tel: RobotTelemetry) -> DiagnosticEvent:
        post = result.telemetry or pre_tel
        if post.obs_age_ms > self.max_obs_age_ms:
            return DiagnosticEvent("WATCHDOG", "critical", "hold", f"Stale telemetry {post.obs_age_ms:.1f}ms")
        if post.control_hz < self.min_control_hz:
            return DiagnosticEvent("HZ_DROP", "warn", "hold", f"Control Hz dropped to {post.control_hz:.1f}")
        if not result.ok:
            code = result.error_code or "UNKNOWN"
            if code == "EXEC_STALLED":
                return DiagnosticEvent("STALL", "warn", "retract", result.message)
            if code == "TIMEOUT":
                return DiagnosticEvent("TIMEOUT", "warn", "retract", result.message)
            if code == "OBJECT_SLIP":
                return DiagnosticEvent("SLIP", "warn", "retract", result.message)
            return DiagnosticEvent(code, "warn", "home", result.message)
        return DiagnosticEvent("NONE", "info", "none", "OK")


class ForwardRecoveryHandler:
    """Executes bounded forward-only physical recovery (never pretends physical rollback exists)."""

    def __init__(self, max_recoveries_per_episode: int = 3):
        self.max_recoveries = max_recoveries_per_episode
        self.used_recoveries = 0

    def reset(self) -> None:
        self.used_recoveries = 0

    def can_recover(self) -> bool:
        return self.used_recoveries < self.max_recoveries

    def recover(self, adapter: RobotAdapter, diag: DiagnosticEvent) -> ToolResult:
        if not self.can_recover():
            return ToolResult(
                call_id="recover_exhausted",
                ok=False,
                error_code="RECOVERY_EXHAUSTED",
                message=f"Exceeded max forward recoveries ({self.max_recoveries}).",
                duration_ms=0.0,
                telemetry=adapter.get_telemetry(),
            )
        self.used_recoveries += 1
        mode = diag.recommended_recovery if diag.recommended_recovery in ("hold", "retract", "home") else "retract"
        return adapter.safe_recover(mode)
