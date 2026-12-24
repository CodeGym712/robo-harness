"""MCP-compatible JSON-Schema Tool Contract registry and JSON-RPC 2.0 dispatcher."""
from __future__ import annotations

from typing import Any

from .adapter_base import RobotAdapter
from .safety_arbiter import SafetyArbiter
from .schemas import ToolCall, ToolResult

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_telemetry",
        "description": "Read latest robot end-effector pose, gripper width, control frequency, and watchdog age.",
        "permission": "READ_ONLY",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "capture_frame",
        "description": "Capture current camera frame metadata/path from overhead and wrist views.",
        "permission": "READ_ONLY",
        "inputSchema": {
            "type": "object",
            "properties": {"view": {"type": "string", "enum": ["overhead", "wrist", "both"]}},
            "additionalProperties": False,
        },
    },
    {
        "name": "run_skill",
        "description": "Execute a bounded low-level robot manipulation skill under safety arbitration.",
        "permission": "MOTION",
        "inputSchema": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "enum": ["pick", "place", "push", "move"]},
                "target_pose": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "speed_scale": {"type": "number", "minimum": 0.1, "maximum": 1.0},
                "timeout_s": {"type": "number", "minimum": 0.5, "maximum": 30.0},
            },
            "required": ["skill_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "safe_recover",
        "description": "Execute forward-only physical safety recovery (hold, retract, or home).",
        "permission": "SAFETY",
        "inputSchema": {
            "type": "object",
            "properties": {"mode": {"type": "string", "enum": ["hold", "retract", "home"]}},
            "required": ["mode"],
            "additionalProperties": False,
        },
    },
]


class MCPToolBridge:
    """Exposes RoboHarness tools via MCP-compatible JSON-RPC methods (`tools/list`, `tools/call`)."""

    def __init__(self, adapter: RobotAdapter, arbiter: SafetyArbiter):
        self.adapter = adapter
        self.arbiter = arbiter
        self._step = 0

    def handle_jsonrpc(self, request: dict[str, Any]) -> dict[str, Any]:
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SCHEMAS}}

        if method == "tools/call":
            name = str(params.get("name", ""))
            args = dict(params.get("arguments") or {})
            self._step += 1
            tel = self.adapter.get_telemetry()
            call = ToolCall(call_id=f"mcp_{self._step}", tool_name=name, arguments=args, step_idx=self._step)
            dec = self.arbiter.check(call, tel)
            if not dec.allowed:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "arbiter_status": dec.status,
                        "error_code": dec.reason,
                    },
                }
            res = self._dispatch(name, dec.sanitized_args or args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": not res.ok,
                    "arbiter_status": dec.status,
                    "error_code": res.error_code,
                    "message": res.message,
                    "duration_ms": round(res.duration_ms, 3),
                },
            }

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def _dispatch(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name == "get_telemetry":
            tel = self.adapter.get_telemetry()
            return ToolResult("get_tel", True, None, f"eef={tel.eef_pos}, hz={tel.control_hz}", 0.1, tel)
        if name == "capture_frame":
            tel = self.adapter.get_telemetry()
            return ToolResult("cap", True, None, f"Captured view={args.get('view', 'both')}", 0.2, tel)
        if name == "safe_recover":
            return self.adapter.safe_recover(str(args.get("mode", "retract")))
        if name == "run_skill":
            return self.adapter.run_skill(
                skill_name=str(args["skill_name"]),
                target_pose=args.get("target_pose"),
                speed_scale=float(args.get("speed_scale", 0.5)),
                timeout_s=float(args.get("timeout_s", 5.0)),
            )
        return ToolResult("err", False, "UNKNOWN_TOOL", f"Unhandled tool: {name}", 0.0)
