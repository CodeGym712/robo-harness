"""Spec-compliant MCP (Model Context Protocol) JSON-RPC 2.0 stdio server (inspired by robotmcp/ros-mcp-server).

Run directly as a standalone MCP server:
    python -m robo_harness.mcp.server
"""
from __future__ import annotations

import json
import sys
from typing import Any

from ..contracts import STANDARD_TOOL_SPECS, RobotAdapter, ToolCall
from ..runtime import SafetyArbiter


class MCPStdioServer:
    PROTOCOL_VERSION = "2025-06-18"

    def __init__(self, adapter: RobotAdapter, arbiter: SafetyArbiter | None = None):
        self.adapter = adapter
        self.arbiter = arbiter or SafetyArbiter()
        self._step = 0

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        req_id = msg.get("id")
        method = str(msg.get("method", ""))
        params = msg.get("params") or {}

        # Notification (no `id`) expects no JSON-RPC reply
        if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "robo-harness-mcp", "version": "1.0.0"},
                },
            }

        if method == "tools/list":
            tools = [
                {
                    "name": s.name,
                    "description": s.description,
                    "inputSchema": s.input_schema,
                }
                for s in STANDARD_TOOL_SPECS
            ]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}

        if method == "tools/call":
            name = str(params.get("name", ""))
            args = dict(params.get("arguments") or {})
            self._step += 1
            tel = self.adapter.get_telemetry()
            call = ToolCall(call_id=f"mcp_{self._step}", tool_name=name, arguments=args, step_idx=self._step)
            dec = self.arbiter.check(call, tel)
            if not dec.allowed:
                payload = {"arbiter_status": dec.status, "error_code": dec.reason}
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                        "isError": True,
                    },
                }

            sanitized = dec.sanitized_args or args
            if name == "get_telemetry":
                t = self.adapter.get_telemetry()
                out = {"eef_pos": t.eef_pos, "gripper_width": t.gripper_width, "control_hz": t.control_hz, "obs_age_ms": t.obs_age_ms, "estop": t.estop}
                is_err = False
            elif name == "inspect_scene":
                out = self.adapter.inspect_scene()
                is_err = False
            elif name == "safe_recover":
                r = self.adapter.safe_recover(str(sanitized.get("mode", "retract")))
                out = {"ok": r.ok, "message": r.message, "arbiter_status": dec.status}
                is_err = not r.ok
            elif name == "run_skill":
                r = self.adapter.run_skill(
                    skill_name=str(sanitized["skill_name"]),
                    target_pose=sanitized.get("target_pose"),
                    speed_scale=float(sanitized.get("speed_scale", 0.5)),
                    timeout_s=float(sanitized.get("timeout_s", 10.0)),
                )
                out = {"ok": r.ok, "error_code": r.error_code, "message": r.message, "arbiter_status": dec.status}
                is_err = not r.ok
            else:
                out = {"error_code": "UNKNOWN_TOOL"}
                is_err = True

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                    "isError": is_err,
                },
            }

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as e:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}
            else:
                resp = self.handle_message(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    from ..adapters.base import MockRobotAdapter

    MCPStdioServer(MockRobotAdapter()).serve_stdio()
