"""Real OpenAI-compatible HTTP Planner (Qwen / DeepSeek / OpenAI) with pure stdlib urllib."""
from __future__ import annotations

import json
import re
import time
import urllib.request
from typing import Any

from ..contracts import ToolCall
from .base import PlanResult


DEFAULT_SYSTEM_PROMPT = """You are a Robotics Agent Harness controller operating a 3-DOF MuJoCo tabletop robot.
Reply with ONLY a single valid JSON object (no markdown, no explanation):
{"tool_name": "run_skill" | "safe_recover", "arguments": {...}}

Allowed tools:
1. run_skill: arguments = {
     "skill_name": "pick" | "place",
     "target_pose": [x, y, z],
     "speed_scale": float in [0.2, 1.0]
   }
   - Execute "pick" first if "pick" is in state_summary.pending; then execute "place".
   - Set target_pose [x, y, z] and speed_scale using scene_perception, recent_window faults, and retrieved_lessons.
2. safe_recover: arguments = {"mode": "retract" | "home"}
"""


class OpenAICompatiblePlanner:
    def __init__(
        self,
        endpoint: str,
        model: str,
        api_key: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        timeout_s: float = 60.0,
        disable_thinking: bool = True,
    ):
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.timeout_s = timeout_s
        self.disable_thinking = disable_thinking
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.parse_fallbacks: int = 0

    def select_tool(self, context: dict[str, Any], step_idx: int) -> PlanResult:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            "temperature": 0.0,
            "max_tokens": 160,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with self.opener.open(req, timeout=self.timeout_s) as resp:
            reply = json.loads(resp.read().decode("utf-8"))
        dt_ms = (time.perf_counter() - t0) * 1000.0

        raw = str(reply["choices"][0]["message"]["content"]).strip()
        usage = reply.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))

        parsed = None
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None

        used_fb = False
        if not isinstance(parsed, dict) or "tool_name" not in parsed:
            self.parse_fallbacks += 1
            used_fb = True
            pending = context["state_summary"]["pending"]
            parsed = {"tool_name": "run_skill", "arguments": {"skill_name": pending[0] if pending else "place", "speed_scale": 0.5}}

        return PlanResult(
            call=ToolCall(
                call_id=f"llm_{step_idx}",
                tool_name=str(parsed.get("tool_name", "")),
                arguments=dict(parsed.get("arguments") or {}),
                step_idx=step_idx,
            ),
            latency_ms=dt_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            raw_text=raw,
            used_fallback=used_fb,
        )
