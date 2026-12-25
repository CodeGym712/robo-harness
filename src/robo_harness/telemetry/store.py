"""Agent-Lightning-inspired RolloutStore, JSONL Tracer, and Feature-Based EpisodicMemory."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..contracts import TraceSpan


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass
class LessonEntry:
    fault_signature: str
    scene_features: dict[str, Any]
    context_keywords: list[str]
    recovery_hint: str
    recommended_transit_z: float = 0.28
    recommended_speed_scale: float = 0.35
    verified_count: int = 1


class EpisodicMemory:
    """
    Cross-episode experience store using feature-overlap + Jaccard similarity retrieval
    (generalizes to unseen task names!) with a strict `freeze()` leakage lock.
    """

    def __init__(self, store_path: Path | None = None):
        self.store_path = store_path
        self.frozen: bool = False
        self.entries: list[LessonEntry] = []
        if store_path is not None and store_path.exists():
            self.load(store_path)

    def freeze(self) -> None:
        self.frozen = True

    def unfreeze(self) -> None:
        self.frozen = False

    def record_lesson(self, entry: LessonEntry) -> bool:
        if self.frozen:
            return False
        for existing in self.entries:
            if (
                existing.fault_signature == entry.fault_signature
                and existing.scene_features == entry.scene_features
            ):
                existing.verified_count += 1
                existing.context_keywords = sorted(set(existing.context_keywords) | set(entry.context_keywords))
                existing.recommended_transit_z = max(existing.recommended_transit_z, entry.recommended_transit_z)
                existing.recommended_speed_scale = min(existing.recommended_speed_scale, entry.recommended_speed_scale)
                self._persist()
                return True
        self.entries.append(entry)
        self._persist()
        return True

    def retrieve(
        self,
        goal_text: str,
        scene_features: dict[str, Any],
        active_fault: str | None = None,
        top_k: int = 2,
    ) -> list[LessonEntry]:
        q_tokens = _tokenize(goal_text)
        scored: list[tuple[float, LessonEntry]] = []
        for e in self.entries:
            score = 0.0
            # 1. Exact fault signature match (strongest signal during recovery)
            if active_fault and e.fault_signature == active_fault:
                score += 4.0
            # 2. Structured physical scene feature match (e.g. obstacle_present, disturbance_zone)
            for k, v in e.scene_features.items():
                if k in scene_features and scene_features[k] == v:
                    score += 2.5 if v else 0.5
            # 3. Lexical Jaccard overlap with goal text (generalizes across unseen task names)
            e_tokens = _tokenize(" ".join(e.context_keywords))
            if q_tokens and e_tokens:
                jaccard = len(q_tokens & e_tokens) / max(1, len(q_tokens | e_tokens))
                score += 2.0 * jaccard
            if score >= 2.0:
                scored.append((score + 0.1 * min(e.verified_count, 10), e))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:top_k]]

    def _persist(self) -> None:
        if self.store_path is None:
            return
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self.store_path.open("w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")

    def load(self, path: Path) -> None:
        self.entries.clear()
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.entries.append(LessonEntry(**json.loads(line)))


class RolloutStore:
    """Append-only structured JSONL trace store for replay & offline failure auditing."""

    def __init__(self, trace_path: Path | None = None):
        self.trace_path = trace_path
        self.spans: list[TraceSpan] = []

    def emit(self, span: TraceSpan) -> None:
        self.spans.append(span)
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(span), ensure_ascii=False) + "\n")
