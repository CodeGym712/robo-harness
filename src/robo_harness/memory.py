"""Training-free cross-episode EpisodicMemory with strict Seen/Unseen freeze guard."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class LessonEntry:
    task_family: str
    fault_signature: str
    recovery_hint: str
    recommended_speed_scale: float = 0.5
    verified_count: int = 1


class EpisodicMemory:
    """Stores distilled failure->recovery lessons without updating model weights."""

    def __init__(self, store_path: Path | None = None):
        self.store_path = store_path
        self.frozen: bool = False
        self.entries: list[LessonEntry] = []
        if store_path is not None and store_path.exists():
            self.load(store_path)

    def freeze(self) -> None:
        """Freeze memory before Unseen evaluation to guarantee zero test-set leakage."""
        self.frozen = True

    def unfreeze(self) -> None:
        self.frozen = False

    def record_lesson(self, entry: LessonEntry) -> bool:
        if self.frozen:
            return False
        for existing in self.entries:
            if existing.task_family == entry.task_family and existing.fault_signature == entry.fault_signature:
                existing.verified_count += 1
                existing.recovery_hint = entry.recovery_hint
                existing.recommended_speed_scale = min(existing.recommended_speed_scale, entry.recommended_speed_scale)
                self._persist()
                return True
        self.entries.append(entry)
        self._persist()
        return True

    def retrieve(self, task_family: str, fault_signature: str | None = None, top_k: int = 2) -> list[LessonEntry]:
        scored: list[tuple[int, LessonEntry]] = []
        for e in self.entries:
            score = 0
            if e.task_family == task_family:
                score += 2
            if fault_signature and e.fault_signature == fault_signature:
                score += 3
            if score > 0:
                scored.append((score * 10 + e.verified_count, e))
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
