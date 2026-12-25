"""7-class Failure Taxonomy, Wilson 95% CI, and exact paired McNemar significance test."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

from ..contracts import EpisodeOutcome

FAILURE_CLASSES = (
    "SUCCESS",
    "F1_PARSE_OR_SCHEMA",
    "F2_SAFETY_BLOCKED",
    "F3_LOOP_OR_BUDGET",
    "F4_UNRECOVERED_STALL",
    "F5_UNRECOVERED_SLIP",
    "F6_RECOVERY_EXHAUSTED",
    "F7_PHYSICAL_MISS",
)


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval in percentage [0, 100]."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1))


def exact_mcnemar_pvalue(a_succ: list[bool], b_succ: list[bool]) -> dict[str, Any]:
    """Two-sided exact binomial McNemar test on paired binary outcomes."""
    assert len(a_succ) == len(b_succ)
    b_only = sum(1 for a, b in zip(a_succ, b_succ) if (not a) and b)
    a_only = sum(1 for a, b in zip(a_succ, b_succ) if a and (not b))
    n_disc = b_only + a_only
    if n_disc == 0:
        return {"b_only": 0, "a_only": 0, "p_value": 1.0}
    k = min(b_only, a_only)
    tail = sum(math.comb(n_disc, i) for i in range(0, k + 1)) * (0.5 ** n_disc)
    return {"b_only": b_only, "a_only": a_only, "p_value": round(min(1.0, 2.0 * tail), 6)}


def summarize_outcomes(arm_name: str, outcomes: list[EpisodeOutcome]) -> dict[str, Any]:
    n = len(outcomes)
    k = sum(1 for o in outcomes if o.physical_success)
    lo, hi = wilson_ci_95(k, n)
    all_lats = sorted(lat for o in outcomes for lat in o.llm_latencies_ms)
    p50 = all_lats[len(all_lats) // 2] if all_lats else 0.0
    p95 = all_lats[int(0.95 * (len(all_lats) - 1))] if all_lats else 0.0
    tax = dict(Counter(o.failure_class for o in outcomes))
    return {
        "arm": arm_name,
        "n": n,
        "success_count": k,
        "sr_pct": round(k / max(1, n) * 100.0, 1),
        "ci95_pct": [lo, hi],
        "avg_turns": round(sum(o.turns for o in outcomes) / max(1, n), 2),
        "avg_recoveries": round(sum(o.recoveries for o in outcomes) / max(1, n), 2),
        "clamped_total": sum(o.clamped_calls for o in outcomes),
        "blocked_total": sum(o.blocked_calls for o in outcomes),
        "p50_llm_ms": round(p50, 1),
        "p95_llm_ms": round(p95, 1),
        "max_obs_age_ms": round(max((o.max_obs_age_ms for o in outcomes), default=0.0), 1),
        "min_control_hz": round(min((o.min_control_hz for o in outcomes), default=50.0), 1),
        "taxonomy": tax,
    }
