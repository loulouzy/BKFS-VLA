"""Statistical utilities for closed-loop paired VLA benchmark evaluation.

Provides Wilson score binomial confidence intervals, exact two-sided paired McNemar
tests, and Holm-Bonferroni multiple-comparison p-value adjustment.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from scipy.stats import binomtest


def wilson_ci(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval ``(lo_pct, hi_pct)`` in percentage points."""
    if total <= 0:
        return (0.0, 0.0)
    p = float(successes) / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lo = max(0.0, center - margin) * 100.0
    hi = min(1.0, center + margin) * 100.0
    return (round(lo, 1), round(hi, 1))


def paired_mcnemar_exact(outcomes_a: Sequence[bool], outcomes_b: Sequence[bool]) -> dict[str, float | int]:
    """Exact two-sided paired McNemar test comparing binary episode outcomes A vs B."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(f"Mismatched episode counts: {len(outcomes_a)} vs {len(outcomes_b)}")
    n = len(outcomes_a)
    a_sum = sum(1 for v in outcomes_a if v)
    b_sum = sum(1 for v in outcomes_b if v)
    wins = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a and not b)
    losses = sum(1 for a, b in zip(outcomes_a, outcomes_b) if (not a) and b)
    discordant = wins + losses
    if discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(wins, losses), discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n": n,
        "a_successes": a_sum,
        "b_successes": b_sum,
        "wins": wins,
        "losses": losses,
        "p_raw": p_val,
    }


def holm_bonferroni(p_values: Iterable[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni family-wise error correction."""
    vals = [float(p) for p in p_values]
    m = len(vals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: vals[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = vals[idx] * (m - rank)
        running_max = max(running_max, cand)
        adjusted[idx] = min(1.0, running_max)
    return adjusted
