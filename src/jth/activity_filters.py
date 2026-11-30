"""Activity filters of notebook v3, written by their rate and with both limits explicit.

Δ(j, t) is the job's effective days without activity (`effective_lag` of `jth.activity`).

- Soft fixed: `log s - r * Δ`. In v2 the penalty was `λ Δ / τ`, so only the rate r = λ/τ
  matters and the grid is defined on r. r = 0 is the base model alone. r = ∞ orders by Δ
  and leaves the base model to break ties (a lexicographic order, built exactly below).
- Soft learned: `log s + λ log P_H(activity)`. λ = 0 is the base model, λ = ∞ orders by P_H
  with the base model breaking ties.
- Hard: keep jobs active in the last w days or published in the last g days (v2 grid).

Scores that aren't probabilities are min-max normalized per query into [ε, 1] before the
log, as in v2. LR keeps its own formula, the log of its probability.
"""
from __future__ import annotations

import numpy as np

from jth.fusion import minmax_rows

LOG_FLOOR = 1e-15
# One step of an order key outweighs the whole spread of a log score (log 1e-15 = -34.5).
ORDER = 1e3

_V2_RATES = tuple(lam / tau for tau in (7, 30, 90) for lam in (0.25, 0.5, 1.0))
# Half-decade steps from 1e-4 to 10 per day, the nine rates of the v2 grid, and both limits.
RATES = tuple(sorted({0.0, *(float(x) for x in np.round(np.geomspace(1e-4, 10, 11), 12)), *_V2_RATES, np.inf}))
# Powers of two from 1/256 to 16 (the v2 grid was 0.25, 0.5 and 1), plus both limits.
LEARNED_LAMBDAS = (0.0, *(2.0 ** k for k in range(-8, 5)), np.inf)
HARD_WINDOWS = (7, 14, 30, 60, 90)
GRACE_DAYS = (0, 7)


def half_life(rate: float) -> float:
    """Days for the fixed soft weight exp(-r Δ) to halve. Infinite at r = 0, zero at r = ∞."""
    if rate == 0:
        return np.inf
    return 0.0 if np.isinf(rate) else float(np.log(2) / rate)


def log_base(scores: np.ndarray, mask: np.ndarray, probability: bool = False) -> np.ndarray:
    """The log term of the base model: log p for LR, log of the [ε, 1] normalization otherwise."""
    if probability:
        return np.log(np.clip(scores, LOG_FLOOR, 1))
    return np.log(minmax_rows(scores, mask))


def soft_fixed(log_s: np.ndarray, effective_lag: np.ndarray, rate: float) -> np.ndarray:
    if rate == 0:
        return log_s
    if np.isinf(rate):
        return log_s - ORDER * effective_lag  # Δ is a whole number of days
    return log_s - rate * effective_lag


def order_keys(values: np.ndarray) -> np.ndarray:
    """Dense rank of each row's values as integers: equal values share a key, higher is larger."""
    out = np.empty(values.shape, dtype=np.int64)
    for i, row in enumerate(np.atleast_2d(values)):
        out[i] = np.unique(row, return_inverse=True)[1]
    return out


def soft_learned(log_s: np.ndarray, log_p: np.ndarray, keys: np.ndarray, lam: float) -> np.ndarray:
    if lam == 0:
        return log_s
    if np.isinf(lam):
        return log_s + ORDER * keys
    return log_s + lam * log_p


def hard_mask(eligible: np.ndarray, lag: np.ndarray, age: np.ndarray, window: int, grace: int) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        new = (age >= 0) & (age <= grace) if grace > 0 else np.zeros_like(eligible, dtype=bool)
    return eligible & ((lag <= window) | new)


# ------------------------------------------------------------------ grid transforms
# A transform maps (view, base log scores of that chunk) to (scores, mask), so that a grid
# computes the base model once per chunk and only the filter changes between configurations.
def _finite(s, mask):
    return np.where(mask, s, -np.inf)


def no_filter():
    return lambda v, b: (_finite(b, v.eligible), v.eligible)


def fixed(rate: float):
    return lambda v, b: (_finite(soft_fixed(b, v.effective_lag, rate), v.eligible), v.eligible)


def learned(log_activity: np.ndarray, keys: np.ndarray, lam: float):
    """`log_activity` and `keys` have one row per query day (`view.day`)."""
    return lambda v, b: (_finite(soft_learned(b, log_activity[v.day], keys[v.day], lam), v.eligible), v.eligible)


def hard(window: int, grace: int):
    return lambda v, b: (_finite(b, v.eligible), hard_mask(v.eligible, v.lag, v.age, window, grace))


def filter_grid(log_activity: dict, keys: dict, rates=RATES, lambdas=LEARNED_LAMBDAS) -> dict:
    """Every filter configuration of the v3 grid: {variant: [(config, transform), ...]}."""
    return {
        "none": [({}, no_filter())],
        "hard": [({"w": w, "grace": g}, hard(w, g)) for w in HARD_WINDOWS for g in GRACE_DAYS],
        "fixed": [({"rate": r}, fixed(r)) for r in rates],
        "learned": [({"H": h, "lambda": lam}, learned(log_activity[h], keys[h], lam))
                    for h in sorted(log_activity) for lam in lambdas],
    }
