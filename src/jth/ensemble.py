"""Ensembles of notebook v3: the weighted blend extended to several components, and RRF.

- Weighted blend: `Σ_k w_k norm(s_k)`, with `norm` the per-query min-max into [ε, 1] of v2
  and weights on a simplex grid (steps of 0.25). The shared activity filter is applied after
  combining: `log(blend) - r Δ`. A component with nothing to say about a query (CF on a new
  candidate, the job profile on a job without history) is a constant row, so it adds nothing
  to the order. There is no gate.
- Clean RRF: weighted reciprocal-rank fusion of LR and clean-CF lists, with the shared filter
  on the merged pool (`jth.systems.rrf_lists`).
"""
from __future__ import annotations

from itertools import product

import numpy as np

from jth.activity_filters import LOG_FLOOR, ORDER, soft_fixed
from jth.fusion import minmax_rows
from jth.systems import rrf_lists

STEP = 0.25


def simplex(k: int, step: float = STEP, positive: bool = False) -> list:
    """Weight vectors of length k on a grid of `step`, summing to one, in lexicographic order.

    `positive` keeps only vectors with every weight above zero (all components present).
    """
    n = int(round(1 / step))
    out = []
    for combo in product(range(n + 1), repeat=k):
        if sum(combo) == n and (not positive or min(combo) > 0):
            out.append(tuple(c / n for c in combo))
    return sorted(out, reverse=True)


def normalized_components(components: list):
    """Base function for a grid: the stacked [ε, 1] normalizations of each component."""
    def base(v):
        return np.stack([minmax_rows(c(v), v.eligible) for c in components])
    return base


def blend_filtered(weights, rate: float):
    """Grid transform over `normalized_components`: weighted sum, then the fixed soft filter."""
    w = np.asarray(weights, dtype=float)

    def transform(v, stacked):
        s = np.tensordot(w, stacked, axes=1)
        s = soft_fixed(np.log(np.maximum(s, LOG_FLOOR)), v.effective_lag, rate)
        return np.where(v.eligible, s, -np.inf), v.eligible
    return transform


def rrf_filtered(inputs, lr_lists: list, cf_lists: list, alpha: float, gate: bool, rate: float) -> list:
    """Clean RRF with the shared fixed soft filter applied to the merged pool."""
    if rate == 0:
        return rrf_lists(inputs, lr_lists, cf_lists, alpha, gate)
    lam = ORDER if np.isinf(rate) else rate
    return rrf_lists(inputs, lr_lists, cf_lists, alpha, gate, soft=(1.0, lam))
