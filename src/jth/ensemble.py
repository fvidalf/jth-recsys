"""Ensembles of notebook v3: blends of several components, and RRF.

- Weighted blend (A): `Σ_k w_k norm(s_k)`, with `norm` the per-query min-max into [ε, 1] of v2
  and weights on a simplex grid of steps of 0.05 (it contains the 0.25 grid of v2). The
  shared activity filter is applied after combining: `log(blend) - r Δ`. A component with
  nothing to say about a query (CF on a new candidate, the Stage 2 component on a job without
  history) is a constant row, so it adds nothing to the order. There is no gate.
- Nested ladder: `step_k = (1 - β_k) step_{k-1} + β_k norm(s_k)`. Each step keeps the earlier
  proportions and adds one component, so it changes one thing. It is a weighted blend with the
  weights of `nested_weights`.
- Blend by history bin (B): one weight vector per bin of candidate history (0, 1, 2+), chosen
  per bin over the runs of A, since MRR is a mean over queries (Jahrer et al. 2010).
- Learned blend (C): feature-weighted linear stacking (Sill et al. 2009) over the normalized
  components and `norm(-Δ)`, fitted with a pairwise logistic loss. It learns its own activity
  penalty, so it doesn't use the shared filter.
- Clean RRF: weighted reciprocal-rank fusion of LR and clean-CF lists, with the shared filter
  on the merged pool (`jth.systems.rrf_lists`).
"""
from __future__ import annotations

from itertools import product

import numpy as np

from jth.activity_filters import LOG_FLOOR, ORDER, soft_fixed
from jth.fusion import fit_pairwise, fwls_pairs, fwls_score, history_bins, minmax_rows, sample_negatives
from jth.systems import rrf_lists

STEP = 0.05
BETAS = tuple(round(i * STEP, 2) for i in range(int(round(1 / STEP)) + 1))
FWLS_C = (0.01, 0.1, 1.0, 10.0)


def simplex(k: int, step: float = STEP, positive: bool = False) -> list:
    """Weight vectors of length k on a grid of `step`, summing to one, in lexicographic order.

    `positive` keeps only vectors with every weight above zero (all components present).
    """
    n = int(round(1 / step))
    out = []
    for combo in product(range(n + 1), repeat=k):
        if sum(combo) == n and (not positive or min(combo) > 0):
            out.append(tuple(round(c / n, 10) for c in combo))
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


# ------------------------------------------------------------------ nested ladder
def nested_weights(betas) -> tuple:
    """Simplex weights of the nested step with these β (one per added component).

    With components (c_0, c_1, ..., c_m) and betas (β_1, ..., β_m):
    step_1 = (1-β_1) c_0 + β_1 c_1, step_k = (1-β_k) step_{k-1} + β_k c_k.
    """
    w = np.array([1.0])
    for b in betas:
        w = np.append((1 - b) * w, b)
    return tuple(float(round(x, 12)) for x in w)


# ------------------------------------------------------------------ B: one weight vector per bin
def per_query_quality(ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return 1 / ranks, np.where(ranks <= 10, 1 / np.log2(ranks + 1), 0.0)


def best_per_bin(ranks_by_config: list, bins: np.ndarray, mask: np.ndarray) -> tuple[dict, np.ndarray]:
    """Best configuration per bin on `mask`: MRR, then nDCG@10, then the first one in order.

    Returns {bin: index of the chosen configuration} and the per-query ranks of the combined
    system (each query takes the ranks of its bin's configuration), on every query.
    """
    chosen, out = {}, np.full(len(bins), np.inf)
    for b in np.unique(bins):
        sel = (bins == b) & mask
        best, key = 0, None
        for k, r in enumerate(ranks_by_config):
            rr, nd = per_query_quality(r[sel])
            this = (rr.mean() if sel.any() else 0.0, nd.mean() if sel.any() else 0.0)
            if key is None or this > key:
                best, key = k, this
        chosen[int(b)] = best
        out[bins == b] = ranks_by_config[best][bins == b]
    return chosen, out


def blend_by_bin_filtered(weights_by_bin: dict, rate: float):
    """Grid transform over `normalized_components`: per-query weights by history bin, then the filter."""
    def transform(v, stacked):
        bins = history_bins(v.history)
        w = np.array([weights_by_bin[int(b)] for b in bins], dtype=float)  # queries x components
        s = np.einsum("qk,kqj->qj", w, stacked)
        s = soft_fixed(np.log(np.maximum(s, LOG_FLOOR)), v.effective_lag, rate)
        return np.where(v.eligible, s, -np.inf), v.eligible
    return transform


# ------------------------------------------------------------------ C: learned blend (FWLS)
def fwls_inputs(v, components: list) -> list:
    """norm of each component and norm(-Δ), so the model can express the soft filter itself."""
    return [minmax_rows(c(v), v.eligible) for c in components] + [minmax_rows(-v.effective_lag, v.eligible)]


def fit_fwls(inputs_obj, components: list, fit_mask: np.ndarray, c: float, n_uniform: int = 60, n_hard: int = 20,
             seed: int = 42) -> np.ndarray:
    """Pairs of the correct job against uniform eligible jobs and the first component's top jobs."""
    rows = []
    for v in inputs_obj.chunks(fit_mask):
        x = fwls_inputs(v, components)
        negatives = sample_negatives(v.gold, v.eligible, x[0], n_uniform, n_hard, seed=seed + int(v.ix[0]))
        rows.append(fwls_pairs(x, v.meta, v.gold, negatives, np.ones(len(v.ix), dtype=bool)))
    return fit_pairwise(np.concatenate(rows), c=c, seed=seed)


def fwls_scorer(components: list, weights: np.ndarray):
    def score(v):
        s = fwls_score(fwls_inputs(v, components), v.meta, weights)
        return np.where(v.eligible, s, -np.inf), v.eligible
    return score


def inner_split(days: np.ndarray, mask: np.ndarray, share: float = 2 / 3) -> tuple[np.ndarray, np.ndarray]:
    """Split `mask` in time: the first `share` of its queries (by day) to fit, the rest to control."""
    d = np.sort(days[mask])
    cut = d[int(len(d) * share)]
    return mask & (days < cut), mask & (days >= cut)


def select_fwls(inputs_obj, components: list, mask: np.ndarray, days: np.ndarray, cs=FWLS_C, seed: int = 42):
    """Regularization chosen inside `mask` (fit on its first 2/3, MRR on the last 1/3), then refit on `mask`.

    Returns (chosen C, weights fitted on the whole `mask`, table of the inner control).
    """
    fit, control = inner_split(days, mask)
    rows, best = [], None
    for c in cs:
        w = fit_fwls(inputs_obj, components, fit, c, seed=seed)
        r = inputs_obj.ranks(fwls_scorer(components, w))
        rr, nd = per_query_quality(r[control])
        rows.append({"C": c, "MRR inner control": rr.mean(), "nDCG@10 inner control": nd.mean()})
        if best is None or (rr.mean(), nd.mean()) > best[0]:
            best = ((rr.mean(), nd.mean()), c)
    c = best[1]
    return c, fit_fwls(inputs_obj, components, mask, c, seed=seed), rows
