"""Notebook v3 mechanics, on invented data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from jth import activity_filters as af
from jth.ensemble import blend_filtered, normalized_components, rrf_filtered, simplex
from jth.grid import ladder, paired, run_grid
from jth.pipeline import multi_relevant
from jth.profile import JobProfiles, configurations
from jth.systems import lr_score, plain, ranks_from_lists, rrf_lists, soft_lr
from jth.uncertainty import BlockBootstrap
from test_stage1 import ctx_of, frame, small_inputs


# ---------------------------------------------------------------- filters
def test_rate_grid_has_both_limits_and_the_v2_rates():
    assert af.RATES[0] == 0 and np.isinf(af.RATES[-1])
    for tau in (7, 30, 90):
        for lam in (0.25, 0.5, 1.0):
            assert any(np.isclose(r, lam / tau) for r in af.RATES)
    assert list(af.RATES) == sorted(af.RATES)
    assert af.half_life(0) == np.inf and af.half_life(np.inf) == 0
    assert np.isclose(af.half_life(np.log(2) / 30), 30)


def test_infinite_rate_orders_by_inactivity_then_by_the_base():
    rng = np.random.default_rng(0)
    log_s = np.log(rng.random((4, 50)) + 1e-9)
    lag = rng.integers(0, 6, (4, 50)).astype(float)
    s = af.soft_fixed(log_s, lag, np.inf)
    for i in range(4):
        assert np.array_equal(np.argsort(-s[i], kind="stable"), np.lexsort((-log_s[i], lag[i])))
    assert np.array_equal(af.soft_fixed(log_s, lag, 0.0), log_s)


def test_infinite_lambda_orders_by_activity_then_by_the_base():
    rng = np.random.default_rng(1)
    log_s = np.log(rng.random((3, 40)) + 1e-9)
    log_p = np.log(rng.choice([0.01, 0.2, 0.5], size=(3, 40)))  # many ties, as in real snapshots
    keys = af.order_keys(log_p)
    s = af.soft_learned(log_s, log_p, keys, np.inf)
    for i in range(3):
        assert np.array_equal(np.argsort(-s[i], kind="stable"), np.lexsort((-log_s[i], -log_p[i])))


def test_order_keys_are_dense_ranks():
    keys = af.order_keys(np.array([[0.3, 0.1, 0.3, 0.9]]))
    assert keys.tolist() == [[1, 0, 1, 2]]


def test_fixed_rate_equals_the_v2_formula_for_lr():
    ctx, inp = small_inputs()
    base = lambda v: af.log_base(lr_score(v), v.eligible, probability=True)  # noqa: E731
    for tau, lam in [(30, 0.5), (90, 0.25), (7, 1.0)]:
        grid = run_grid(inp, base, [af.fixed(lam / tau)])[0]
        assert np.array_equal(grid, inp.ranks(soft_lr(tau, lam)))
    assert np.array_equal(run_grid(inp, base, [af.no_filter()])[0], inp.ranks(plain(lr_score)))


def test_grid_transforms_match_the_exact_lists():
    ctx, inp = small_inputs()
    base = lambda v: af.log_base(lr_score(v), v.eligible, probability=True)  # noqa: E731
    days = len(inp.states)
    log_p = np.log(np.random.default_rng(2).choice([0.05, 0.3], size=(days, ctx.n_jobs)))
    transforms = [af.fixed(np.inf), af.hard(14, 7), af.learned(log_p, af.order_keys(log_p), np.inf),
                  af.learned(log_p, af.order_keys(log_p), 0.5)]
    for t, ranks in zip(transforms, run_grid(inp, base, transforms)):
        lists = inp.lists(lambda v, t=t: t(v, base(v)))
        assert np.array_equal(ranks, ranks_from_lists(ctx, lists))


def test_activity_only_control_ignores_the_base_model():
    ctx, inp = small_inputs()
    a = run_grid(inp, lambda v: np.zeros(v.eligible.shape), [af.fixed(np.inf)])[0]
    b = run_grid(inp, lambda v: np.zeros(v.eligible.shape), [af.fixed(0.01)])[0]
    assert np.array_equal(a, b)  # with a constant score any positive rate gives the same order


# ---------------------------------------------------------------- ensembles
def test_simplex_sizes_and_sums():
    assert [len(simplex(k)) for k in (2, 3, 4)] == [5, 15, 35]
    assert all(np.isclose(sum(w), 1) for w in simplex(4))
    assert len(simplex(3, positive=True)) == 3
    assert simplex(2)[0] == (1.0, 0.0)


def test_blend_with_one_component_equals_that_component():
    ctx, inp = small_inputs()
    comps = normalized_components([lr_score, lambda v: v.inputs.sim_rows(v.ix)])
    one = run_grid(inp, comps, [blend_filtered((1.0, 0.0), 0.0)])[0]
    assert np.array_equal(one, inp.ranks(plain(lr_score)))


def test_constant_component_adds_nothing():
    ctx, inp = small_inputs()
    comps = normalized_components([lr_score, lambda v: np.ones(v.eligible.shape)])
    a = run_grid(inp, comps, [blend_filtered((0.5, 0.5), 0.02)])[0]
    b = run_grid(inp, normalized_components([lr_score]), [blend_filtered((1.0,), 0.02)])[0]
    assert np.array_equal(a, b)


def test_clean_rrf_without_filter_is_plain_rrf():
    ctx, inp = small_inputs()
    first, second = inp.lists(plain(lr_score)), inp.lists(plain(lambda v: v.inputs.sim_rows(v.ix)))
    a = rrf_filtered(inp, first, second, 0.5, True, 0.0)
    b = rrf_lists(inp, first, second, 0.5, True)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    with_filter = rrf_filtered(inp, first, second, 0.5, True, 0.05)
    assert all(len(x) <= 1000 for x in with_filter)


# ---------------------------------------------------------------- comparisons
def test_ladder_differences_are_paired_and_zero_against_itself():
    days = np.datetime64("2020-01-01", "D") + np.arange(40)
    ctx = ctx_of(["2020-01-01"] * 3, [("c", str(d)) for d in days], [0] * 40, warm=np.arange(40) % 2 == 0)
    boot = BlockBootstrap(days, n=200)
    a = np.where(np.arange(40) % 3 == 0, 1.0, 4.0)
    p = paired(boot, a, a, np.ones(40, dtype=bool), ctx.warm)
    assert p["Δ"] == p["low"] == p["high"] == 0
    t = ladder(ctx, boot, [("A", a, {}), ("B", np.full(40, 2.0), {})], a, np.ones(40, dtype=bool))
    # B (rank 2 everywhere, MRR 0.5) minus A (MRR 0.5125).
    assert t.loc[0, "Δ vs previous step"] == "" and t.loc[1, "Δ vs previous step"].startswith("-0.013")


# ---------------------------------------------------------------- data
def test_multi_relevant_counts_queries_and_extra_processes():
    target = pd.DataFrame({"candidate_id": ["a", "a", "a", "b", "c", "c"],
                           "timestamp": ["2020-01-01"] * 3 + ["2020-01-01", "2020-01-02", "2020-01-03"]})
    m = multi_relevant(target)
    assert m["queries"] == 4 and m["queries with >1 process"] == 1 and m["processes not counted as relevant"] == 2


# ---------------------------------------------------------------- job profile
def _profiles():
    # Candidates: 0 and 1 share token A, 2 has token B, 3 (the query) has A.
    vec = sp.csr_matrix(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.6, 0.8]]))
    cand_index = pd.Index(["c0", "c1", "c2", "q", "q2"])
    keys = [("q", "2020-01-10"), ("q2", "2020-01-10"), ("q", "2020-01-20")]
    ctx = ctx_of(["2020-01-01"] * 3, keys, [0, 0, 1])
    ctx.evaluator.__dict__["_parse_id"] = lambda x: x
    ctx.job_index = pd.Index(["j0", "j1", "j2"])
    train = pd.DataFrame({"candidate_id": ["c0", "c2"], "job_id": ["j0", "j0"], "timestamp": ["2020-01-02", "2020-01-08"]})
    target = pd.DataFrame({"candidate_id": ["q", "q2", "c1"], "job_id": ["j0", "j0", "j1"],
                           "timestamp": ["2020-01-10", "2020-01-10", "2020-01-10"]})
    return JobProfiles(ctx, train, target, vec, cand_index)


def test_profile_uses_only_earlier_processes_and_scores_zero_without_history():
    p = _profiles()
    mean = p.scores("mean", window=np.inf)
    # Jan 10: j0 had c0 (A) and c2 (B); j1 and j2 had nobody yet (c1's process is that same day).
    assert np.isclose(mean[0, 0], 1 / np.sqrt(2)) and mean[0, 1] == 0 and mean[0, 2] == 0
    # Jan 20: j1 now has c1.
    assert np.isclose(mean[2, 1], 1.0)
    assert p.history_mask()[0].tolist() == [True, False, False]


def test_profile_max_window_and_decay():
    p = _profiles()
    mx = p.scores("max", window=np.inf)
    assert np.isclose(mx[0, 0], 1.0) and np.isclose(mx[1, 0], 0.8)  # q2 is closest to c2
    short = p.scores("max", window=5)  # on Jan 10 only c2 (Jan 8) is within 5 days
    assert np.isclose(short[0, 0], 0.0) and np.isclose(short[1, 0], 0.8)
    dec = p.scores("mean", tau=7)
    w0, w2 = np.exp(-8 / 7), np.exp(-2 / 7)
    assert np.isclose(dec[0, 0], w0 / np.hypot(w0, w2), atol=1e-6)
    assert len(configurations()) == 2 * (6 + 7)
