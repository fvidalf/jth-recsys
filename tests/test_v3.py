"""Notebook v3 mechanics, on invented data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from jth import activity_filters as af
from jth.ensemble import (BETAS, best_per_bin, blend_by_bin_filtered, blend_filtered, fit_fwls, fwls_scorer,
                          nested_weights, normalized_components, rrf_filtered, select_fwls, simplex)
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
    assert [len(simplex(k, 0.25)) for k in (2, 3, 4)] == [5, 15, 35]
    assert [len(simplex(k)) for k in (2, 4)] == [21, 1771]
    assert all(np.isclose(sum(w), 1) for w in simplex(4))
    assert len(simplex(3, 0.25, positive=True)) == 3
    assert simplex(2)[0] == (1.0, 0.0)


def test_fine_simplex_contains_the_v2_grid():
    fine = set(simplex(4))
    assert all(w in fine for w in simplex(4, 0.25))
    assert BETAS[0] == 0.0 and BETAS[-1] == 1.0 and len(BETAS) == 21


def test_nested_weights_build_each_step_from_the_previous_one():
    assert nested_weights([]) == (1.0,)
    assert nested_weights([0.25]) == (0.75, 0.25)
    w = nested_weights([0.25, 0.4, 0.5])
    assert np.isclose(sum(w), 1) and np.isclose(w[3], 0.5) and np.isclose(w[2], 0.2)
    assert np.isclose(w[0] / w[1], 3)  # the proportions of step 1 are kept
    assert nested_weights([0.3, 0.0]) == (0.7, 0.3, 0.0)


def test_nested_step_with_zero_beta_equals_the_previous_step():
    ctx, inp = small_inputs()
    two = [lr_score, lambda v: v.inputs.sim_rows(v.ix)]
    three = two + [lambda v: np.random.default_rng(int(v.ix[0])).random(v.eligible.shape)]
    a = run_grid(inp, normalized_components(two), [blend_filtered(nested_weights([0.3]), 0.02)])[0]
    b = run_grid(inp, normalized_components(three), [blend_filtered(nested_weights([0.3, 0.0]), 0.02)])[0]
    assert np.array_equal(a, b)


def test_best_per_bin_picks_each_bin_separately():
    bins = np.array([0, 0, 1, 1, 2, 2])
    r1 = np.array([1, 1, 5, 5, 2, 2], dtype=float)
    r2 = np.array([3, 3, 1, 1, 2, 2], dtype=float)
    chosen, ranks = best_per_bin([r1, r2], bins, np.ones(6, dtype=bool))
    assert chosen == {0: 0, 1: 1, 2: 0}  # exact tie in bin 2 goes to the first configuration
    assert ranks.tolist() == [1, 1, 1, 1, 2, 2]


def test_blend_by_bin_with_equal_weights_equals_the_plain_blend():
    ctx, inp = small_inputs()
    comps = normalized_components([lr_score, lambda v: v.inputs.sim_rows(v.ix)])
    w = (0.6, 0.4)
    a = run_grid(inp, comps, [blend_by_bin_filtered({0: w, 1: w, 2: w}, 0.02)])[0]
    b = run_grid(inp, comps, [blend_filtered(w, 0.02)])[0]
    assert np.array_equal(a, b)


def test_blend_by_bin_ranks_match_best_per_bin():
    ctx, inp = small_inputs()
    comps = normalized_components([lr_score, lambda v: v.inputs.sim_rows(v.ix)])
    grid = simplex(2, 0.25)
    ranks = run_grid(inp, comps, [blend_filtered(w, 0.02) for w in grid])
    bins = np.minimum(ctx.history, 2)
    chosen, combined = best_per_bin(ranks, bins, np.ones(len(ctx), dtype=bool))
    direct = run_grid(inp, comps, [blend_by_bin_filtered({b: grid[k] for b, k in chosen.items()}, 0.02)])[0]
    assert np.array_equal(direct, combined)


def test_fwls_with_components_learns_and_ranks_every_query():
    ctx, inp = small_inputs()
    comps = [lr_score, lambda v: v.inputs.sim_rows(v.ix)]
    w = fit_fwls(inp, comps, np.ones(len(ctx), dtype=bool), c=1.0, n_uniform=20, n_hard=5)
    assert w.shape == (3 * 3,)  # (2 components + activity) x 3 meta-features
    r = inp.ranks(fwls_scorer(comps, w))
    assert (r >= 1).all()
    days = ctx.days.astype(int)
    c, w_full, rows = select_fwls(inp, comps, np.ones(len(ctx), dtype=bool), days, cs=(0.1, 1.0))
    assert c in (0.1, 1.0) and len(rows) == 2 and w_full.shape == w.shape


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


# ---------------------------------------------------------------- Stage 2: job GRU
def _sequences():
    from jth.sequential import JobSequences
    rng = np.random.default_rng(0)
    n_c = 40
    cand_index = pd.Index([f"c{i}" for i in range(n_c)])
    vecs = sp.csr_matrix(rng.random((n_c, 12)) * (rng.random((n_c, 12)) < 0.5))
    keys = [("c30", "2020-01-20"), ("c31", "2020-01-20"), ("c32", "2020-01-25")]
    ctx = ctx_of(["2020-01-01"] * 4, keys, [0, 1, 0])
    train = frame([(f"c{i}", i % 3, f"2020-01-{1 + i % 9:02d}") for i in range(27)])
    target = frame([("c30", 0, "2020-01-20"), ("c31", 1, "2020-01-20"), ("c33", 2, "2020-01-22"),
                    ("c32", 0, "2020-01-25")])
    return ctx, train, target, vecs, cand_index


def test_gru_scores_jobs_without_history_last_and_scores_unseen_candidates():
    from jth.sequential import GRUConfig, JobSequences
    ctx, train, target, vecs, cand_index = _sequences()
    seqs = JobSequences(ctx, train, target, vecs, cand_index, svd_dim=4)
    for score in ("dot", "cos"):
        model = seqs.train(GRUConfig(hidden=8, epochs=2, svd_dim=4, score=score))
        s = seqs.scores(model)
        assert s.shape == (3, 4) and np.isfinite(s).all()
        # Job 3 never has a process: one unit below the lowest job with history, in every row.
        assert np.allclose(s[:, 3], s[:, :3].min(axis=1) - 1)
        # c30-c32 never appear in training and still get distinct logits (no sigmoid saturation).
        assert len(np.unique(np.round(s[:, :3], 8))) > 1


def test_gru_training_scores_each_day_with_the_state_before_it(monkeypatch):
    """Day t's processes are scored before day t's step, against every job seen before t, with the
    right target index; jobs first seen on day t are not targets that day."""
    import torch
    from jth.sequential import GRUConfig, JobSequences
    calls = []
    original_step, original_ce = JobSequences._step, torch.nn.functional.cross_entropy

    def step(self, model, H, seen, day_jobs, day_cands, xt):
        calls.append(("step", sorted(day_jobs.tolist()), sorted(np.flatnonzero(seen).tolist())))
        return original_step(self, model, H, seen, day_jobs, day_cands, xt)

    def ce(logits, target, **kw):
        calls.append(("loss", tuple(logits.shape), target.tolist()))
        return original_ce(logits, target, **kw)

    monkeypatch.setattr(JobSequences, "_step", step)
    monkeypatch.setattr(torch.nn.functional, "cross_entropy", ce)
    rng = np.random.default_rng(1)
    cand_index = pd.Index([f"c{i}" for i in range(10)])
    vecs = sp.csr_matrix(rng.random((10, 6)))
    ctx = ctx_of(["2020-01-01"] * 3, [("c9", "2020-01-10")], [0])
    train = frame([("c0", 0, "2020-01-02"),
                   ("c1", 0, "2020-01-03"), ("c2", 1, "2020-01-03"),
                   ("c3", 1, "2020-01-04"), ("c4", 2, "2020-01-04"), ("c5", 0, "2020-01-04")])
    target = frame([("c9", 0, "2020-01-10")])
    seqs = JobSequences(ctx, train, target, vecs, cand_index, svd_dim=3)
    seqs.train(GRUConfig(hidden=4, epochs=1, svd_dim=3))
    assert calls == [
        ("step", [0], []),                      # Jan 2: nothing seen yet, no loss
        ("loss", (1, 1), [0]),                  # Jan 3: pool [job 0]; job 1 is new that day
        ("step", [0, 1], [0]),
        ("loss", (2, 2), [1, 0]),               # Jan 4: pool [0, 1]; targets job 1 and job 0
        ("step", [0, 1, 2], [0, 1]),
    ]


def test_gru_uses_only_earlier_events():
    from jth.sequential import GRUConfig, JobSequences
    ctx, train, target, vecs, cand_index = _sequences()
    seqs = JobSequences(ctx, train, target, vecs, cand_index, svd_dim=4)
    model = seqs.train(GRUConfig(hidden=8, epochs=1, svd_dim=4))
    base = seqs.scores(model)
    # Change the candidates of the target events of the query day (Jan 20) and later: the Jan 20
    # scores can't move. The Jan 22 event of job 2 must move job 2 on Jan 25 only.
    target2 = target.copy()
    target2.loc[target2["timestamp"] >= "2020-01-20", "candidate_id"] = "c39"
    target2.loc[0, "candidate_id"], target2.loc[1, "candidate_id"] = "c30", "c31"  # keep the queries themselves
    s2 = JobSequences(ctx, train, target2, vecs, cand_index, svd_dim=4).scores(model)
    assert np.allclose(base[:2], s2[:2])
    assert not np.isclose(base[2, 2], s2[2, 2])


def test_gru_training_is_deterministic():
    from jth.sequential import GRUConfig, JobSequences
    ctx, train, target, vecs, cand_index = _sequences()
    seqs = JobSequences(ctx, train, target, vecs, cand_index, svd_dim=4)
    a = seqs.scores(seqs.train(GRUConfig(hidden=8, epochs=2, svd_dim=4)))
    b = seqs.scores(seqs.train(GRUConfig(hidden=8, epochs=2, svd_dim=4)))
    assert np.array_equal(a, b)


def test_gru_epoch_snapshots_equal_shorter_training(tmp_path):
    from jth.sequential import GRUConfig, JobSequences, train_cached
    ctx, train, target, vecs, cand_index = _sequences()
    seqs = JobSequences(ctx, train, target, vecs, cand_index, svd_dim=4)
    train_cached(seqs, GRUConfig(hidden=8, epochs=3, svd_dim=4), tmp_path)
    loaded = train_cached(seqs, GRUConfig(hidden=8, epochs=2, svd_dim=4), tmp_path)
    fresh = seqs.train(GRUConfig(hidden=8, epochs=2, svd_dim=4))
    assert np.array_equal(seqs.scores(loaded), seqs.scores(fresh))


# ---------------------------------------------------------------- decomposition of clean CF
def _cf_case():
    # Candidate a saw jobs 0 and 1. Job 2 co-occurs with both (through x and y), with different
    # similarities, so summing and overwriting differ on job 2.
    ctx = ctx_of(["2020-01-01"] * 5, [("a", "2020-01-10")], [2])
    train = frame([("x", 0, "2020-01-01"), ("x", 2, "2020-01-01"), ("y", 1, "2020-01-02"), ("y", 2, "2020-01-02"),
                   ("z", 1, "2020-01-02"), ("a", 0, "2020-01-03"), ("a", 1, "2020-01-04")])
    target = frame([("a", 2, "2020-01-10"), ("w", 3, "2020-01-20")])
    return ctx, train, target


def test_cf_overwrite_keeps_the_last_past_job_in_index_order():
    from jth.clean_cf import clean_cf_scores
    ctx, train, target = _cf_case()
    total = clean_cf_scores(ctx, train, target, "sum")[0]
    last = clean_cf_scores(ctx, train, target, "overwrite")[0]
    # pop: job0 2 (x, a), job1 3 (y, z, a), job2 2 (x, y). sim(0,2) = 1/2, sim(1,2) = 1/sqrt(6).
    assert np.isclose(total[2], 0.5 + 1 / np.sqrt(6))
    assert np.isclose(last[2], 1 / np.sqrt(6))  # job 1 comes after job 0
    assert total[0] == last[0] == 0 and total[1] == last[1] == 0  # seen jobs are excluded


def test_official_catalog_uses_target_jobs_and_in_catalog_puts_the_rest_last():
    from jth.clean_cf import in_catalog, official_catalog
    ctx, train, target = _cf_case()
    cat = official_catalog(ctx, train, target)
    assert cat.tolist() == [True, True, True, True, False]  # job 3 only appears on Jan 20 (future)
    s = in_catalog(np.array([[0.0, 0.0, 0.3, 0.0, 0.9]]), cat)
    assert s[0, 4] < s[0, :4].min()


def test_run_grid_does_not_depend_on_the_number_of_workers():
    ctx, inp = small_inputs()
    comps = normalized_components([lr_score, lambda v: v.inputs.sim_rows(v.ix)])
    ts = [blend_filtered(w, 0.02) for w in simplex(2)]
    a, b = run_grid(inp, comps, ts, workers=1), run_grid(inp, comps, ts, workers=6)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_gru_epoch_models_read_back_the_same_models(tmp_path):
    from jth.sequential import GRUConfig, JobSequences, epoch_models
    ctx, train, target, vecs, cand_index = _sequences()
    seqs = JobSequences(ctx, train, target, vecs, cand_index, svd_dim=4)
    cfg = GRUConfig(hidden=8, epochs=2, svd_dim=4, score="cos")
    first = [seqs.scores(m) for m in epoch_models(seqs, cfg, tmp_path)]
    again = [seqs.scores(m) for m in epoch_models(seqs, cfg, tmp_path)]
    assert len(first) == 2 and all(np.array_equal(a, b) for a, b in zip(first, again))
    assert np.array_equal(first[1], seqs.scores(seqs.train(cfg)))
