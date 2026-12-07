"""Exploratory boosting reranker mechanics, on invented data only."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from jth import boosting as bst
from jth.ranking import fast_ranks
from test_stage1 import ctx_of, frame


def test_pool_is_the_top_k_eligible_with_fixed_ties():
    scores = np.array([[0.1, 0.9, 0.5, 0.5, 0.8]])
    eligible = np.array([[True, False, True, True, True]])
    tie = np.array([0, 1, 3, 2, 4])
    assert bst.top_pool(scores, eligible, tie, 3).tolist() == [[4, 3, 2]]
    assert bst.top_pool(scores, eligible, tie, 6)[0, 4:].tolist() == [-1, -1]


def test_rerank_moves_only_inside_the_pool_and_matches_fast_ranks():
    rng = np.random.default_rng(0)
    n_q, n_jobs, k = 40, 60, 10
    base = rng.random((n_q, n_jobs))
    eligible = rng.random((n_q, n_jobs)) < 0.8
    tie = rng.permutation(n_jobs)
    gold = np.array([rng.choice(np.flatnonzero(e)) for e in eligible])
    base_ranks = fast_ranks(gold, np.where(eligible, base, -np.inf), eligible, tie)
    pool = bst.top_pool(base, eligible, tie, k)
    pred = rng.random((n_q, k))
    new = bst.rerank(base_ranks, pool, pred, gold, tie)
    inside = (pool == gold[:, None]).any(axis=1)
    assert np.array_equal(new[~inside], base_ranks[~inside])
    assert (new[inside] <= k).all()
    # Same result as ranking a full score row where the pool sits above everything else.
    full = np.where(eligible, base, -np.inf)
    rows = np.arange(n_q)[:, None]
    full[rows, pool] = 10 + pred
    assert np.array_equal(new, fast_ranks(gold, full, eligible, tie))


def test_past_jobs_use_only_days_before_the_query():
    ctx = ctx_of(["2020-01-01"] * 4, [("a", "2020-01-10"), ("a", "2020-01-12")], [2, 3])
    train = frame([("a", 0, "2020-01-05"), ("b", 1, "2020-01-06")])
    target = frame([("a", 2, "2020-01-10"), ("a", 3, "2020-01-12")])
    past = bst.past_jobs(ctx, train, target)
    assert past[0].tolist() == [0]  # the process of Jan 10 is not visible on Jan 10
    assert past[1].tolist() == [0, 2]


def test_history_features_mean_and_last_job():
    vectors = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [np.sqrt(0.5), np.sqrt(0.5)]]))
    pool = np.array([[2, 0], [1, -1]])
    out = bst.history_features(vectors, [np.array([0, 1]), np.array([], dtype=int)], pool)
    assert np.allclose(out[0, :, 0], 2)
    assert np.allclose(out[0, 0, 1:], [np.sqrt(0.5), np.sqrt(0.5)])  # job 2 vs jobs 0 and 1
    assert np.allclose(out[0, 1, 1:], [0.5, 0.0])  # job 0: mean of 1 and 0, last job (1) gives 0
    assert np.allclose(out[1], 0)  # no history
