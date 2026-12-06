"""Exploratory boosting reranker, validation only (decision of 2026-12-06).

One XGBoost model (logistic objective) reorders the top `K` jobs of a base system for each
query. It sees, per (query, job) pair:

- the official LR's pair features, from its own code (`build_features`, temporal trio on);
- the job's activity before the query day (days since its last process, age, decayed and total
  process counts);
- the candidate's history: number of earlier processes and the content similarity between the
  job and the candidate's earlier jobs (mean over them, and with the last one), as groups 4 and
  5 of Volkovs et al. 2017;
- the scores of our components (LR, clean CF, TF-IDF, profile), raw and min-max normalized
  per query as the blends use them.

The "pure" variant drops the component scores, so the model works from raw signals only. The
pool always comes from the base system. Jobs outside it keep the base order below the pool.
Every feature uses only processes from before the query day.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from jth.fusion import minmax_rows
from jth.ranking import TOP_K

ACTIVITY = ["days since last process", "has a process", "age", "decayed count 7", "decayed count 30",
            "decayed count 90", "process count"]
HISTORY = ["candidate history", "content sim. mean of past jobs", "content sim. last job"]
SCORES = ["LR score", "CF score", "TF-IDF score", "profile score",
          "LR norm.", "CF norm.", "TF-IDF norm.", "profile norm."]


def load_official_lr(repo: Path):
    """The official LR module, imported without writing bytecode into the submodule."""
    sys.dont_write_bytecode = True
    path = Path(repo) / "external" / "JTH" / "code" / "baselines" / "feature_classifier_baseline.py"
    spec = importlib.util.spec_from_file_location("jth_official_lr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def top_pool(scores: np.ndarray, eligible: np.ndarray, tie: np.ndarray, k: int) -> np.ndarray:
    """(queries x k) job positions: the base system's top k eligible jobs, ties by `tie`.

    Rows with fewer than k eligible jobs are padded with -1.
    """
    out = np.full((len(scores), k), -1, dtype=np.int64)
    for q in range(len(scores)):
        idx = np.flatnonzero(eligible[q])
        top = idx[np.lexsort((tie[idx], -scores[q, idx]))[:k]]
        out[q, :len(top)] = top
    return out


def past_jobs(ctx, train: pd.DataFrame, target: pd.DataFrame) -> list:
    """For each query, the candidate's job positions with a process before the query day, oldest first."""
    parse = ctx.evaluator._parse_id
    events = pd.concat([train[["candidate_id", "job_id", "timestamp"]], target[["candidate_id", "job_id", "timestamp"]]])
    days = pd.to_datetime(events["timestamp"]).to_numpy(dtype="datetime64[D]").astype(int)
    cands = np.array([parse(c) for c in events["candidate_id"]], dtype=object)
    jobs = ctx.job_index.get_indexer([parse(j) for j in events["job_id"]])
    order = np.argsort(days, kind="stable")
    by_cand: dict = {}
    for k in order:
        by_cand.setdefault(cands[k], []).append((days[k], jobs[k]))
    out = []
    for (cand, _), day in zip(ctx.keys, ctx.days.astype(int)):
        out.append(np.array([j for d, j in by_cand.get(cand, []) if d < day], dtype=np.int64))
    return out


def history_features(job_vectors: sp.csr_matrix, past: list, pool: np.ndarray) -> np.ndarray:
    """(queries x k x 3): history size, mean content similarity to past jobs, similarity to the last one.

    `job_vectors` holds one L2-normalized row per job.
    """
    out = np.zeros(pool.shape + (3,))
    for q, p in enumerate(past):
        out[q, :, 0] = len(p)
        if not len(p):
            continue
        cols = np.maximum(pool[q], 0)
        sims = (job_vectors[p] @ job_vectors[cols].T).toarray()
        out[q, :, 1] = sims.mean(axis=0)
        out[q, :, 2] = sims[-1]
    return out


def activity_features(view, pool: np.ndarray) -> np.ndarray:
    """(queries x k x 7) job activity at the start of each query day."""
    inp = view.inputs
    d = view.day[:, None]
    lag = inp.lag[d, pool]
    cols = [np.where(np.isfinite(lag), lag, -1.0), np.isfinite(lag).astype(float),
            np.nan_to_num(inp.age[d, pool], nan=-1.0),
            inp.decay[7][d, pool], inp.decay[30][d, pool], inp.decay[90][d, pool], inp.count[d, pool]]
    return np.stack(cols, axis=-1)


def score_features(view, components: list, pool: np.ndarray) -> np.ndarray:
    """(queries x k x 2c): each component's raw score and its per-query [ε, 1] normalization."""
    rows = np.arange(len(pool))[:, None]
    raw, norm = [], []
    for c in components:
        s = c(view)
        raw.append(s[rows, pool])
        norm.append(minmax_rows(s, view.eligible)[rows, pool])
    return np.stack(raw + norm, axis=-1)


def lr_pair_features(lr_module, cand_store: dict, job_store: dict, cand_raw: list, job_raw: np.ndarray,
                     days: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """(queries x k x n) official LR features for each (candidate, pool job) at the query day."""
    n = len(lr_module.FEATURE_NAMES)
    out = np.zeros(pool.shape + (n,))
    for q in range(len(pool)):
        c = cand_store[cand_raw[q]]
        ts = pd.Timestamp(days[q])
        for k, j in enumerate(pool[q]):
            if j >= 0:
                out[q, k] = lr_module.build_features(c, job_store[job_raw[j]], ts, "c2j", True)
    return out


def rerank(base_ranks: np.ndarray, pool: np.ndarray, pred: np.ndarray, gold_idx: np.ndarray,
           tie: np.ndarray) -> np.ndarray:
    """Ranks after reordering the pool by `pred` (ties by `tie`). Outside the pool, the base rank stays.

    The pool is the base system's top k, so a relevant job outside it already ranks below k.
    """
    out = base_ranks.astype(float).copy()
    k = pool.shape[1]
    for q in range(len(pool)):
        hit = np.flatnonzero(pool[q] == gold_idx[q])
        if not len(hit):
            assert base_ranks[q] > k, "A relevant job outside the pool must rank below it."
            continue
        valid = pool[q] >= 0
        g = pred[q, hit[0]]
        gt = tie[gold_idx[q]]
        ahead = valid & ((pred[q] > g) | ((pred[q] == g) & (tie[np.maximum(pool[q], 0)] < gt)))
        r = ahead.sum() + 1
        out[q] = r if r <= TOP_K else np.inf
    return out


def fit_xgb(X: np.ndarray, y: np.ndarray, depth: int, rounds: int, seed: int = 42, threads: int = 8):
    import xgboost as xgb
    params = {"objective": "binary:logistic", "eta": 0.05, "max_depth": depth, "subsample": 0.8,
              "colsample_bytree": 0.8, "min_child_weight": 1.0, "tree_method": "hist", "seed": seed,
              "nthread": threads, "eval_metric": "logloss"}
    return xgb.train(params, xgb.DMatrix(X, label=y), num_boost_round=rounds)


def predict(model, X: np.ndarray, rounds: int | None = None) -> np.ndarray:
    import xgboost as xgb
    rng = (0, rounds) if rounds else (0, 0)
    return model.predict(xgb.DMatrix(X), iteration_range=rng)
