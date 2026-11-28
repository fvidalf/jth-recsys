"""Stage 2: dynamic job profile built from the job's earlier candidates.

At day t, job j is represented by the vectors of the candidates of its processes dated before
t (a process of day t only counts from t + 1). A candidate is compared with that profile:

- mean: cosine between the candidate and the weighted sum of the earlier candidates' vectors.
  The profile is L2-normalized, so a job with many diverse candidates is not penalized and a
  job with a single one is not inflated by its cohesion.
- max: the highest weighted cosine with any single earlier candidate.

What counts as recent: a fixed window of w days (weight 1 if t - d ≤ w) or an exponential
decay exp(-(t - d) / τ) by the age of each process. A job with no earlier process scores 0.
Candidate vectors are the TF-IDF rows of the candidate side, fitted on training only and
already L2-normalized. No sensitive attribute enters the vectors.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp

WINDOWS = (7, 14, 30, 60, 90, np.inf)  # the hard-filter grid plus the whole history
TAUS = (7, 14, 28, 56, 112, 224, 448)  # decay constants in days, doubling (log grid of rates)
KINDS = ("mean", "max")


def _weights(age: np.ndarray, window=None, tau=None) -> np.ndarray:
    if tau is not None:
        return np.exp(-age / tau)
    return (age <= window).astype(float)


class JobProfiles:
    """Events and vectors of one split, to score any profile configuration."""

    def __init__(self, ctx, train: pd.DataFrame, target: pd.DataFrame, cand_vectors: sp.csr_matrix,
                 cand_index: pd.Index):
        parse = ctx.evaluator._parse_id
        events = pd.concat([train[["candidate_id", "job_id", "timestamp"]], target[["candidate_id", "job_id", "timestamp"]]])
        days = pd.to_datetime(events["timestamp"]).to_numpy(dtype="datetime64[D]").astype(int)
        jobs = ctx.job_index.get_indexer([parse(x) for x in events["job_id"]])
        cands = cand_index.get_indexer([parse(x) for x in events["candidate_id"]])
        assert (jobs >= 0).all() and (cands >= 0).all()
        order = np.argsort(days, kind="stable")
        self.ctx = ctx
        self.ev_day, self.ev_job, self.ev_cand = days[order], jobs[order], cands[order]
        self.vectors = sp.csr_matrix(cand_vectors, dtype=np.float64)
        self.query_rows = cand_index.get_indexer([k[0] for k in ctx.keys])
        assert (self.query_rows >= 0).all()
        self.by_day = defaultdict(list)
        for i, d in enumerate(ctx.days.astype(int)):
            self.by_day[int(d)].append(i)

    def history_mask(self) -> np.ndarray:
        """(queries x jobs) True where the job had a process before the query day."""
        out = np.zeros((len(self.ctx), self.ctx.n_jobs), dtype=bool)
        for day, ix in self.by_day.items():
            seen = np.unique(self.ev_job[self.ev_day < day])
            out[np.ix_(ix, seen)] = True
        return out

    def scores(self, kind: str, window=None, tau=None, dtype=np.float32) -> np.ndarray:
        """(queries x jobs) profile scores. Exactly one of `window` and `tau`."""
        assert kind in KINDS and (window is None) != (tau is None)
        n_jobs = self.ctx.n_jobs
        out = np.zeros((len(self.ctx), n_jobs), dtype=dtype)
        for day, ix in self.by_day.items():
            prior = np.flatnonzero(self.ev_day < day)
            if not len(prior):
                continue
            w = _weights((day - self.ev_day[prior]).astype(float), window, tau)
            keep = w > 0
            prior, w = prior[keep], w[keep]
            if not len(prior):
                continue
            q = self.vectors[self.query_rows[ix]]
            c = self.vectors[self.ev_cand[prior]]
            jobs = self.ev_job[prior]
            if kind == "mean":
                agg = sp.csr_matrix((w, (jobs, np.arange(len(prior)))), shape=(n_jobs, len(prior))) @ c
                norms = np.sqrt(np.asarray(agg.multiply(agg).sum(axis=1)).ravel())
                sim = (q @ agg.T).toarray()
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[ix] = np.where(norms > 0, sim / norms, 0.0)
            else:
                sim = (q @ c.T).toarray() * w  # queries x prior events
                order = np.argsort(jobs, kind="stable")
                jobs_sorted = jobs[order]
                starts = np.flatnonzero(np.r_[True, jobs_sorted[1:] != jobs_sorted[:-1]])
                best = np.maximum.reduceat(sim[:, order], starts, axis=1)
                out[np.ix_(ix, jobs_sorted[starts])] = best
        return out


def configurations() -> list:
    """Profile grid: kind x (window or decay), in a fixed order."""
    out = []
    for kind in KINDS:
        out += [{"kind": kind, "recency": "window", "w": w} for w in WINDOWS]
        out += [{"kind": kind, "recency": "decay", "tau": t} for t in TAUS]
    return out


def score_config(profiles: JobProfiles, config: dict) -> np.ndarray:
    if config["recency"] == "window":
        return profiles.scores(config["kind"], window=config["w"])
    return profiles.scores(config["kind"], tau=config["tau"])
