"""One preparation for both splits of notebook v3, so validation and test share the pipeline.

`prepare_split` takes a verified reference cache (`scripts/run_references.py`), whose
`train.csv` is what models may learn from and whose `target.csv` holds the evaluated
processes, and builds everything the scorers need: context, daily activity, clean CF, LR's
full scores, TF-IDF per field variant, and P_H(activity) fitted on training rows only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from jth import systems as sis
from jth.activity import daily_states
from jth.activity_filters import order_keys
from jth.activity_model import HORIZONS, fit_activity_model, predict_log_activity, snapshots
from jth.clean_cf import clean_cf_scores
from jth.context import build_context
from jth.features import TOKEN_FIELDS, profile_tokens

SENSITIVE = {"llm_sex", "llm_nationality", "llm_age_bucket"}
RECRUITER_CHANGED = {"job_category", "expertise_area"}
ALL_FIELDS = "All fields"
NO_CATEGORY = "Without job_category and expertise_area"
TFIDF_VARIANTS = {
    ALL_FIELDS: dict(TOKEN_FIELDS),
    NO_CATEGORY: {k: v for k, v in TOKEN_FIELDS.items() if k not in RECRUITER_CHANGED},
    "LLM fields only": {k: v for k, v in TOKEN_FIELDS.items() if k.startswith("llm_")},
    "Recruiter fields only": {k: v for k, v in TOKEN_FIELDS.items() if not k.startswith("llm_")},
}
assert not any(SENSITIVE & set(f) for f in TFIDF_VARIANTS.values())


def identity(tokens):
    return tokens


def tfidf_name(variant: str) -> str:
    return f"tfidf:{variant}"


@dataclass
class Split:
    name: str
    cache: Path
    ctx: object
    train: pd.DataFrame
    target: pd.DataFrame
    states: dict
    inputs: sis.Inputs
    lr_tie: np.ndarray
    cand_index: pd.Index
    cand_rows: np.ndarray
    tfidf: dict = field(default_factory=dict)  # variant -> (Q all candidates, T jobs^T, vocabulary size)
    log_activity: dict = field(default_factory=dict)  # H -> (days x jobs) log P_H
    activity_keys: dict = field(default_factory=dict)  # H -> integer order keys of P_H
    activity_fit: dict = field(default_factory=dict)  # H -> snapshot rows and positive rate

    @property
    def first_day(self) -> int:
        return int(np.datetime64(min(self.states), "D").astype(int))


def _days(frame: pd.DataFrame) -> np.ndarray:
    return pd.to_datetime(frame["timestamp"]).to_numpy(dtype="datetime64[D]").astype(int)


def prepare_split(repo: Path, name: str, cache: Path, candidates: pd.DataFrame, jobs: pd.DataFrame,
                  evaluator, horizons=HORIZONS, variants=TFIDF_VARIANTS) -> Split:
    cache = Path(cache)
    ctx = build_context(repo, cache / "train.csv", cache / "target.csv", jobs, evaluator)
    train = pd.read_csv(cache / "train.csv", dtype=str)
    target = pd.read_csv(cache / "target.csv", dtype=str)
    states = daily_states(ctx, train, target)
    similarity = sp.csr_matrix(clean_cf_scores(ctx, train, target))

    keys = [(evaluator._parse_id(k[0]), k[1]) for k in json.loads((cache / "keys.json").read_text())]
    lr_rows = pd.Index(keys).get_indexer(ctx.keys)
    assert (lr_rows >= 0).all()
    assert [evaluator._parse_id(j) for j in json.loads((cache / "jobs.json").read_text())] == ctx.job_ids.tolist()
    lr = np.load(cache / "lr" / "scores_full.npy", mmap_mode="r")

    cand_index = pd.Index([evaluator._parse_id(x) for x in candidates["candidate_id"]])
    cand_rows = cand_index.get_indexer([k[0] for k in ctx.keys])
    assert (cand_rows >= 0).all()

    inputs = sis.Inputs(ctx, states, lr, lr_rows, similarity, {})
    split = Split(name, cache, ctx, train, target, states, inputs, np.arange(ctx.n_jobs), cand_index, cand_rows)

    # TF-IDF: vocabulary and IDF from profiles with a training process only.
    train_c, train_j = set(train["candidate_id"]), set(train["job_id"])
    for variant, fields in variants.items():
        corpus = (profile_tokens(candidates[candidates["candidate_id"].isin(train_c)], fields)
                  + profile_tokens(jobs[jobs["job_id"].isin(train_j)], fields))
        vec = TfidfVectorizer(analyzer=identity, sublinear_tf=True, norm="l2").fit(corpus)
        q = vec.transform(profile_tokens(candidates, fields)).tocsr()
        t = vec.transform(profile_tokens(jobs, fields)).T.tocsr()
        split.tfidf[variant] = (q, t, len(vec.vocabulary_))
        inputs.extra[tfidf_name(variant)] = (lambda ix, q=q, t=t: (q[cand_rows[ix]] @ t).toarray())

    # P_H(activity): weekly snapshots of training rows dated before the first query day.
    d_train = _days(train)
    j_train = ctx.job_index.get_indexer([evaluator._parse_id(x) for x in train["job_id"]])
    before = d_train < split.first_day
    day_list = sorted(states)
    for h in horizons:
        x, y = snapshots(d_train[before], j_train[before], ctx.job_dates, h, split.first_day)
        model = fit_activity_model(x, y)
        logp = predict_log_activity(model, states)
        split.log_activity[h] = np.stack([logp[d] for d in day_list])
        split.activity_keys[h] = order_keys(split.log_activity[h])
        split.activity_fit[h] = {"snapshots": int(len(y)), "positive rate": float(y.mean()), "model": model}
    return split


def tfidf_base(variant: str):
    name = tfidf_name(variant)
    return lambda v: v.inputs.extra[name](v.ix)


def multi_relevant(target: pd.DataFrame) -> dict:
    """Queries (candidate, day) with more than one process. The official `load_gold` keeps one."""
    sizes = target.groupby(["candidate_id", "timestamp"]).size()
    return {"processes": int(len(target)), "queries": int(len(sizes)),
            "queries with >1 process": int((sizes > 1).sum()),
            "share of queries (%)": float(100 * (sizes > 1).mean()),
            "processes not counted as relevant": int((sizes - 1).sum())}
