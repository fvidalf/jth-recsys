"""Stage 2, sequential version: a GRU over each job's sequence of candidates (GRU4Rec adapted).

GRU4Rec (Hidasi et al. 2016) reads item ids and scores the next id of a session. Here the
"items" of a job's sequence are candidates, most of them new, so ids work neither at the input
nor at the output. The adaptation follows the content-based route of Recformer (Li et al.
2023) with a GRU over TF-IDF vectors:

- Input: the candidate-side TF-IDF vectors of the dynamic profile, reduced to 64 dimensions by
  a truncated SVD fitted on the candidates of the stage's training processes and L2-normalized
  (as the profile's vectors), then a learned linear projection P.
- One GRU step per (job, day): the mean of P x over the candidates of that job's processes of
  that day (timestamps are dates, so the order inside a day is only the file order).
- Score: <h_j(before t), P x_c>, with the same P (shared weights), so a candidate never seen in
  training can be scored. `score="cos"` uses the cosine times a learned temperature instead, so
  the norm of a job's state cannot act as a job-level (popularity-like) score.
- Training follows the task (c2j): for each training process (c, j, t) whose job has history
  before t, cross-entropy of c against the states of every job created by t with history before
  t, the set the evaluation scores. The day's steps are applied after its processes are scored.
  Backpropagation is truncated every `bptt_days` days, with one optimizer step per window.
- Evaluation: frozen weights; states are updated with exactly the events the dynamic profile
  sees (training and target processes dated before the query day).

The output is a (queries x jobs) matrix of raw logits (the score itself, no sigmoid). Jobs
without history get a value below every job with history in the same query. With the sigmoid,
a learned temperature near 12 squeezed every job with history close to 1, so after the per-query
normalization the activity filter outweighed any content difference and its rate sat on the
lowest value of the grid; the logit keeps the spread of the score, as the profile's cosine does. CPU only, with a fixed seed, deterministic algorithms and fixed threads.
No sensitive attribute enters the vectors.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD

HIDDEN = (64, 128)
SCORES = ("dot", "cos")
MAX_EPOCHS = 20
SEEDS = (42, 43, 44, 45, 46)
THREADS = 8


@dataclass(frozen=True)
class GRUConfig:
    hidden: int = 64
    epochs: int = 1
    seed: int = 42
    svd_dim: int = 64
    lr: float = 1e-3
    bptt_days: int = 30
    score: str = "dot"  # "dot" or "cos" (cosine times a learned temperature)


def _setup(seed: int) -> None:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(THREADS)


class GRUScorer(torch.nn.Module):
    def __init__(self, in_dim: int, hidden: int, score: str = "dot"):
        super().__init__()
        self.proj = torch.nn.Linear(in_dim, hidden, bias=False)
        self.cell = torch.nn.GRUCell(hidden, hidden)
        self.score_kind = score
        self.log_scale = torch.nn.Parameter(torch.tensor(float(np.log(10.0)))) if score == "cos" else None

    def logits(self, q: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        if self.score_kind == "dot":
            return q @ H.T
        qn = torch.nn.functional.normalize(q, dim=1)
        hn = torch.nn.functional.normalize(H, dim=1)
        return self.log_scale.exp() * (qn @ hn.T)


class JobSequences:
    """Events and candidate vectors of one split, to train and score the job GRU."""

    def __init__(self, ctx, train: pd.DataFrame, target: pd.DataFrame, cand_vectors: sp.csr_matrix,
                 cand_index: pd.Index, svd_dim: int = 64, seed: int = 42):
        parse = ctx.evaluator._parse_id
        frames = [train[["candidate_id", "job_id", "timestamp"]].assign(_train=True),
                  target[["candidate_id", "job_id", "timestamp"]].assign(_train=False)]
        events = pd.concat(frames, ignore_index=True)
        days = pd.to_datetime(events["timestamp"]).to_numpy(dtype="datetime64[D]").astype(int)
        jobs = ctx.job_index.get_indexer([parse(x) for x in events["job_id"]])
        cands = cand_index.get_indexer([parse(x) for x in events["candidate_id"]])
        assert (jobs >= 0).all() and (cands >= 0).all()
        order = np.argsort(days, kind="stable")
        self.ctx = ctx
        self.ev_day, self.ev_job, self.ev_cand = days[order], jobs[order], cands[order]
        self.ev_train = events["_train"].to_numpy()[order]
        self.n_jobs = ctx.n_jobs
        created = ctx.job_dates.astype("datetime64[D]")
        self.created = np.where(np.isnat(created), np.iinfo(np.int64).min, created.astype(np.int64))

        # SVD fitted on the candidates of the training processes only.
        train_rows = np.unique(self.ev_cand[self.ev_train])
        svd = TruncatedSVD(n_components=svd_dim, random_state=seed).fit(cand_vectors[train_rows])
        x = svd.transform(cand_vectors)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        self.x = (x / np.where(norms > 0, norms, 1.0)).astype(np.float32)  # L2, as the profile's vectors
        self.explained = float(svd.explained_variance_ratio_.sum())

        self.query_rows = cand_index.get_indexer([k[0] for k in ctx.keys])
        assert (self.query_rows >= 0).all()
        self.by_day = defaultdict(list)
        for i, d in enumerate(ctx.days.astype(int)):
            self.by_day[int(d)].append(i)
        h = hashlib.sha256()
        for a in (self.ev_day, self.ev_job, self.ev_cand, self.ev_train):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(np.round(self.x, 5).tobytes())
        self.signature = h.hexdigest()

    def eligible(self, day: int) -> np.ndarray:
        return self.created <= day

    @staticmethod
    def _day_steps(day_jobs: np.ndarray, day_cands: np.ndarray):
        """Unique jobs of a day and, per job, the candidate rows of its processes that day."""
        order = np.argsort(day_jobs, kind="stable")
        j, c = day_jobs[order], day_cands[order]
        starts = np.flatnonzero(np.r_[True, j[1:] != j[:-1]])
        return j[starts], np.split(c, starts[1:])

    def _step(self, model, H, seen, day_jobs, day_cands, xt):
        jobs, groups = self._day_steps(day_jobs, day_cands)
        inp = torch.stack([model.proj(xt[g]).mean(0) for g in groups])
        idx = torch.as_tensor(jobs, dtype=torch.long)
        H = H.index_copy(0, idx, model.cell(inp, H[idx]))
        seen[jobs] = True
        return H

    def train(self, config: GRUConfig, on_epoch=None) -> GRUScorer:
        """Train on the training events. `on_epoch(epoch, model)` is called after each epoch."""
        _setup(config.seed)
        model = GRUScorer(self.x.shape[1], config.hidden, config.score)
        opt = torch.optim.Adam(model.parameters(), lr=config.lr)
        xt = torch.from_numpy(self.x)
        tr = self.ev_train
        days, jobs, cands = self.ev_day[tr], self.ev_job[tr], self.ev_cand[tr]
        bounds = np.flatnonzero(np.r_[True, days[1:] != days[:-1], True])
        model.train()
        for epoch in range(1, config.epochs + 1):
            H = torch.zeros(self.n_jobs, config.hidden)
            seen = np.zeros(self.n_jobs, dtype=bool)
            loss_sum, n_terms, window_start = None, 0, None
            for a, b in zip(bounds[:-1], bounds[1:]):
                day = int(days[a])
                if window_start is None:
                    window_start = day
                dj, dc = jobs[a:b], cands[a:b]
                ok = seen & self.eligible(day)
                pool = np.flatnonzero(ok)
                if len(pool):
                    pos = ok[dj]
                    if pos.any():
                        where = np.full(self.n_jobs, -1)
                        where[pool] = np.arange(len(pool))
                        logits = model.logits(model.proj(xt[dc[pos]]), H[torch.as_tensor(pool)])
                        target = torch.as_tensor(where[dj[pos]], dtype=torch.long)
                        term = torch.nn.functional.cross_entropy(logits, target, reduction="sum")
                        loss_sum = term if loss_sum is None else loss_sum + term
                        n_terms += int(pos.sum())
                H = self._step(model, H, seen, dj, dc, xt)
                last = b == len(days)
                if last or int(days[b]) - window_start >= config.bptt_days:
                    if loss_sum is not None:
                        opt.zero_grad()
                        (loss_sum / n_terms).backward()
                        opt.step()
                    H = H.detach()
                    loss_sum, n_terms, window_start = None, 0, None
            if on_epoch is not None:
                on_epoch(epoch, model)
        return model

    @torch.no_grad()
    def scores(self, model: GRUScorer, dtype=np.float64) -> np.ndarray:
        """(queries x jobs): the logit for jobs with history before the query day; the others go below
        every job with history in the query (their row minimum minus one)."""
        model.eval()
        xt = torch.from_numpy(self.x)
        hidden = model.cell.hidden_size
        H = torch.zeros(self.n_jobs, hidden)
        seen = np.zeros(self.n_jobs, dtype=bool)
        out = np.zeros((len(self.ctx), self.n_jobs), dtype=dtype)
        query_days = sorted(self.by_day)
        bounds = np.flatnonzero(np.r_[True, self.ev_day[1:] != self.ev_day[:-1], True])
        e = 0  # index into event-day groups
        for qd in query_days:
            while e < len(bounds) - 1 and self.ev_day[bounds[e]] < qd:
                a, b = bounds[e], bounds[e + 1]
                H = self._step(model, H, seen, self.ev_job[a:b], self.ev_cand[a:b], xt)
                e += 1
            ix = self.by_day[qd]
            q = model.proj(xt[self.query_rows[ix]])
            s = model.logits(q, H).double().numpy()
            out[ix] = below_unseen(s, seen)
        model.train()
        return out


def below_unseen(scores: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Scores of jobs with history; the rest one unit below the lowest of them in each row."""
    if not seen.any():
        return np.zeros_like(scores)
    floor = scores[:, seen].min(axis=1, keepdims=True) - 1.0
    return np.where(seen[None, :], scores, floor)


def code_signature() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def cache_key(seqs: JobSequences, config: GRUConfig) -> str:
    payload = json.dumps({"data": seqs.signature, "config": asdict(config), "code": code_signature(),
                          "torch": torch.__version__}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def train_cached(seqs: JobSequences, config: GRUConfig, cache_dir: Path, snapshot_epochs: bool = True) -> GRUScorer:
    """Train (or load) the model of `config`. Training for E epochs also stores epochs 1..E,
    which are the same models training for fewer epochs gives (deterministic training)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{cache_key(seqs, config)}.pt"
    model = GRUScorer(seqs.x.shape[1], config.hidden, config.score)
    if path.exists():
        model.load_state_dict(torch.load(path))
        return model

    def save(epoch, m):
        if snapshot_epochs or epoch == config.epochs:
            c = GRUConfig(**{**asdict(config), "epochs": epoch})
            torch.save(m.state_dict(), cache_dir / f"{cache_key(seqs, c)}.pt")

    return seqs.train(config, on_epoch=save)


def epoch_models(seqs: JobSequences, config: GRUConfig, cache_dir: Path) -> list:
    """Models after epochs 1..config.epochs, from the cache or from one training run."""
    cache_dir = Path(cache_dir)
    configs = [GRUConfig(**{**asdict(config), "epochs": e}) for e in range(1, config.epochs + 1)]
    paths = [cache_dir / f"{cache_key(seqs, c)}.pt" for c in configs]
    if not all(p.exists() for p in paths):
        train_cached(seqs, config, cache_dir)
    out = []
    for c, p in zip(configs, paths):
        m = GRUScorer(seqs.x.shape[1], c.hidden, c.score)
        m.load_state_dict(torch.load(p))
        out.append(m)
    return out
