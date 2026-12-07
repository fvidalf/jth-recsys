"""Grids, selection and paired comparisons for notebook v3.

A base model is computed once per chunk of queries and every configuration of a grid is a
cheap transform of it, so a grid of filters costs about one pass over the data. Selection
follows v2: highest MRR on the chosen queries, then nDCG@10, then the first configuration
in the declared order. Differences are paired, over the same 7-day block bootstrap.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from jth.ranking import fast_ranks, summarize_ranks
from jth.systems import Registry
from jth.uncertainty import BlockBootstrap

Transform = Callable  # (view, base) -> (scores, mask)


WORKERS = 8


def run_grid(inputs, base: Callable, transforms: list, tie=None, mask=None, workers: int = WORKERS) -> list:
    """Ranks of the relevant job for each transform of one base model.

    Transforms of a chunk run in a thread pool (numpy releases the GIL in these array
    operations). Each transform is computed independently, so the result does not depend on
    the number of workers.
    """
    tie = inputs.ctx.tie if tie is None else tie
    out = [np.full(len(inputs.ctx), np.inf) for _ in transforms]

    def one(k, v, b):
        scores, m = transforms[k](v, b)
        out[k][v.ix] = fast_ranks(v.gold, scores, m, tie)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for v in inputs.chunks(mask):
            b = base(v)
            list(pool.map(lambda k: one(k, v, b), range(len(transforms))))
    return out


def add_grid(registry: Registry, family: str, inputs, base: Callable, configs: list, tie=None) -> list:
    """`configs`: [(config dict, transform)]. Registers every configuration under `family`."""
    ranks = run_grid(inputs, base, [t for _, t in configs], tie)
    for (config, _), r in zip(configs, ranks):
        registry.add(family, config, r)
    return ranks


def lists_of(inputs, base: Callable, transform: Transform, tie=None) -> list:
    """Top-1000 lists of one configuration, for the official check."""
    return inputs.lists(lambda v: transform(v, base(v)), tie)


def choose(registry: Registry, family: str, mask=None) -> dict:
    return registry.best(family, mask)


def config_of(registry: Registry, family: str, config: dict) -> dict:
    """The registered row of `family` with exactly this configuration."""
    rows = [r for r in registry.family(family) if r["config"] == config]
    assert len(rows) == 1, (family, config, len(rows))
    return rows[0]


def grid_table(registry: Registry, family: str, masks: dict) -> pd.DataFrame:
    """One row per configuration, with MRR (and warm/cold) on each named query subset."""
    out = []
    for r in registry.family(family):
        row = dict(r["config"])
        for name, m in masks.items():
            s = summarize_ranks(registry.ctx, r["ranks"], m)
            row.update({f"MRR {name}": s["MRR"], f"nDCG@10 {name}": s["nDCG@10"],
                        f"MRR warm {name}": s["MRR warm"], f"MRR cold {name}": s["MRR cold"],
                        f"nDCG@10 warm {name}": s["nDCG@10 warm"], f"nDCG@10 cold {name}": s["nDCG@10 cold"]})
        out.append(row)
    return pd.DataFrame(out)


def paired(boot: BlockBootstrap, a: np.ndarray, b: np.ndarray, mask: np.ndarray, warm: np.ndarray) -> dict:
    """Δ MRR of ranks `a` minus ranks `b` with its interval, overall and by candidate history."""
    out = {}
    for name, m in [("", mask), (" warm", mask & warm), (" cold", mask & ~warm)]:
        d, lo, hi = boot.difference(1 / a, 1 / b, m)
        out.update({f"Δ{name}": d, f"low{name}": lo, f"high{name}": hi})
    return out


def fmt_ci(d: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{d:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def ladder(ctx, boot: BlockBootstrap, steps: Iterable, reference: np.ndarray, mask: np.ndarray,
           reference_name: str = "LR") -> pd.DataFrame:
    """Each step against the reference and against the step before it, on `mask`.

    `steps`: (name, ranks, config). Differences use the same bootstrap resamples.
    """
    rows, previous = [], None
    for name, ranks, config in steps:
        s = summarize_ranks(ctx, ranks, mask)
        row = {"System": name, "Config": config, "MRR": s["MRR"], "nDCG@10": s["nDCG@10"],
               "MRR warm": s["MRR warm"], "MRR cold": s["MRR cold"],
               "nDCG@10 warm": s["nDCG@10 warm"], "nDCG@10 cold": s["nDCG@10 cold"]}
        vs_ref = paired(boot, ranks, reference, mask, ctx.warm)
        row[f"Δ vs {reference_name}"] = fmt_ci(vs_ref["Δ"], vs_ref["low"], vs_ref["high"])
        if previous is None:
            row["Δ vs previous step"] = ""
            row["Δ warm vs previous"] = row["Δ cold vs previous"] = ""
        else:
            p = paired(boot, ranks, previous, mask, ctx.warm)
            row["Δ vs previous step"] = fmt_ci(p["Δ"], p["low"], p["high"])
            row["Δ warm vs previous"] = fmt_ci(p["Δ warm"], p["low warm"], p["high warm"])
            row["Δ cold vs previous"] = fmt_ci(p["Δ cold"], p["low cold"], p["high cold"])
        rows.append(row)
        previous = ranks
    return pd.DataFrame(rows)


def to_booktabs(table: pd.DataFrame, caption: str, label: str, digits: int = 3) -> str:
    """A plain booktabs table, floated [htbp], with no dependency beyond pandas."""
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return "--" if not np.isfinite(x) else f"{x:.{digits}f}"
        text = str(x)
        for a, b in [("&", r"\&"), ("_", r"\_"), ("%", r"\%"), ("#", r"\#"), ("{", r"\{"), ("}", r"\}")]:
            text = text.replace(a, b)
        return text.replace("Δ", r"$\Delta$").replace("λ", r"$\lambda$").replace("α", r"$\alpha$")
    head = " & ".join(cell(c) for c in table.columns) + r" \\"
    body = "\n".join(" & ".join(cell(x) for x in row) + r" \\" for row in table.itertuples(index=False))
    return "\n".join([r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                      r"\begin{tabular}{" + "l" * 1 + "r" * (len(table.columns) - 1) + "}", r"\toprule", head,
                      r"\midrule", body, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def add_filter_grid(registry: Registry, name: str, inputs, base: Callable, filters: dict, tie=None) -> None:
    """Every variant of `filters` ({variant: [(config, transform)]}) over one base model, in one pass.

    Families are registered as '<name> | <variant>'.
    """
    flat = [(variant, config, t) for variant, configs in filters.items() for config, t in configs]
    ranks = run_grid(inputs, base, [t for *_, t in flat], tie)
    for (variant, config, _), r in zip(flat, ranks):
        registry.add(f"{name} | {variant}", config, r)
