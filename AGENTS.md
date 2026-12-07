# AGENTS.md

Guide for coding agents working in this repo (team G5, IIC3633 Sistemas Recomendadores,
PUC Chile, 2026-2). Humans: setup and reproduction are in [`README.md`](README.md).

## The project

We recommend jobs to candidates (**c2j**) on the JTH dataset (Romero, Millet & Behar,
RecSys '26). The goal is to beat the paper's best c2j model, logistic regression, under the
paper's own protocol, and to measure what each of our components adds:

1. **Filter on job activity**, as a stand-in for whether a job is still open (openness is
   not observable in the data). A hard cutoff by recent activity, a fixed soft penalty that
   decays with days of inactivity, and a learned soft weight by the estimated probability
   that the job receives a new process.
2. **Ensemble** of logistic regression and CF. They are complementary: on warm candidates the
   official CF + recency is slightly better (MRR 0.244 vs 0.237), on new candidates it
   collapses (0.033 vs 0.317).
3. **Stage 2, a job-centric model.** A dynamic job profile built from the job's recent
   candidates, then a sequential version (GRU4Rec-style). The best one joins the ensemble,
   together with our TF-IDF content baseline. A boosting model over the same signals is a
   stretch goal.

**Status.** Stage 1 (filter + ensemble) is done and frozen: `results/v2_frozen.json`, test
evaluated once in `results/v2_test.csv` (weighted blend + fixed soft filter: MRR 0.358 vs
0.286 for LR). Notebook v3 (`scripts/02_resultados_finales_v3.ipynb`) is final: the midterm
fixes, Stage 2 (dynamic job profile and a job-side GRU), a nested ensemble ladder, the blend
families for the final system and the decomposition of clean CF, run from scratch, frozen in
`results/v3_frozen.json` and evaluated once on test (`results/v3_test.csv`). The final system
(weighted blend of LR, CF, TF-IDF and the profile with the shared filter) reaches MRR 0.454 vs
0.286 for LR (+0.168 [0.143, 0.193]). Two earlier freezes of v3 (2026-11-28 checkpoint, 2026-11-30)
were also evaluated once on test each (`results/v3_earlier_test_runs.csv`). The paper does not
report them (team decision, 2026-12-07), because test never guided any choice.
Boosting is future work; an exploratory XGBoost reranker on validation only is in
`scripts/03_boosting_exploratorio.ipynb`. **The
plan for the final deliverables is in [`docs/plan/general.md`](docs/plan/general.md)**, with
one sub-plan per part. Read it before working, and keep it up to date when a decision
changes.

Deliverables (Canvas, 20:00, −0.5 per late hour, grade 1.0 after 6 hours):
- H1 Proposal and H2 Midterm: delivered. Teaching-team feedback in
  `docs/feedback_H1_propuesta.txt` and `docs/feedback_H2_midterm.txt`. Read both before
  planning work.
- H4 Poster: 2026-12-03, printed, in person, attendance mandatory.
- H3 Paper: 2026-12-08, ≤ 8 pages including references, ACM/ICML/NeurIPS format, in English,
  with code and README. Every result and figure must be backed by code here.

Every deliverable must include the link to this repo.

## Commands

```bash
uv sync                                    # env (Python 3.12, pinned)
uv run python scripts/download_data.py     # data -> data/raw/
bash scripts/run_upstream.sh               # official split + baselines (~50 min)
WITH_SLOW=1 bash scripts/run_upstream.sh   # + logistic regression c2j (~17 min)
uv run python scripts/make_table.py        # results/tabla_baselines.tex
uv run python scripts/estadisticas.py      # results/tabla_datos.tex + Sec. 2 numbers
uv run python scripts/figuras.py           # figures/fig_*.png
uv run pytest                              # must stay green
```

Always run Python through `uv run`. Add dependencies with `uv add` and keep them few, well
known and actively maintained.

## Protocol rules

These keep our numbers comparable with the paper. Do not break them without the team agreeing.

- **Reported numbers use the official split and the official evaluator.** The split is in
  `data/upstream_split/`, the evaluator in `external/JTH/code/utils/evaluator.py`. Our own
  evaluator (`src/jth/evaluation.py`) is a cross-check only.
- **The task.** A query is a (candidate, day t) pair with a process in test. There are
  8,341 queries. The relevant item is that process's job, whatever stage it reached. The
  model ranks its top 1000 jobs, and jobs created after t are dropped before scoring.
  - Main metric: MRR.
  - Secondary metric: NDCG@10.
  - Always split warm (the candidate was seen before) vs cold.
- **No future information.** At day t a model may use only interactions before t and jobs
  created by t.
- **Never tune on test.** This covers thresholds, ensemble weights and hyperparameters.
  Validation is the last 12.5 % of the official train (from 2023-07-21), split in time into
  P1 (to 2023-12-13: choose parameters) and P2 (from 2023-12-14: compare systems). The
  configuration is frozen in a file before test is run, and test is run once per freeze.
  Stage 1 is frozen in `results/v2_frozen.json`. Notebook v3 is frozen in
  `results/v3_frozen.json` and its test was run once. After Stage 1, notebook v3 was evaluated on
  test three times, once per freeze: the 2026-11-28 checkpoint, the 2026-11-30 freeze and the
  final one of 2026-12-06 (GRU raw logit, one profile configuration across its filter ladder).
  No parameter was tuned and no model was trained on test, and test did not guide later
  design, so a fresh run with a single test evaluation gives the same numbers. The paper
  therefore does not report the count or the chronology (team decision, 2026-12-07). Its test rankings are cached under the hash of that freeze, so re-running the
  notebook reads them back. Changing anything that the freeze covers (selection,
  `src/jth/*.py`) means a new freeze and another test run, which needs the team's agreement.
- **Comparisons change one thing at a time** against a shared control (same filter
  parameters, same CF version, same selection rule). See `docs/plan/general.md`, section 4.
- **Say whose number it is.** Paper-reported numbers are in `results/paper_reported.csv`.
  Our re-run of the official code is in `results/upstream/results.csv`. Example: logistic
  regression is 0.283 MRR in the paper and 0.286 in our re-run.
- **No sensitive attributes as features:** `llm_sex`, `llm_nationality`, `llm_age_bucket`.
  The data is CC BY-NC 4.0, and re-identification is forbidden.
- **Never commit** data, PDFs, prediction files, figures or generated `.tex` tables (see
  `.gitignore`).
- **Use synthetic data** in tests and examples, never real rows.

## Notebooks and file versions

The notebook, with its mechanics in `src/jth/`, is the project: every reported result, table
and figure must be produced inside it. Results that exist only as a CSV written by a side
script are a gap to fix.

| File | Status |
|---|---|
| `scripts/01_datos_y_validacion.ipynb` (v1) | **Obsolete.** Superseded by v2, which reproduces its numbers. Kept for history. |
| `scripts/01_datos_y_validacion_v2.ipynb` (v2) | Frozen record of Stage 1 and of the midterm (335 configurations, P1/P2, single test run). Not modified; v3 shows its test results as a record. |
| `scripts/02_resultados_finales_v3.ipynb` (v3) | **Current.** In English, the whole project for the final deliverables: 7,476 validation configurations, freeze in `results/v3_frozen.json`, third (final) test run of v3. Exports `results/v3_*.csv`, `results/tabla_v3_*.tex` and `figures/v3_*.png`. Mechanics in `src/jth/activity_filters.py`, `grid.py`, `ensemble.py`, `profile.py`, `sequential.py`, `clean_cf.py`, `pipeline.py`. Plan: `docs/plan/resultados.md`. |
| `scripts/resultados_validacion.py`, `scripts/figuras_notebook.py`, `results/validacion_*.csv`, `results/figuras_notebook.csv`, `docs/anexo_H2_tarea.md` | **Obsolete.** They read notebook v1. Kept for history; don't use them. |
| `scripts/check_v2_reproduces_v1.py` | Historical check that v2 reproduces v1. |
| `scripts/tfidf_campos.py`, `results/v2_tfidf_campos.csv` | **Superseded** by v3, Section 3 (`results/v3_tfidf_fields.csv`). Kept for history. |
| `scripts/run_references.py` | Runs the official reference models on the validation or test split, with a cache. Used by v2 and v3. Run it with `PYTHONIOENCODING=utf-8` when its output goes to a file on Windows. |

## Prediction files and the official evaluator

- **Format.** A prediction file is a gzip pickle of a dict. Each key is the JSON string
  `["<query_id>", "YYYY-MM-DD"]` and each value is a ranked list of up to 1000 target ids.
  Ids may be str or int; the evaluator normalises them.
- **Naming and scoring.** Name files `<model>_<c2j|j2c>.pkl.gz` and put them in
  `results/upstream/`. The loop at the end of `run_upstream.sh` scores every file there into
  `results/upstream/results.csv`.
- **Re-scoring.** The evaluator keys rows by the prediction path and skips paths it already
  has. Pass paths relative to the repo root. To re-score a file, delete its row first.
- **Skipped runs.** `run_upstream.sh` skips prediction files that already exist. Delete a
  file to regenerate it.

## Known quirks of the official code

- **Logistic regression** (`feature_classifier_baseline.py`):
  - It is trained once on train and never refreshed during the test stream.
  - Its negatives are sampled from all jobs, not only open ones.
  - Some numeric LLM fields (years of experience, estimated salary) are parsed as booleans.
  - It writes `features.csv` to the working directory.
- **The splitter** (`binary_splitter.py`) cuts at a row index, so one day can fall on both
  sides of the split.
- **One job per query.** When a candidate starts two processes on the same day, the
  evaluator keeps only one as the relevant job.
- **Our replication** matches the paper within ±0.005 MRR, except CF + recency (0.114 vs
  0.119).

## Running long jobs

- Use `python -u` (or `PYTHONUNBUFFERED=1`) for background runs. Otherwise the log stays
  empty until the process exits.
- Never wait on `pgrep -f <pattern>` when the pattern is also in your own command line. It
  matches itself and loops forever, which once cost us a night. Wait on the output file or
  the PID instead.

## Report outputs

- **Generated, never committed, never hand-edited.** Figures and LaTeX tables are
  git-ignored. Regenerate them after a fresh clone, or whenever their inputs change:

  | Output | Command | Needs |
  |---|---|---|
  | `results/tabla_baselines.tex` | `uv run python scripts/make_table.py` | `results/upstream/results.csv` (tracked) |
  | `results/tabla_datos.tex` | `uv run python scripts/estadisticas.py` | `data/raw/` + `data/upstream_split/` |
  | `figures/fig_*.png`, `results/tabla_cobertura.tex` | `uv run python scripts/figuras.py` | `data/raw/` + `data/upstream_split/` |
  | *Obsolete:* `results/tabla_componentes.tex`, `results/tabla_aportes.tex`, `results/validacion_*.csv` | `uv run python scripts/resultados_validacion.py` | Notebook v1 (tracked) |
  | *Obsolete:* `figures/fig_*.png`, `results/figuras_notebook.csv` | `uv run python scripts/figuras_notebook.py` | Notebook v1 (tracked) |

  `data/upstream_split/` is written by the first step of `run_upstream.sh`. To change an
  output, edit its script and rerun it. The midterm's tables and figures came from notebook
  v2 through a local script that was never committed. For the final deliverables, tables and
  figures are exported by notebook v3.
- **Figures** are simple matplotlib. Up to the midterm they used Spanish labels, a dot for
  thousands and a comma for decimals. From notebook v3 on, figures and tables are in English
  with a decimal point, to match the paper.
- **Tables** use booktabs and float as `[htbp]`.
- **References.** `references/recsys.bib` is what the report cites (unsrt, order of
  appearance). `references/candidatas.bib` and `references/revision.bib` (from the literature
  review, described in `docs/revision_bibliografica.md`) hold verified references not cited
  yet. Check
  any new reference against Crossref or the publisher, and never invent bibliographic
  details.
- **Report text.** If asked to draft or edit it, follow `docs/report_style.md` for the
  Spanish reports (proposal, midterm). The English paper's conventions are pending in
  `docs/plan/paper.md`.

## How to work with this team

- **You are a copilot.** Build code, run experiments, produce figures and tables. Don't
  write report text unless asked.
- **Check in before big builds or long runs.** Give a short status and plan, then wait for
  a go.
- **Reuse or wrap the official code** before reimplementing anything.
- **Don't add what nobody agreed on.** That includes extra statistical tests, baselines,
  splits or analyses. Propose them instead.
- **Ask for missing inputs** (a paper, a decision) instead of guessing.
- **Keep every number traceable** from the report to a script and an output file.
- **Don't commit or push unless asked.** No secrets in code. Before the final submission,
  check dependencies with Dependabot on the GitHub repo or `pip-audit`.
