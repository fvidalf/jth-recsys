# Job activity and job-side history for cold-start job recommendation on JTH

This repository holds the code, results and paper of a study on recommending jobs to candidates
on **JTH (Job Tracking History)**, a dataset of 42,288 recruiter-curated hiring processes in
France between 37,554 candidates and 6,011 jobs (Romero, Millet & Behar, RecSys '26). Most
candidates on JTH are new when they are evaluated and jobs stay open for a few weeks, so the
task is dominated by cold start and time. The best candidate-to-job model reported by the JTH
authors is a logistic regression (LR).

We build a system that blends four scoring models, the official LR, collaborative filtering
(CF), a TF-IDF content model and a **dynamic job profile** that describes each job by the
candidates it received in the last 30 days, and that penalizes jobs by their **days without
activity**. Every parameter is chosen on validation and the configuration is fixed before
evaluating on test. Ablations that add one component at a time measure what each part adds.

- JTH paper: <https://doi.org/10.1145/3773078.3831846>
- Official JTH code: <https://github.com/Aunsiels/JTH> (git submodule in `external/JTH`)
- Data: <https://zenodo.org/records/21390581> (CC BY-NC 4.0, non-commercial research only)
- Our paper: LaTeX source in [`paper/`](paper/)

Authors: Rodrigo Rencoret, Andrés Sánchez and Felipe Vidal, Pontificia Universidad Católica de
Chile, course IIC3633 Recommender Systems (2026).

## Main result

Test set of the official split (8,341 queries), official evaluator, mean reciprocal rank (MRR).
Warm queries come from a candidate with an earlier process, cold ones from a new candidate.

| System | MRR | 95% CI | MRR warm | MRR cold | nDCG@10 |
|---|---|---|---|---|---|
| Logistic regression, official code (our re-run) | 0.286 | [0.264, 0.312] | 0.237 | 0.317 | 0.327 |
| Dynamic job profile + activity filter | 0.441 | [0.403, 0.482] | 0.381 | 0.478 | 0.482 |
| **Final system**: weighted blend of LR, CF, TF-IDF and profile + activity filter | **0.454** | [0.415, 0.496] | 0.419 | 0.476 | 0.494 |

The final system beats LR by +0.168 MRR (paired 95% CI [0.143, 0.193]). The activity filter
improves every scoring model evaluated on test, CF helps only candidates with history, and the
job profile is both the strongest single model and the largest gain. A GRU over each job's
candidates stays below the profile. Source: `results/v3_test.csv` and
`results/v3_test_ladders.csv`.

## Reproducing the results

Requires [uv](https://docs.astral.sh/uv/) and git. Python is pinned in `.python-version` and uv
installs it if needed. Everything runs on CPU.

```bash
git clone --recurse-submodules https://github.com/fvidalf/jth-recsys.git
cd jth-recsys
uv sync                                       # Python environment + this package (src/jth)
uv run python scripts/download_data.py        # data -> data/raw/ (checksummed)
WITH_SLOW=1 bash scripts/run_upstream.sh      # official split + official baselines (~70 min)
uv run --with jupyter jupyter nbconvert --to notebook --execute --inplace \
    scripts/02_resultados_finales_v3.ipynb    # every result of the paper (~1 h)
uv run --with jupyter jupyter nbconvert --to notebook --execute --inplace \
    scripts/03_boosting_exploratorio.ipynb    # exploratory boosting, validation only
uv run pytest                                 # tests on synthetic data
```

`run_upstream.sh` runs the official JTH code unmodified and scores its predictions with the
official evaluator into `results/upstream/results.csv`. Notebook v3 runs the official reference
models it needs through `scripts/run_references.py`, caches them in `data/cache/references/`,
and writes every CSV, table and figure listed below. The committed notebooks keep their outputs,
so their tables can be read without re-running them.

The data, prediction files, figures and generated LaTeX tables are not versioned (see
`.gitignore`). To build the paper, run notebook v3, which writes
`figures/v3_parameter_analysis.png`, and then `latexmk -pdf main.tex` from `paper/`.

## Where each result of the paper comes from

Every number, table and figure of the paper is produced by notebook v3
(`scripts/02_resultados_finales_v3.ipynb`), with its mechanics in `src/jth/`, except where noted.
Tables and figures are listed by caption.

| Paper element (caption) | Notebook v3 section | Output file |
|---|---|---|
| Time blocks of the evaluation | 1.1 Setup | `results/v3_paper_blocks.csv` |
| Coverage of an activity window on validation | 1.3 Data figures | `results/v3_data_window_coverage.csv` |
| Pipeline and alternatives compared at each stage | none, it is a diagram | `paper/fig_method.tex` |
| Our proposed systems on test | 8 Test run | `results/v3_test.csv` |
| Official baselines on test | 8 Test run, and `scripts/run_upstream.sh` | `results/paper_reported.csv` (JTH), `results/v3_test.csv`, `results/upstream/results.csv` |
| Weights of the final blends | 7 Selection and freeze | `results/v3_frozen.json` |
| Nested ladder on test | 8.1 Ladders on test | `results/v3_test_ladders.csv` |
| Validation MRR as a function of the main parameters | 6 Parameter analysis | `figures/v3_parameter_analysis.png`, `results/v3_parameter_grids.csv` |
| P2 MRR of each reference model by filter | 3.1 Three filters on every reference model | `results/v3_filters_all_references.csv` |
| Paired differences between activity filters on test | 9.1 Tables of the paper's body | `results/v3_paper_model_filter.csv` |
| Filter parameters chosen on P1 | 3.1 and 4.1 | `results/v3_filters_all_references.csv`, `results/v3_profile_validation.csv` |
| From the official CF + recency to clean CF | 2.3 Decomposition of clean CF | `results/v3_cf_decomposition_validation.csv`, `results/v3_test_ladders.csv` |
| Profile and GRU configurations on validation | 4.1 Dynamic job profile, 4.2 GRU | `results/v3_profile_validation.csv`, `results/v3_gru_validation.csv`, `results/v3_gru_seeds_validation.csv` |
| Blends on P2 | 5.2 Nested ensemble ladder, 5.3 Final system | `results/v3_ensemble_ladder_validation.csv`, `results/v3_final_system_validation.csv` |
| From validation to test | 8 Test run | `results/v3_validation_vs_test.csv` |
| TF-IDF ladder and activity-only controls | 3.2 and 3.4 | `results/v3_test.csv`, `results/v3_tfidf_ladder_validation.csv` |
| Exploratory boosting | notebook `scripts/03_boosting_exploratorio.ipynb` | its committed outputs |
| Other numbers cited in the text | 9.3 Numbers cited in the text | `results/v3_paper_numbers.csv` |

Numbers attributed to the JTH paper come from `results/paper_reported.csv`. Every other number is
ours, and the LaTeX source names the file behind each table and paragraph in a comment.

## Evaluation protocol

All reported numbers use the official chronological split (80% train, 20% test, test from
2024-03-23 to 2025-04-21) and the official evaluator (`external/JTH/code/utils/evaluator.py`).

- **Query**: a (candidate, day) pair on which the candidate starts a process. The job of that
  process is the relevant item, whatever stage the process reached.
- **Ranking**: each model ranks the jobs created up to that day, using only earlier
  interactions, and keeps its top 1,000.
- **Metrics**: MRR (main) and nDCG@10, always split into warm and cold queries.
- **Validation**: the last 12.5% of the official training period, split in time into P1
  (2023-07-21 to 2023-12-13), used to choose parameters, and P2 (2023-12-14 to 2024-03-23),
  used to compare systems. Test is never used for any choice.
- **Uncertainty**: 95% intervals from a paired block bootstrap over 7-day blocks of queries,
  with 2,000 resamples (`src/jth/uncertainty.py`).

The sensitive LLM-inferred attributes of the data (sex, nationality, age bucket) are never used
as features. The JTH authors noised the dates with Laplace noise of scale 5 days.

## Repository layout

```
paper/                      LaTeX source of the paper (main.tex, fig_method.tex)
scripts/
  02_resultados_finales_v3.ipynb   all results of the paper (notebook v3)
  03_boosting_exploratorio.ipynb   exploratory XGBoost reranker, validation only
  download_data.py                 data from Zenodo into data/raw/
  run_upstream.sh                  official split and official baselines
  run_references.py                official reference models on validation or test, cached
src/jth/                    the package behind the notebooks
  pipeline.py                 preparation shared by validation and test
  activity_filters.py         hard, fixed soft and learned soft activity filters
  activity_model.py           probability that a job receives a new process (learned filter)
  clean_cf.py                 CF with the corrections described in the paper
  profile.py                  dynamic job profile
  sequential.py               job-side GRU
  ensemble.py, fusion.py      weighted, nested, per-bin and learned blends, rank fusion
  grid.py                     parameter grids, selection, paired ladders, LaTeX tables
  uncertainty.py              paired block bootstrap
  context.py, ranking.py      queries, catalog, official evaluator, ranking and tie-breaks
  boosting.py                 features and training of the exploratory reranker
  data.py, features.py        raw data loading, TF-IDF tokens shared by candidates and jobs
tests/                      metric formulas, no future information, filters and blends (synthetic data)
results/                    result tables (.csv, .json) written by the notebooks and scripts
external/JTH/               official JTH code (submodule, pinned, unmodified)
references/                 bibliography of the paper
figures/                    figures written by the notebooks (not versioned)
data/                       raw data and caches (not versioned)
docs/                       project plans and teaching-team feedback (in Spanish)
```

## Project history

The project went through three notebooks, all kept with their outputs.

- **Proposal.** A first pipeline of our own with simple baselines and our own evaluator, used to
  cross-check the official one: `src/jth/models.py`, `src/jth/evaluation.py`,
  `scripts/run_baselines.py` and `scripts/compare.py` (`results/comparison.md`).
- **First stage** (`scripts/01_datos_y_validacion.ipynb`, superseded by
  `scripts/01_datos_y_validacion_v2.ipynb`). The activity filter and a blend of LR and CF, with
  results in `results/v2_*` and mechanics in `src/jth/activity.py`, `systems.py` and
  `fusion.py`. The scripts `resultados_validacion.py`, `figuras_notebook.py`, `tfidf_campos.py`,
  `check_v2_reproduces_v1.py`, `make_table.py`, `estadisticas.py` and `figuras.py` belong to
  this stage and to the reports written before the paper.
- **Final stage** (`scripts/02_resultados_finales_v3.ipynb`). Everything in the paper: the
  corrected CF, the job-side models, the nested ladder and the final blends, run from scratch.

[`AGENTS.md`](AGENTS.md) is the working guide for coding agents and records the protocol rules in
detail.

## Citing the data

The data is licensed CC BY-NC 4.0. Do not attempt re-identification.

```bibtex
@inproceedings{romero2026jth,
  title     = {JTH: A Dataset for Evaluating Cold-Start and Temporal Dynamics in Job Recommendation},
  author    = {Romero, Julien and Millet, Yann and Behar, Eric},
  booktitle = {Proceedings of the 20th ACM Conference on Recommender Systems (RecSys '26)},
  year      = {2026},
  doi       = {10.1145/3773078.3831846}
}
```
