# Beat the Moving Average First

**Evaluation Pitfalls in Forecasting Protein Distances from Molecular Dynamics**<br>
Aaron Wu · Methods note · December 2026

[Revised paper (PDF, 9 pages)](paper/main.pdf) · [LaTeX](paper/main.tex) · [中文逐项核验](review/Review_checks_zh.md) · [Data provenance and terms](DATA_NOTICE.md)

The study asks how much forecast performance depends on the baseline, the split, the input representation and the training objective. It uses three distance series from each of 32 ATLAS entries, not full conformation forecasts. The primary comparison uses 24 entries; the remaining eight were pilots. The extra controls are exploratory, not an independent test set.

## Read the results

- [Table 2 data](analysis/tables/primary_pairs.csv): one- and two-trajectory training, full and differences-only inputs, and paired gains. The reference `A` is the 12-frame mean. At 100 ps, both differences-only networks beat this mean on all 24 primary entries, not necessarily their full-input counterparts.
- [Tables 4–6 data](analysis/tables/ns_pairs.csv): `local` denotes held-out trajectories, `transfer` held-out proteins. The score is the equally weighted mean of within-entry percentage reductions, **not** the percentage change between two panel MAEs. `fold0`–`fold3` summarize shared fits, not independent replications.
- [Time-block comparison](analysis/tables/blocked_summary.csv), [sequence screen](analysis/tables/sequence_pairs.csv), [scoring-only exclusion check](analysis/tables/known_label_sensitivity.csv) and [absolute-loss weights](analysis/tables/lad_weights.csv).
- [Earlier paper](review/original/) and [archived analyses](analysis/legacy/) are preserved for comparison. Historic tables and descriptions there refer to the earlier version. Use `paper/main.pdf` and `analysis/tables/` for the revision.

Table key: `ps` is in picoseconds. `Hold` = persistence; `Long` = selected single window; `Mix` = W₂ (least squares); `Mix_L1` = W₁ (smoothed absolute loss); `Equal` = equal scale weights. `M` = MLP and `P` = T+. A trailing `0` removes the current level, `9` uses nine window summaries, `_L1` denotes absolute-error training, `P9_log` uses log-width positions and `M_raw501` reads unpooled historical deviations. Errors are in Å or Å². A blank MSE is unreported, not zero.

## Verify without training

Use a fresh copy. From the repository root, these checks need only Python 3 and the supplied files. Do not use `python -O`. The second command also regenerates the scoring-only sensitivity CSV from saved errors.

```sh
(cd analysis/legacy && python3 quick_check.py)
python3 analysis/audit_tables.py
```

To rebuild the numerical summaries and plots without training, install [the analysis dependencies](analysis/requirements.txt) in an isolated environment and run the following from the root. These commands write derived files. Numerical values in the TeX manuscript are fixed, not live-linked to the CSVs.

```sh
python3 analysis/tabulate.py
python3 analysis/audit_tables.py
python3 analysis/plot.py
```

To compile only the paper, use pdfLaTeX with the supplied `main.bbl` and three PDF figures. No training, BibTeX, shell escape or data download is needed.

```sh
cd paper
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
```

## What was retained

`analysis/legacy/` includes the two original A100 exports, reduced signals and a separate manifest. `analysis/runs/` holds the added selected ensembles, validation grids and scores. [The handover manifest](analysis/tables/handover_sha256.csv) records 1,220 saved CPU files including all four raw-history MLP folds. [The L4 manifest](analysis/tables/gpu.json) records the 204 disjoint additions to `runs/`. Frozen full-model scores and the W₁ fit are separate in `analysis/tables/`. The [transfer receipt](analysis/tables/transfer_receipt.json) describes the original transport files, not checksums for regenerated ZIPs.

The following scripts document the experiment design; **none is needed to read or verify this release**. Keep any fresh experiments outside the archived run tree. `extra_train.py` addresses `primary` (indices 0–23) and `delta`, `fullL1`, `deltaL1`, `nine` (0–31), in primary-then-pilot order with exclusive stop indices. `refit.py` consumes both validation curves to produce `dual_delta`. `raw501.py` and `scale_sensitivity.py` cover the four cross-protein groups. `blocked.py` and `sequence_check.py` implement the time and sequence diagnostics. `pack_resume.py` reconstructs a portable handover; `gpu_resume.py` is for that extracted bundle, with `signals/` and `frozen/`, **not** the repository root. `lad_control.py` implements the separate GPU loss-matched baseline. `import_gpu.py` verifies the original nested transfer and refuses conflicting files. Hardware and library differences can affect optimization paths. The archived checks are not an independent retraining of every model.

Data use is subject to [the ATLAS attribution and noncommercial terms](DATA_NOTICE.md). This repository is private. This is a manuscript and supporting archive, not a record of submission or peer review.
