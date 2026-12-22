# Beat the Moving Average First

**Benchmarking Protein Distance and Contact Forecasts**<br>
Aaron Wu · Research article · 22 December 2026

[Manuscript (PDF, 9 pages)](paper/main.pdf) · [Supporting Information (PDF, 7 pages)](paper/supporting.pdf) · [LaTeX source](paper/main.tex) · [Author declarations](paper/declarations.tex) · [Analysis code](revision/README.md) · [Data sources](v2/DATASETS.md)

How much does a neural forecast improve on smoothing the same history? On 30 held-out ATLAS chains at 1 ns, the network reduced mean absolute error by 7.33% relative to a 12-frame mean, but by only 0.328% relative to a smoother fitted to the same nine windows with a matched loss. These are averages of within-chain percentage reductions.

## Find the results and code

| Manuscript | Study | Repository files |
| --- | --- | --- |
| Sections 2–4 | ATLAS: 150 chains, including the 30 held out for the primary comparison | [Protocol](v2/PROTOCOL.md) · [Primary result](v2/results/primary.csv) · [Native-grid results](v2/results/native.csv) |
| Section 5 | Transfer to 150 mdCATH domains | [Matched-grid results](v2/results/matched_grid.csv) · [Dataset notes](v2/DATASETS.md) |
| Sections 6–8 and SI S2–S4 | Distances, contacts and training-set sensitivity on 37 additional ATLAS chains | [Scripts and study plan](revision/extension/) · [Colab notebook](revision/Rerun_extension_Colab.ipynb) |
| Sections 4 and 7; SI S3 | Post hoc single-seed scores, component bootstrap and separate L4 deletion controls | [Scripts and scope](revision/posthoc/) · [Aggregate results and receipts](revision/posthoc/results/) |
| SI S5 | Group weighting and independent trajectory checks | [Verification scripts](revision/verification/code/) · [Required inputs](revision/README.md#verification-and-provenance) |

The original locked ATLAS test was run once. The [frozen benchmark](https://github.com/jinsixiong9-coder/beat-the-moving-average-first/tree/9168826613190387605e8a0fcd454a2b951a649f/v2) is preserved on `v2-jcim`. Its historical checks expect that checkout, not this revised manuscript. The extension notebook runs the separate 37-chain study, not the locked test.

The code and [aggregate results](v2/results/) are public. Rechecking the saved scores requires additional records from the author's archive. The **Data and Software Availability** section distinguishes the public archive from private records and explains the scope of the software license. The later component bootstrap conditions on the saved fits; it was requested after inspection of the locked results, outside the original [post hoc plan](revision/posthoc/PLAN.md). Deletion summaries name the omitted training chain but contain no individual test scores. The manuscript describes AI assistance in Methods and [Acknowledgments](paper/declarations.tex).

## Build the manuscript

The [paper directory](paper/) contains the [main bibliography](paper/main.bbl), [SI source](paper/supporting.tex) and [SI bibliography](paper/supporting.bbl), [three vector figures](paper/figures/), [table fragments](paper/tables/) and [build notes](paper/README.txt). From the repository root, run pdfLaTeX three times per document to resolve cross-references. No BibTeX, GPU, data download or model training is needed.

```sh
(
  cd paper || exit 1
  for doc in main supporting; do
    for pass in 1 2 3; do
      pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error "$doc.tex" || exit 1
    done
  done
)
```

## Earlier 32-chain study

SI Section S1 describes the historical panel of eight pilot entries and 24 further entries. The [earlier manuscript](https://github.com/jinsixiong9-coder/beat-the-moving-average-first/blob/415d07f89dee850298e02d73b5b9186596d70b53/paper/main.pdf), [original draft](review/original/), [中文逐项核验](review/Review_checks_zh.md), [archived analyses](analysis/legacy/) and [ATLAS data notice](DATA_NOTICE.md) refer to that study.

<details>
<summary>Earlier tables, verification commands and archived runs</summary>

The table numbers and commands below refer to the earlier manuscript only. Use a separate checkout of `415d07f` to rebuild those plots; they do not generate the current paper's figures.

- [Earlier Table 2 data](analysis/tables/primary_pairs.csv): one- and two-trajectory training, full and differences-only inputs, and paired gains. The reference `A` is the 12-frame mean. At 100 ps, both differences-only networks beat this mean on all 24 primary entries, not necessarily their full-input counterparts.
- [Earlier Tables 4–6 data](analysis/tables/ns_pairs.csv): `local` denotes held-out trajectories, `transfer` held-out proteins. The score is the equally weighted mean of within-entry percentage reductions, **not** the percentage change between two panel MAEs. `fold0`–`fold3` summarize shared fits, not independent replications.
- [Time-block comparison](analysis/tables/blocked_summary.csv), [sequence screen](analysis/tables/sequence_pairs.csv), [scoring-only exclusion check](analysis/tables/known_label_sensitivity.csv) and [absolute-loss weights](analysis/tables/lad_weights.csv).

Table key: `ps` is in picoseconds. `Hold` = persistence; `Long` = selected single window; `Mix` = W₂ (least squares); `Mix_L1` = W₁ (smoothed absolute loss); `Equal` = equal scale weights. `M` = MLP and `P` = T+. A trailing `0` removes the current level, `9` uses nine window summaries, `_L1` denotes absolute-error training, `P9_log` uses log-width positions and `M_raw501` reads unpooled historical deviations. Errors are in Å or Å². A blank MSE is unreported, not zero.

### Verify the earlier results without training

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

### What was retained from the earlier study

`analysis/legacy/` includes the two original A100 exports, reduced signals and a separate manifest. `analysis/runs/` holds the added selected ensembles, validation grids and scores. [The handover manifest](analysis/tables/handover_sha256.csv) records 1,220 saved CPU files including all four raw-history MLP folds. [The L4 manifest](analysis/tables/gpu.json) records the 204 disjoint additions to `runs/`. Frozen full-model scores and the W₁ fit are separate in `analysis/tables/`. The [transfer receipt](analysis/tables/transfer_receipt.json) describes the original transport files, not checksums for regenerated ZIPs.

The following scripts document the experiment design; **none is needed to read the manuscript**. Keep any fresh experiments outside the archived run tree. `extra_train.py` addresses `primary` (indices 0–23) and `delta`, `fullL1`, `deltaL1`, `nine` (0–31), in primary-then-pilot order with exclusive stop indices. `refit.py` consumes both validation curves to produce `dual_delta`. `raw501.py` and `scale_sensitivity.py` cover the four cross-protein groups. `blocked.py` and `sequence_check.py` implement the time and sequence diagnostics. `pack_resume.py` reconstructs a portable handover; `gpu_resume.py` is for that extracted bundle, with `signals/` and `frozen/`, **not** the repository root. `lad_control.py` implements the separate GPU loss-matched baseline. `import_gpu.py` verifies the original nested transfer and refuses conflicting files. Hardware and library differences can affect optimization paths. The archived checks are not an independent retraining of every model.

</details>

This is a manuscript and supporting archive, not a record of submission or peer review.

## License

Aaron Wu licenses the original software in this repository under the [MIT License](LICENSE). This includes the scripts and notebook code in the [original analysis](https://github.com/jinsixiong9-coder/beat-the-moving-average-first/tree/415d07f89dee850298e02d73b5b9186596d70b53/analysis), [v2 benchmark](https://github.com/jinsixiong9-coder/beat-the-moving-average-first/tree/9168826613190387605e8a0fcd454a2b951a649f/v2) and [revision](https://github.com/jinsixiong9-coder/beat-the-moving-average-first/tree/b36a2b8de20c7142ed2e6f01ff8de48c35a93ea4/revision) snapshots cited in the manuscript.

The MIT License does not cover the manuscript, figures, data, scores, model weights or third-party material. [ATLAS data](DATA_NOTICE.md) remain subject to CC BY-NC 4.0 and mdCATH data to CC BY 4.0. The archived [v2/LICENSE](https://github.com/jinsixiong9-coder/beat-the-moving-average-first/blob/9168826613190387605e8a0fcd454a2b951a649f/v2/LICENSE) describes these data terms, not the software license.
