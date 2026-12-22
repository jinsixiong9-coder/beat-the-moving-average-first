# Post hoc checks · 1 ns

The primary estimate remains **+0.3276%**. These checks are descriptive, not additional locked tests. [PLAN.md](PLAN.md) was committed by itself at `d14b8f1` before scoring. [Posthoc_Colab.ipynb](Posthoc_Colab.ipynb) pins the code used for the checks at `1ebbbe6`. There are no private input files, fitted models or test records in this directory.

## A — CPU only

From this repository, using Python ≥3.11 with NumPy and full Git history:

```sh
git worktree add --detach /content/btma-v2-reference 9168826613190387605e8a0fcd454a2b951a649f
python -B -u revision/posthoc/score_locked.py \
  --v2-root /content/drive/MyDrive/beat-ma-v2 \
  --pinned-v2 /content/btma-v2-reference --out "$NEW_A_DIRECTORY"
```

The output must not already exist; its parent must exist. Read-only, byte-identical subsets of the archive are supported. The scorer follows the pinned `entry_rows`/`summarize` reductions without importing v2 or generating any predictions. It verifies each of the four requested forecasts per chain and their claims, and checks the ensemble before individual scoring. Report `summary.csv` **before** B. Learning rate and epoch were selected for the ensemble. The last summary row averages individual summaries, not forecasts.

## B — only on a Google Colab NVIDIA L4

The notebook uses an **already mounted** Drive and the verified A results. Use one runtime and one writer, and keep the extension archive and A inputs read-only. The optional local packaging command below accepts the original private `extension` directory with both receipts, `obs96` and `influence`. The reduced ZIP omits prior fitted parameters and score tables. Keep it private.

```sh
python -B revision/posthoc/inputs.py --extension "$PRIVATE_EXTENSION" \
  --a "$A_RESULTS" --pack "$PRIVATE_OUTPUT/posthoc37-inputs.zip"
```

The L4 runner accepts that ZIP or the original directory. Confirm A first. Use a fresh child directory under the dedicated Drive results folder, outside either input archive. The same path must be used for resume.

```sh
python -B -u revision/posthoc/run_l4.py --a "$A_RESULTS" \
  --archive "$PRIVATE_ARCHIVE" --out "$L4_RESULTS" --preflight
# Only after successful preflight, with no other active writer:
python -B -u revision/posthoc/run_l4.py --a "$A_RESULTS" \
  --archive "$PRIVATE_ARCHIVE" --out "$L4_RESULTS"
```

- No installation, mount, fallback GPU or runtime reset. Original modules are imported in temporary storage. `experiment.neural` uses the whole ensemble validation grid. `influence.py` is not imported: its top-level and comparison code requires legacy scores. We reuse its settings, direct-window GPU verification and refit design, not the legacy comparisons.
- Each model has a separate NPZ with its run binding, metadata and array checksums. A write is flushed, renamed and verified before fitting the next model. Do not launch another writer after browser disconnection. If the old process ended, rerun the same command; validated checkpoints are skipped. If the runtime was lost and `WRITER/owner.json` remains, first independently confirm that the previous runtime no longer exists, then supply `--recover-lock` with that exact stranded owner token. Never use this to displace a live writer. A mismatched environment, invalid result, or failed certificate stops the run.
- `run.json` records the sources, devices, versions, inputs, roles and design. `fit_freeze.json` binds all 270 model files before any test evaluation. Valid results require `complete.json`, including the digest of each CSV and validation of 3,240 MAEs. See `solver_events/` for any certificate retries.
- `fits.csv` gives the 180 refit/reference gains, selected hyperparameters and test wins; `by_chain.csv` gives the 1,080 fitted-set/test-chain MAE triples. `paper_differences.csv` is the **only** historical numerical comparison. `ranges.csv`, `deletions.csv` (all 114) and `outside.csv` compare only new L4 fits. Equality is inside; classifications use full precision. A range is not a confidence interval; outside does not rule out reduced training size, and inside does not rule out deletion effects.

Local control-flow tests: `python -B -m unittest discover -s revision/posthoc -p 'test_*.py'`. They do not train or perform inference.

For an independent, read-only arithmetic and integrity check of a finished archive, with no GPU or model loading, run `python -B revision/posthoc/verify_results.py --a "$A_RESULTS" --out "$L4_RESULTS"`. This checks the checkpoint file hashes, recomputes all 180 gains from the 12-chain MAE records using a different reduction, and reconstructs every range classification.

## Aggregate records and later component bootstrap

[results/locked_cpu](results/locked_cpu) and [results/L4](results/L4) contain the two aggregate reports and their original receipts. A deletion row identifies the omitted **training** chain and summarizes all 12 test cases. The receipts also identify private files by digest. Test-level CSVs, forecast arrays, inputs and checkpoints are not included.

After seeing the locked results, we added a **separate post hoc** 95% percentile interval. It is not part of the frozen plan. With the original private `locked30.csv` produced by [check_sealed.py](../verification/code/check_sealed.py), run:

```sh
python -B revision/posthoc/bootstrap_locked.py /private/path/locked30.csv
```

The script checks the file digest and recomputes the 30 ensemble gains from MAEs. The component labels follow the archived split's filtered order, not a sort by size or fold. Each of 20,000 draws samples 21 components with replacement (`default_rng(20261222)`) and repeats **all** chains in each sampled component, including repeated draws. Divide by the number of chains in that draw, which can vary. The 2.5th and 97.5th percentiles use linear interpolation. Compare stdout with [bootstrap.json](results/locked_cpu/bootstrap.json). No model selection, inference or retraining is involved. Public panel summaries alone cannot reproduce this interval.
