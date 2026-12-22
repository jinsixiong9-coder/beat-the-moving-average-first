# JCIM extension · Colab reproduction

The original 32-entry paper and archive are unchanged. Work on the private
`v2-jcim` branch. Read [PROTOCOL.md](PROTOCOL.md) before execution and
[DECISIONS.md](DECISIONS.md) for deviations and implementation choices. Only
**1 ns cross-protein ATLAS `M9_L1` vs `W1` on the locked subset** is primary;
all other contrasts, including the old-panel comparison, are exploratory.

**This run is sealed.** Its single protected assessment is complete. To check the
existing results, use the setup below, mount the original Drive, and go directly
to [Recreate the tables without fitting](#recreate-the-tables-without-fitting).
Do not restart the pipeline or create a second holdout. The stage list documents
how the original run was produced. Only saved-forecast checks are appropriate
for the closed release. The code checkout alone has no raw trajectories or
per-origin predictions; a full audit needs the corresponding private Drive.

## Start a private GPU runtime

1. In a **private Colab notebook**, select a GPU runtime (the reference preflight
   used an L4). Give that notebook access to `GITHUB_TOKEN` in Colab Secrets. A
   fine-grained token needs only Contents: read for this repository. Do not put
   it in a cell, URL, file, shell history, Git remote, or output. Paste the code
   of [colab_setup.py](colab_setup.py) into a private cell and run it using the
   Colab MCP connection. It reads the secret inside Colab, checks the pushed
   branch and protocol, changes into `/content/beat-ma-v2`, and mounts MyDrive.
2. Use the Python/CUDA/PyTorch image and dependencies in
   [environment.lock](environment.lock). Keep the image-provided CUDA wheel.
   Run in **Colab**, not in a local terminal:

   ```python
   import shutil, subprocess, sys, torch
   assert torch.cuda.is_available()
   if not shutil.which('mmseqs'):
       subprocess.run(['apt-get', '-qq', 'update'], check=True)
       subprocess.run(['apt-get', '-qq', 'install', '-y', '--no-install-recommends',
                       'mmseqs2=15-6f452+ds-2'], check=True)
   subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=:all:',
                   '-r', 'v2/environment.lock'], check=True)
   ```

   Restart the Python kernel if changes to imported packages require it, then
   repeat the checkout/mount cell. The complete package list is hashed in each
   stage log. For exact resume use the same runtime stack; a release interrupted
   under one freeze refuses a different CUDA/torch/GPU/environment.
3. Use the root in [config.json](config.json), `/content/drive/MyDrive/beat-ma-v2`.
   Ensure there is space for both archives and computed artifacts before launch.
   Acquisition uses the official distribution and stores archives directly on
   Drive. `sources/` has the inputs and download receipts, `signals/` the Cα
   distances. `manifests/` holds ordered selection, QC, splits and overlap
   audits. See [DATASETS.md](DATASETS.md) and [LICENSE](LICENSE) for simulation
   details and data reuse terms.

## Original execution and resume

Use `python -u` from the repository root on Colab. For a long run, start the
command once as a subprocess with both stdout and stderr redirected to a
uniquely named file on Drive. Monitor that file and the stage receipts; do not
launch a second writer. Colab can terminate idle or expired runtimes even if a
job is running, so reconnect and check the logs before restarting it.

| Command (in Colab) | Stops after |
|---|---|
| `python -u v2/run.py --through selfcheck` | Synthetic feature/geometry/split and numerical checks |
| `python -u v2/run.py --through atlas` | ATLAS download and projection for the fixed 150-chain plan |
| `python -u v2/run.py --through split` | Component assignment, zero-overlap checks and comparison split |
| `python -u v2/run.py --through primary` | Main contrast fits, baselines, and **open** forecasts only |
| `python -u v2/run.py --through public` | Additional native arms and published split if estimable |
| `python -u v2/run.py --through external` | Matched-cadence ATLAS fits, mdCATH QC, and direct transfer forecasts |
| `python -u v2/run.py --through prelock_audit` | Reconstructed exploratory tables and independent pre-release check |
| `python -u v2/run.py --through report` | **One-way release**, locked forecasts, table reconstruction, audit and Drive report |

Each command resumes compatible saved work. Partial byte downloads use HTTP
Range where provided. Native neural fitting resumes at completed seed/rate
checkpoints (epochs 3/6/12), not in the middle of a batch. Inference saves by
panel × fold × entry × model × seed. Successful artifacts and their metadata
are kept under `fits/`, `forecasts/` and `stages/`; do not edit receipts or move
old outputs into a new run. Logs record UTC, revision, GPU, CUDA, torch and
package-list digest. If runtime loss leaves a stage without a finish timestamp,
that interval is reported as incomplete rather than estimated as zero.

### Original single-release procedure

Wait for all exploratory work and `prelock_audit` to pass. Do not use open or
published comparison scores to change **any** frozen setting. Refresh the
private checkout, verify it is clean and at the pushed revision, then run the
prelock audit on that revision. Start `--through report` only when ready for
formal release. Never call forecast functions by hand on locked inputs.

`release/freeze.json` binds the pushed revision, protocol, source manifests,
signals, model/validation artifacts, environment and the audit. `started.json`
and `completed.json` record the single release window. An interrupted release
may resume under the same freeze, skipping verified forecasts. A `.claim`
without a matching completed forecast indicates uncertain execution. The code
fails closed; do not remove the claim, reset the state, change the holdout, or
invoke a second evaluation. After completion use the saved-forecast audit only.

Before unlock, [evidence.py](evidence.py) checks the sampled prefixes and
published role membership, the mdCATH screen, optimizer bounds and selected
window widths. It also replays each saved neural checkpoint **on its original
validation fold only** and checks the saved validation score. No parameter is
updated. Release requires the complete input inventory to match this audit.

## Recreate the tables without fitting

The report stage first reconstructs the Drive tables from saved forecasts.
To verify their numerical contents later, run:

```sh
python -u v2/check_all.py --drive-only   # independently recompute Drive tables
python -u v2/check_all.py                # also compare the four paper summaries in v2/results/
python -u v2/check_all.py --legacy-only  # original nine printed tables only
```

| Numerical table | Rows checked by `check_all.py` |
|---|---|
| `native.csv` | All native open, published and locked contrasts; historical 32-entry transfer reference |
| `matched_grid.csv` | Same ATLAS-trained fits on coarse ATLAS and mdCATH for 1 and 5 ns; per-fit and domain-averaged contrasts |
| `sparse.csv` | Native contrasts at stride 1,001 from the same saved predictions (no refit) |
| `primary.csv` | Exactly one row: locked, all origins, 1 ns, absolute-loss nine-scale MLP vs W1 |
| `entry_scores.csv` (Drive only) | All entry/fold MAE and MSE, with replica counts and origins per replica |

The auditor constructs the target index grid independently, checks the hashes
and seed ensemble, recalculates MAE, entry-weighted reductions, wins, ties and
fold ranges, and checks full-precision numeric cells (absolute tolerance
`1e-6`, in Å for MAE; counts exact). In a published-split table the fold range is
blank, not zero. `legacy32` reflects archived **scores**, not re-inference from
saved per-origin predictions; the old format does not contain every forecast.
`--legacy-only` recomputes the original Tables 1–6 and A1–A3 from archived
scores and checks their printed rounding; the table keys, in order, are
`short`, `main`, `split`, `extended`, `loss`, `raw`, `state`, `mse`, `l1`.
It leaves the historical tree unchanged. The new full-precision summary CSVs
are the numerical references for the v2 manuscript.

Keep raw data, signals, fits, forecasts, entry-level score tables, figures and
logs on Drive. Only the four aggregate tables go into `v2/results/`. See
[CITATION.cff](CITATION.cff) for manuscript attribution. This workflow does not
publish the repository or deposit results in a public archive.

### Coverage in this run

The strict split contains 96 development, 24 open, and 30 locked entries.
The published split is **not estimable** on the fixed cohort: none of its 82
test chains is in the sample. Its nonlocked role counts are 89/2/0; no
`published` score rows should appear. The absence is intentional. See the
[decision log](DECISIONS.md) for class coverage, provenance and overlap counts.

### Reading the four committed summaries

The results are direct copies of the verified numerical references on Drive,
not hand-edited manuscript cells. From the repository root in Colab, **one**
`python -u v2/check_all.py` compares every row in all four files and the Drive
entry table, then checks the original manuscript. For quick inspection only:

| Question | File and row selection |
|---|---|
| Sole primary estimate | [primary.csv](results/primary.csv); identical to `analysis=primary` in `native.csv` |
| Transfer on ATLAS, including loss, history and baseline controls (original Tables 4–6) | [native.csv](results/native.csv), `panel=legacy32`, `open` or `locked`; `ps=100`, `1000` or `5000` |
| Reduced temporal overlap | [sparse.csv](results/sparse.csv), `stride=1001`; 9 origins per replica, computed from the same native forecasts |
| Direct external application with ATLAS-only training | [matched_grid.csv](results/matched_grid.csv), `panel=matched` (24 open ATLAS chains) or `external` (150 mdCATH domains); `ps=1000` or `5000` |

`Hold` is persistence. `VAR`, `M`, `P` are the direct linear, MLP and T+
models; `DVAR`, `M0`, `P0` are differences-only variants. `Long` is the
validation-selected single window, `Equal` the uniform average, `Mix4` the
four-scale control, `W1` and `W2` the nine-scale smoothed absolute- and
squared-error simplex fits. `M9` and `P9` use nine-scale summaries;
`_L1` denotes absolute rather than squared loss, `P9_log` uses log-width
positions, and `M_raw501` reads raw chronological deviations. `Mean12`
includes the current sample; on the 1 ns grid its look-back is 11 ns, not
110 ps. The matched grid uses ATLAS-only refits with six outputs.

`mean_gain_pct` averages the paired within-entry percentage reductions,
not the ratio of `mae_A` to `reference_mae_A`. Positive values favor `model`.
The min/max of `fold0`–`fold3` show heterogeneity, **not** confidence limits.
For `external`, average MAE over the four fits per domain and method before
taking the ratio. See [DECISIONS.md](DECISIONS.md) for topology overlap and
why the public test comparison is absent.
