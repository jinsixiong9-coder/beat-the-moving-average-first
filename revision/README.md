# Beat the Moving Average First: analysis and verification code

**Aaron Wu · Benchmarking Protein Distance and Contact Forecasts**

This directory contains the source for the 37-chain study, the training-set sensitivity analysis, the supplementary checks and the manuscript plots. The earlier ATLAS benchmark and the mdCATH transfer analysis are in [`../v2/`](../v2/), preserved at [9168826](https://github.com/jinsixiong9-coder/beat-the-moving-average-first/tree/9168826613190387605e8a0fcd454a2b951a649f/v2). The original locked test was completed once. This revision does not change that test or its protocol.

## What can be run from this directory?

| Task | Starting point | Inputs |
| --- | --- | --- |
| Repeat the separate 37-chain study on a fresh runtime | [`Rerun_extension_Colab.ipynb`](Rerun_extension_Colab.ipynb) | Public ATLAS files, a GPU and the packages listed below. No access to the original Drive is needed. |
| Inspect the training and evaluation logic | [`extension/`](extension/) | The notebook contains the same six scripts and two planning documents, including the coverage amendment. |
| Inspect the later post hoc results | [Scripts and receipts](posthoc/) · [Aggregate tables](posthoc/results/) | Reading these summaries needs no GPU. Rechecking them needs private archives. The deletion rows summarize the test panel, not individual test scores. |
| Check saved errors, component weighting and trajectory decoding | [`verification/code/`](verification/code/) | The original evidence archive, including the saved score, split and audit records. The geometry check also uses new downloads of the public trajectories. |
| Rebuild figures and table fragments | [`figures.py`](figures.py) and [`tables.py`](tables.py) | The evidence archive's CSVs and two fitted weight vectors. These scripts are relative to the extracted archive root, not to a bare code checkout. |

### Fresh extension run

Use an empty Google Colab GPU runtime. Review the notebook, then run the cells in order. The notebook downloads about 1 GB of public data and consumes GPU time. It does not mount Drive and does not repeat the original 30-chain assessment. Save the new output archive separately. The notebook was assembled after the analysis; its embedded sources were compared byte for byte, not rerun as a second experiment.

The screen retained **37** of a planned 96 chains; `obs96` is the original directory name. The three rotating splits overlap. The training deletions were a post hoc sensitivity analysis on the original 19/6/12 split, not additional independent tests. `certified_resume.py` calls `influence.py` and retries failed optimization certificates with a tighter solver tolerance and unchanged acceptance bound.

Recorded session (not a device log for each original fit): NVIDIA A100-SXM4-40GB, Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, NumPy 2.4.6, SciPy 1.16.3, Numba 0.64.0, Requests 2.34.2. The original training seeds were 11, 29 and 47. L4 GPUs were also used during the project. The separate [post hoc control](posthoc/results/L4/complete.json) used an NVIDIA L4; its ranges use only the new fits. Runtime versions and hardware can affect a fresh run.

### Verification and provenance

- `reconcile.py` compares stored score rows with the summary tables. `check_sealed.py` computes the component sensitivity. Neither fits a model.
- `obtain_public.py` and `convert_xtc.py` prepare inputs for `trajectory_check.py`. The second reader uses the versions in `reader-lock.txt`. `bundle_inputs.py` packages the selected records; `run_checks.py` runs the checks in a separate environment.
- These scripts are not a substitute for the original evidence. This directory contains **no** raw trajectories, saved weights, entry-level scores or private audit files. It does not grant access to them. The Git checkout alone cannot reproduce the historical saved-score checks.
- From this directory, `shasum -a 256 -c SHA256SUMS` checks the 19 archived source and protocol files. The manifest does not cover this README or the Git attributes file.

### Sources and attribution

The training data, main comparison and paired-observable study use [ATLAS](https://www.dsimb.inserm.fr/ATLAS/) (Vander Meersche et al., [2024](https://doi.org/10.1093/nar/gkad1084)). The separate external evaluation uses [mdCATH](https://doi.org/10.1038/s41597-024-04140-z) (Mirarchi et al., 2024). See [the dataset notes](../v2/DATASETS.md) for attribution, processing and data terms. The data licenses are distinct from rights in the source and manuscript. OpenAI Codex assisted with design, coding, execution, verification and plotting. The plots are generated in Python from recorded values.
