"""CPU-only 1 ns post hoc check: no v2 model code, training or inference."""

import argparse
import csv
from datetime import datetime, timezone
import io
from pathlib import Path
import platform
import re

import numpy as np

from posthoc_common import (
    HERE, PLAN_COMMIT, PLAN_SHA256, PRIMARY, PRIMARY_TOL, ORIGINAL_SEEDS,
    V2_COMMIT, V2_DEFAULT, apart, checked_root, csv_bytes, digest, encoded,
    plan_gate, primary_gate, publish, read, require, sha, v2_reference,
)

FORMS = [("M9_L1", seed) for seed in ORIGINAL_SEEDS] + [("W1", "fixed")]


class LockedArchive:
    def __init__(self, root, source):
        self.root = root
        self.release = root / "release"
        self.locked = root / "forecasts" / "locked"
        cfg = read(source / "config.json")
        self.freeze = read(self.release / "freeze.json")
        self.freeze_sha = sha(self.release / "freeze.json")
        self.completed = read(self.release / "completed.json")
        start = read(self.release / "started.json")
        require(
            start["freeze"] == self.completed["freeze"] == self.freeze_sha
            and start["git"] == self.completed["git"] == self.freeze["revision"]
            and start["protocol"] == cfg["protocol"] == self.freeze["protocol"],
            "Sealed release binding mismatch",
        )
        self.inputs = self.freeze["inputs"]
        self.split_sha = self.inputs["manifests/split.json"]
        atlas = root / "manifests" / "atlas.json"
        split = root / "manifests" / "split.json"
        require(sha(atlas) == self.inputs["manifests/atlas.json"], "Atlas manifest changed")
        require(sha(split) == self.split_sha, "Split changed since freeze")
        self.entries = read(atlas)["entries"]
        bins = read(split)["bins"]
        self.jobs = [(q, k) for q in range(4) for k in bins[f"locked{q}"]]
        ids = {k for _, k in self.jobs}
        require(
            [list(job) for job in self.jobs] == self.freeze["jobs"]
            and [len(bins[f"locked{q}"]) for q in range(4)] == [8, 8, 7, 7]
            and len(ids) == 30 and set(self.completed["manifests"]) == ids
            and all(re.fullmatch(r"[a-z0-9]{4}_[A-Za-z0-9]+", k) for k in ids),
            "Expected precisely the sealed 30 distinct chains in their original folds",
        )
        native = cfg["native"]
        step = native["step_ps"]
        self.t = np.arange(500, 9500)
        self.lags = np.array([10, 100, 500])
        require(
            tuple(cfg["train_seeds"]) == ORIGINAL_SEEDS
            and (self.lags * step).tolist() == native["ps"] == [100, 1000, 5000],
            "Unexpected native grid or M9_L1 seeds",
        )

    def arrays(self, q, k):
        folder = self.locked / str(q) / k
        manifest_path = folder / "manifest.json"
        require(sha(manifest_path) == self.completed["manifests"][k], f"{q}/{k}: manifest changed")
        manifest = read(manifest_path)
        signal_name = f"signals/atlas/{k}.npy"
        signal = self.entries[k]["signal"]
        raw_d = (self.root / signal_name).read_bytes()
        require(digest(raw_d) == signal == self.inputs[signal_name], f"{k}: signal changed")
        d = np.load(io.BytesIO(raw_d), allow_pickle=False)
        require(d.shape == (3, 10000, 3) and np.isfinite(d).all(), f"{k}: invalid signal")
        truth = d[:, self.t[:, None] + self.lags]
        predictions = []
        for arm, seed in FORMS:
            stem = f"{arm}_{seed}"
            npz = folder / f"{stem}.npz"
            raw = npz.read_bytes()
            require(digest(raw) == manifest[npz.name], f"{npz}: manifest hash mismatch")
            key = dict(
                label="locked", fold=q, id=k, arm=arm, seed=seed,
                selection=self.inputs[f"fits/strict/{q}/{arm}/selected.json"],
                signal=signal, split=self.split_sha,
            )
            claim = read(folder / f"{stem}.claim")
            require(
                claim["key"] == key and claim["freeze"] == self.freeze_sha,
                f"{npz}: claim not bound to the locked release",
            )
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                hat = z["forecast"]
                require(
                    hat.shape == truth.shape and hat.dtype == np.dtype("<f8")
                    and np.isfinite(hat).all() and z["key"].item() == digest(encoded(key))
                    and digest(hat.tobytes()) == z["sha"].item(),
                    f"{npz}: saved forecast key, array checksum, shape or values invalid",
                )
            predictions.append(hat)
        return truth, predictions[:3], predictions[3]


def mae(truth, prediction):
    # Full-grid reduction, then select the 1 ns column, as in v2/check_all.py.
    return float(np.abs(truth - prediction).mean((1, 3)).mean(0)[1])


def scores(label, records):
    # Match the sorted-by-chain reduction in v2/check_all.py:summarize.
    records = sorted(records, key=lambda row: row["id"])
    n = len(records)
    require(n == 30 and len({r['id'] for r in records}) == n, "Incomplete score panel")
    a = np.array([row["mae_A"] for row in records])
    b = np.array([row["reference_mae_A"] for row in records])
    g = np.array([row["gain_pct"] for row in records])
    require(np.isfinite(g).all(), "Invalid gain")
    return dict(
        model=label, n=n, mae_A=float(a.mean()), reference_mae_A=float(b.mean()),
        mean_gain_pct=float(g.mean()), median_gain_pct=float(np.median(g)),
        wins=int((a < b).sum()), ties=int((a == b).sum()),
        **{f"fold{q}": float(np.mean([r["gain_pct"] for r in records if r["fold"] == q]))
           for q in range(4)},
    )


def row(fold, chain, model, a, b):
    require(np.isfinite((a, b)).all() and a >= 0 and b > 0, "Invalid MAE")
    return dict(fold=fold, id=chain, model=model, mae_A=a, reference_mae_A=b,
                gain_pct=100 * (1 - a / b))


def run(root, checkout, output):
    root = checked_root(root)  # Before any output (and no mount attempt).
    plan_gate()
    source = v2_reference(checkout)
    output = apart(output, root, checkout)
    require(output.parent.is_dir() and not output.exists(), "Use a new output directory")
    with (source / "results" / "primary.csv").open(newline="") as f:
        ref = list(csv.DictReader(f))
    require(len(ref) == 1 and tuple(ref[0][k] for k in
            ("panel", "model", "reference", "ps", "stride")) ==
            ("locked", "M9_L1", "W1", "1000", "1"), "Unexpected original primary row")
    primary_gate({k: type(target)(ref[0][k]) for k, target in PRIMARY.items()})

    arc = LockedArchive(root, source)
    ensemble_rows = []
    for fold, chain in arc.jobs:
        truth, seeds, w1 = arc.arrays(fold, chain)
        ensemble_rows.append(row(fold, chain, "ensemble", mae(truth, np.stack(seeds).mean(0)),
                                 mae(truth, w1)))
    ensemble = scores("ensemble", ensemble_rows)
    primary_gate(ensemble)  # Do not score even one individual seed before the gate.
    print("Ensemble reproduction PASS", ensemble, flush=True)

    by_seed = {s: [] for s in ORIGINAL_SEEDS}
    for (fold, chain), ens in zip(arc.jobs, ensemble_rows, strict=True):
        truth, seeds, _ = arc.arrays(fold, chain)
        for s, forecast in zip(ORIGINAL_SEEDS, seeds, strict=True):
            by_seed[s].append(row(fold, chain, f"seed_{s}", mae(truth, forecast),
                                  ens["reference_mae_A"]))
    summaries = [scores(f"seed_{s}", by_seed[s]) for s in ORIGINAL_SEEDS]
    mean = dict(model="mean_of_seed_summaries", n=30, **{
        k: float(np.mean([result[k] for result in summaries]))
        for k in ensemble if k not in ("model", "n")
    })
    output.mkdir()
    results = [ensemble, *summaries, mean]
    paths = {
        "summary.csv": csv_bytes(results),
        "per_chain.csv": csv_bytes(ensemble_rows + [r for s in ORIGINAL_SEEDS for r in by_seed[s]]),
    }
    receipt = {
        "analysis": "posthoc_locked_cpu", "status": "ensemble_reproduced_and_seeds_scored",
        "utc": datetime.now(timezone.utc).isoformat(),
        "plan_commit": PLAN_COMMIT, "plan_sha256": PLAN_SHA256,
        "pinned_v2": V2_COMMIT, "v2_scoring_sha256": sha(source / "check_all.py"),
        "scorer_sha256": sha(HERE / "score_locked.py"),
        "python": platform.python_version(), "numpy": np.__version__, "cpu_only": True,
        "original_release_git": arc.freeze["revision"], "release_freeze_sha256": arc.freeze_sha,
        "release_completed_sha256": sha(arc.release / "completed.json"),
        "split_sha256": arc.split_sha, "verified_chain_manifests": len(arc.jobs),
        "verified_forecasts": len(arc.jobs) * len(FORMS), "horizon_ps": 1000, "stride": 1,
        "fold_counts": [8, 8, 7, 7], "seeds": list(ORIGINAL_SEEDS),
        "tolerance_absolute": PRIMARY_TOL, "reproduced": ensemble,
        "positive_single_seed_mean_gains": sum(r["mean_gain_pct"] > 0 for r in summaries),
        "validation_selection": "learning rate and epoch selected by ensemble validation error",
        "files_sha256": {k: publish(output / k, v) for k, v in paths.items()},
    }
    publish(output / "receipt.json", encoded(receipt))
    print(paths["summary.csv"].decode(), end="", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2-root", type=Path, default=V2_DEFAULT)
    p.add_argument("--pinned-v2", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.v2_root, args.pinned_v2, args.out)


if __name__ == "__main__":
    main()
