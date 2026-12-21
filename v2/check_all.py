"""Recompute v2 metrics from saved seed forecasts, never from a live network.

Passing requires complete manifests and an independent, existing numerical target.
Missing values and NaN never compare equal. Reference publication is a separate step.
"""

import argparse
import csv
import math
import re
from collections import defaultdict

import numpy as np

from common import CFG, HERE, REPO, ROOT, ensure, git, read, run, save, save_csv, sha
from design import NATIVE, arms, checked_split, distances, mode
from predict import (
    RELEASE,
    SETTINGS,
    expected_key,
    folder_for,
    inventory,
    keys,
    read_prediction,
    split_hash,
    targets,
)

TOL = 1.0e-6
PAPER = ("native.csv", "matched_grid.csv", "sparse.csv", "primary.csv")
NUMERIC = {
    "mae_A",
    "reference_mae_A",
    "mean_gain_pct",
    "fold_min_pct",
    "fold_max_pct",
    "median_gain_pct",
    "fold0",
    "fold1",
    "fold2",
    "fold3",
    "mse_A2",
}


def csvrows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compare(rows, file):
    other = csvrows(file)
    ensure(rows and len(rows) == len(other), f"{file}: missing/extra rows")
    largest = 0.0
    for i, (a, b) in enumerate(zip(rows, other), 2):
        ensure(list(a) == list(b), f"{file}: column mismatch")
        for col, v in a.items():
            where = f"{file.name}:{i}:{col}"
            if col not in NUMERIC or v == "":
                ensure(
                    str(v) == b[col], f"{where}: key, missing value or count mismatch"
                )
            else:
                diff = abs(float(v) - float(b[col]))
                ensure(
                    math.isfinite(diff) and diff <= TOL,
                    f"{where}: absolute discrepancy {diff} > {TOL}",
                )
                largest = max(largest, diff)
    return largest


def entry_rows(label, independent, manifest_hashes):
    scheme = SETTINGS[label]
    cfg = CFG[mode(scheme)]
    db = "mdcath" if label == "external" else "atlas"
    fields = arms(scheme)
    for q, k in targets(label):
        folder = folder_for(label, q, k)
        manifest = read(folder / "manifest.json")
        required = {f"{a}_{s}.npz" for a in fields for s in keys(a)}
        ensure(
            set(manifest) == required
            and {p.name for p in folder.glob("*.npz")} == required,
            "missing/extra forecast",
        )
        mh = sha(folder / "manifest.json")
        if label == "locked":
            ensure(
                read(RELEASE / "completed.json")["manifests"][k] == mh,
                "locked manifest changed",
            )
        manifest_hashes[str(folder.relative_to(ROOT))] = mh
        d = distances(scheme, db, k)
        # Explicit native and coarse grids, independent of the training example constructor.
        t = np.arange(24, 95) if scheme == "coarse" else np.arange(500, 9500)
        lags = np.array([1, 5] if scheme == "coarse" else [10, 100, 500])
        ensure((lags * cfg["step_ps"]).tolist() == cfg["ps"], "horizon mismatch")
        truth = d[:, t[:, None] + lags]
        for a in fields:
            predictions = []
            for s in keys(a):
                p = folder / f"{a}_{s}.npz"
                ensure(sha(p) == manifest[p.name], f"changed forecast: {p}")
                key = expected_key(label, q, k, a, s)
                if label == "locked":
                    claim = read(p.with_suffix(".claim"))
                    ensure(
                        claim["key"] == key
                        and claim["freeze"] == read(RELEASE / "started.json")["freeze"],
                        "unbound holdout row",
                    )
                predictions.append(read_prediction(p, key, truth.shape))
            pred = (
                np.stack(predictions).mean(0)
                if not independent
                else sum(predictions) / len(predictions)
            )
            if a in ("Hold", "Mean12"):
                ref = (
                    d[:, t] if a == "Hold" else sum(d[:, t - i] for i in range(12)) / 12
                )
                ensure(
                    np.max(np.abs(pred - ref[:, :, None])) < 1.0e-8,
                    "incorrect reference forecast",
                )
            for stride in [1, 1001] if scheme != "coarse" else [1]:
                e = truth[:, ::stride] - pred[:, ::stride]
                if independent:
                    abs_err = np.array(
                        [
                            math.fsum(float(abs(x)) for x in e[:, :, j].ravel())
                            / e[:, :, j].size
                            for j in range(len(lags))
                        ]
                    )
                    sq_err = np.array(
                        [
                            np.dot(x.ravel(), x.ravel()) / x.size
                            for x in np.moveaxis(e, 2, 0)
                        ]
                    )
                else:
                    abs_err = np.abs(e).mean((1, 3)).mean(0)
                    sq_err = np.square(e).mean((1, 3)).mean(0)
                ensure(
                    np.isfinite(abs_err).all() and np.isfinite(sq_err).all(),
                    "invalid metric",
                )
                for j, h in enumerate(cfg["ps"]):
                    yield dict(
                        panel=label,
                        fold=q,
                        id=k,
                        model=a,
                        ps=h,
                        stride=stride,
                        replicas=len(d),
                        origins=e.shape[1],
                        mae_A=float(abs_err[j]),
                        mse_A2=float(sq_err[j]),
                    )


def legacy_rows():
    # Historic tables lack saved per-origin forecasts. Preserve provenance rather than
    # imputing predictions or claiming the 32 entries are freshly evaluated.
    aliases = {"Mix_L1": "W1", "Mix": "W2", "A": "Mean12"}
    for r in csvrows(REPO / "analysis/tables/ns_by_entry.csv"):
        name = aliases.get(r["model"], r["model"])
        if r["regime"] == "transfer" and name in NATIVE:
            yield dict(
                panel="legacy32",
                fold=int(r["group"]),
                id=r["id"],
                model=name,
                ps=int(r["ps"]),
                stride=1,
                mae_A=float(r["mae"]),
            )


def contrasts(names):
    for model in names:
        for ref in ("Mean12", "W2", "W1"):
            if model != ref:
                yield model, ref
    yield "W2", "Equal"
    yield "Mean12", "Hold"
    if "Long" in names:
        yield "W2", "Long"


def summarize(rows, independent=False):
    data = defaultdict(dict)
    for r in rows:
        idx = (r["panel"], r["stride"], r["ps"])
        key = (r["id"], r["fold"], r["model"])
        ensure(
            key not in data[idx] and math.isfinite(r["mae_A"]),
            "duplicate or invalid score",
        )
        data[idx][key] = r["mae_A"]
    out = []
    for (label, stride, ps), values in sorted(data.items()):
        names = NATIVE if label == "legacy32" else arms(SETTINGS[label])
        pairs = sorted({(k, q) for k, q, m in values})
        ids = sorted({k for k, q in pairs})
        ensure(len(values) == len(names) * len(pairs), "incomplete model panel")
        if label == "legacy32":
            ensure(len(ids) == len(pairs) == 32, "legacy count mismatch")
        ensure(
            len(pairs) == len(ids) * (4 if label == "external" else 1),
            "incorrect entry weighting",
        )
        qlist = sorted({q for _, q in pairs})
        ensure(qlist == ([0] if label == "published" else [0, 1, 2, 3]), "missing fit")

        def mean(seq):
            a = list(seq)
            return math.fsum(a) / len(a) if independent else float(np.mean(a))

        def gain(a, b):
            ensure(b > 0, "undefined denominator")
            if label == "legacy32" and abs(a - b) < 1e-10:
                return 0.0  # Historical tie rule in analysis/tabulate.py.
            return (b - a) * 100 / b if independent else 100 * (1 - a / b)

        for m, ref in contrasts(names):
            by = defaultdict(list)
            folds = defaultdict(list)
            for k, q in pairs:
                a, b = values[k, q, m], values[k, q, ref]
                by[k].append((a, b))
                folds[q].append(gain(a, b))
            A = [mean(v for v, _ in by[k]) for k in ids]
            B = [mean(v for _, v in by[k]) for k in ids]
            gains = [gain(a, b) for a, b in zip(A, B)]
            fold_means = [mean(folds[q]) for q in qlist]
            category = (
                "primary"
                if (label, stride, ps, m, ref) == ("locked", 1, 1000, "M9_L1", "W1")
                else "exploratory"
            )
            out.append(
                dict(
                    panel=label,
                    analysis=category,
                    model=m,
                    reference=ref,
                    ps=ps,
                    stride=stride,
                    n=len(ids),
                    mae_A=mean(A),
                    reference_mae_A=mean(B),
                    mean_gain_pct=mean(gains),
                    wins=sum(
                        (g > 0 if label == "legacy32" else a < b)
                        for a, b, g in zip(A, B, gains)
                    ),
                    ties=sum(
                        (g == 0 if label == "legacy32" else a == b)
                        for a, b, g in zip(A, B, gains)
                    ),
                    median_gain_pct=float(np.median(gains)),
                    fold_min_pct=min(fold_means) if len(folds) > 1 else "",
                    fold_max_pct=max(fold_means) if len(folds) > 1 else "",
                    **{
                        f"fold{i}": fold_means[i] if i < len(folds) else ""
                        for i in range(4)
                    },
                )
            )
    return out


def check_legacy(summary):
    # Verify historical cross-protein cells against full precision archive and the
    # ACTUAL printed 5-d.p. angstrom / 2-d.p. percentage values; not a 1e-6 test of rounded TeX.
    rows = {
        (r["model"], r["reference"], r["ps"]): r
        for r in summary
        if r["panel"] == "legacy32"
    }
    source = {
        (r["model"], r["reference"], int(r["ps"])): r
        for r in csvrows(REPO / "analysis/tables/ns_pairs.csv")
        if r["regime"] == "transfer"
    }
    aliases = {"W1": "Mix_L1", "W2": "Mix", "Mean12": "A"}
    for (m, b, h), r in rows.items():
        old = source[aliases.get(m, m), aliases.get(b, b), h]
        ensure(
            all(int(old[k]) == r[k] for k in ("n", "wins", "ties")),
            f"legacy counts {m}/{b}/{h}",
        )
        for key, orig in [
            ("mae_A", "mae"),
            ("reference_mae_A", "ref_mae"),
            ("mean_gain_pct", "gain"),
            ("median_gain_pct", "median"),
        ] + [(f"fold{q}", f"fold{q}") for q in range(4)]:
            ensure(
                abs(r[key] - float(old[orig])) <= TOL,
                f"archive discrepancy {m}/{b}/{h}/{orig}",
            )
    tex = (REPO / "paper/main.tex").read_text()

    def lines(tag):
        part = tex.split("\\mt{t:" + tag + "}", 1)[1].split("\\bottomrule", 1)[0]
        return [
            line
            for line in part.splitlines()
            if "&" in line and re.search(r"[+\-]?\d+\.\d{2,}", line)
        ]

    def printed(row):
        return [float(x) for x in re.findall(r"[+\-]?\d+\.\d{2,}", row)]

    hs = [100, 1000, 5000]

    def get(m, b, col):
        return [rows[m, b, h][col] for h in hs]

    def rounded(a, b, n):
        ensure(
            len(a) == len(b)
            and all(f"{x:.{n}f}" == f"{y:.{n}f}" for x, y in zip(a, b)),
            f"printed {n}-digit mismatch: {a} vs {b}",
        )

    models = ["Mean12", "VAR", "DVAR", "M", "M0", "P", "P0", "Long", "W2", "M9", "P9"]
    for row, m in zip(lines("extended"), models, strict=True):
        rounded(
            printed(row)[-3:], get(m, "W2" if m == "Mean12" else "Mean12", "mae_A"), 5
        )
    loss = [
        ("M9", "W2"),
        ("P9", "W2"),
        ("M9_L1", "W2"),
        ("P9_L1", "W2"),
        ("W1", "W2"),
        ("M9_L1", "W1"),
        ("P9_L1", "W1"),
    ]
    for row, (m, b) in zip(lines("loss"), loss, strict=True):
        rounded(printed(row), get(m, b, "mean_gain_pct"), 2)
        ensure(
            [int(x) for x in re.findall(r"\((\d+)\)", row)] == get(m, b, "wins"),
            "printed wins mismatch",
        )
    for row, m in zip(
        lines("raw"), ["M_raw501", "P9_log", "M9_L1", "P9_L1", "W1"], strict=True
    ):
        rounded(printed(row)[:3], get(m, "W2", "mae_A"), 5)
        rounded(printed(row)[3:], get(m, "W2", "mean_gain_pct"), 2)


def reconstruct(locked, independent):
    if locked:
        done = read(RELEASE / "completed.json")
        freeze = read(RELEASE / "freeze.json")
        ensure(
            done["freeze"]
            == sha(RELEASE / "freeze.json")
            == read(RELEASE / "started.json")["freeze"],
            "release integrity",
        )
        ensure(
            done["git"] == freeze["revision"] == read(RELEASE / "started.json")["git"],
            "release revision",
        )
        ensure(freeze["inputs"] == inventory(), "frozen inputs changed")
        ensure(
            all(sha(HERE / name) == h for name, h in freeze["code"].items()),
            "analysis code changed",
        )
        ensure(
            sha(ROOT / "audit/prelock.json") == freeze["audit"],
            "prelock evidence changed",
        )
    else:
        ensure(
            not (RELEASE / "started.json").exists(), "cannot redo prelock after release"
        )
    checked_split()
    mh = {}
    rows = []
    for lab in SETTINGS:
        if lab == "locked" and not locked:
            continue
        rows.extend(entry_rows(lab, independent, mh))
        print("reconstructed", lab, flush=True)
    summary = summarize(rows + list(legacy_rows()), independent)
    check_legacy(summary)
    result = {
        "entry_scores.csv": rows,
        "native.csv": [],
        "matched_grid.csv": [],
        "sparse.csv": [],
    }
    for r in summary:
        name = (
            "sparse.csv"
            if r["stride"] != 1
            else (
                "matched_grid.csv"
                if r["panel"] in ("matched", "external")
                else "native.csv"
            )
        )
        result[name].append(r)
    primary = [r for r in summary if r["analysis"] == "primary"]
    ensure(len(primary) == int(locked), "not exactly the specified primary analysis")
    if locked:
        result["primary.csv"] = primary
    return result, mh


def write_tables(locked):
    tables, _ = reconstruct(locked, False)
    dest = ROOT / "tables" / ("final" if locked else "prelock")
    for name, rows in tables.items():
        save_csv(dest / name, rows)
    if locked:
        print("PRIMARY", tables["primary.csv"][0], flush=True)


def audit(locked, require_repo=False):
    from common import digest, encode

    tables, mh = reconstruct(locked, True)
    stage = "final" if locked else "prelock"
    dest = ROOT / "tables" / stage
    gaps = {name: compare(rows, dest / name) for name, rows in tables.items()}
    if require_repo:
        ensure(locked, "no interim paper comparison")
        for name in PAPER:
            gaps["paper/" + name] = compare(tables[name], HERE / "results" / name)
    result = dict(
        status="verified",
        revision=git("rev-parse", "HEAD"),
        split=split_hash(),
        manifest_digest=digest(encode(mh)),
        max_errors=gaps,
        counts={n: len(r) for n, r in tables.items()},
        tables={name: sha(dest / name) for name in tables},
    )
    if not require_repo:
        save(ROOT / "audit" / (stage + ".json"), result)
    print(
        "PASS",
        stage,
        "repo references:",
        require_repo,
        "max absolute discrepancy:",
        max(gaps.values()),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--drive-only",
        action="store_true",
        help="independent check before copying numerical paper tables to Git",
    )
    args = parser.parse_args()
    with run("check_all"):
        audit(True, not args.drive_only)
