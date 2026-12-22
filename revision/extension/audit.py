"""Independent, read-only audit of the paired-observable calculations on Colab.
Uses reduced signals and selected parameters, not a retraining or a fresh XTC decode.
"""

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

R = Path("obs96")


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cuda(a):
    return torch.tensor(a, dtype=torch.float64, device="cuda")


def weights(f):
    with np.load(f, allow_pickle=False) as ar:
        return {n: cuda(ar[n]) for n in ar.files}


def arrays(ids, o):
    v = []
    for k in ids:
        f = R / "signals" / (k + ".npz")
        assert sha(f) == read(R / (k + ".json"))["signal_sha"]
        with np.load(f, allow_pickle=False) as a:
            v.append(a[o])
    d = cuda(np.stack(v)) * (10 if o == "Q" else 1)
    assert d.shape[1:3] == (3, 999)
    # independent direct slicing; do not use cumulative sums or the training feature builder
    hist = d.unfold(2, 51, 1)[:, :, :899]
    w = torch.stack(
        [hist[..., -n:].mean(-1) for n in (1, 2, 3, 5, 7, 12, 17, 26, 51)], -2
    )
    t = torch.stack([d[:, :, 51:950], d[:, :, 60:959], d[:, :, 100:999]], -2)
    return w, t


def deviations(x):
    return (x[..., 1:, :] - x[..., :1, :]).flip(-2)


def mlp(z, b, name):
    z = F.pad(z.flatten(-2), (4 * z.shape[-1], 0))
    out = []
    for seed in (0, 1, 2):
        a = z
        for i in (0, 2, 4):
            a = F.linear(
                a, b[name + str(i) + ".weight"][seed], b[name + str(i) + ".bias"][seed]
            )
            a = F.silu(a) if i != 4 else a
        out.append(a)
    return torch.stack(out).mean(0)


def main():
    assert __debug__ and torch.cuda.is_available()
    cfg = read(R / "settings.json")
    col = read(R / "collection.json")
    prev = read(R / "sampling.json")["prior_atlas"]
    assert (
        sha(Path("experiment.py")) == cfg["code"]
        and sha(Path("collect.py")) == col["code"]
    )
    assert sha(R / "collection.json") == cfg["collection"] and len(set(prev)) == 182
    selected = rows(R / "split.csv")
    ids = [r["id"] for r in selected]
    assert ids == col["accepted"] and not set(ids) & set(prev)
    assert (
        len(set(r["CATH"] for r in selected))
        == len(ids)
        == len(set(k[:4].lower() for k in ids))
    )
    accessions = [u for r in selected for u in r["UniProt"].split(";")]
    assert len(set(accessions)) == len(accessions)
    aa = [
        r
        for r in rows(R / "sequence_checks.csv")
        if r["id"] in ids and 5 * int(r["paired"]) >= 4 * int(r["longer"])
    ]
    assert all(10 * int(r["identical"]) < 3 * int(r["paired"]) for r in aa)
    q0 = []
    dist = []
    frames = Counter()
    orig = []
    for k in ids:
        info = read(R / (k + ".json"))
        q0.append(info["reference_contacts"])
        dist += [z[2] for z in info["pairs_zero_based_A"]]
        for meta in info["replicas"]:
            frames[meta["frames"]] += 1
            assert 2.4 < meta["ca_min"] < meta["ca_max"] < 5
        with np.load(R / "signals" / (k + ".npz"), allow_pickle=False) as a:
            q = a["Q"] * q0[-1]
            assert np.max(abs(q - np.rint(q))) < 1e-10
            for channel in "CPQ":
                z = a[channel]
                assert z.shape[:2] == (3, 999) and np.isfinite(z).all()
                assert all(not np.array_equal(z[i], z[(i + 1) % 3]) for i in range(3))
                a0 = z[:, :-10, :]
                a1 = z[:, 10:, :]
                u = a0 - a0.mean(1, keepdims=True)
                v = a1 - a1.mean(1, keepdims=True)
                rho = (u * v).sum(1) / np.sqrt((u * u).sum(1) * (v * v).sum(1))
                orig.append(
                    dict(
                        id=k,
                        obs=channel,
                        sd=z.std(1).mean(),
                        lag_1ns=rho.mean(),
                        ncontacts=q0[-1],
                    )
                )
    table = {}
    err = []
    checks = []
    mvals = []
    sgaps = []
    agaps = []
    order = []
    last = ""
    for j in range(3):
        p = R / "experiments" / f"f{j}"
        lock = read(p / "freeze.json")
        end = read(p / "sealed.json")
        assert last < lock["utc"] < end["utc"]
        last = end["utc"]
        assert (
            sha(p / "freeze.json") == end["freeze"]
            and sha(p / "scores.csv") == end["scores"]
            and lock["manifest"] == sha(R / "settings.json")
        )
        assert all(sha(p / f) == s for f, s in lock["files"].items())
        tr, va, te = [read(p / "roles.json")[k] for k in ("train", "val", "test")]
        order += te
        assert len(tr + va + te) == len(ids) and set(tr + va + te) == set(ids)
        assert te == [ids[i] for i in range(len(ids)) if (i - 4 - 2 * j) % 6 < 2]
        assert va == [ids[i] for i in range(len(ids)) if (i - 3 - 2 * j) % 6 == 0]
        if j == 0:
            assert te == [r["id"] for r in selected if r["role"] == "test"]
        for r in rows(p / "scores.csv"):
            key = (r["id"], r["obs"], int(r["ps"]), r["model"], int(r["stride"]))
            assert key not in table and r["id"] in te
            table[key] = np.array([float(r[k]) for k in ("mae", "r1", "r2", "r3")])
        for o in "CPQ":
            b = weights(p / (o + ".npz"))
            choices = read(p / (o + ".json"))
            w, t = arrays(tr, o)
            z = deviations(w).reshape(-1, w.shape[-1])
            scale = 10 if o == "Q" else 1
            assert (z.mean(0) - b["mu"]).abs().max() < 1e-9 and (
                z.std(0, correction=0) - b["sd"]
            ).abs().max() < 1e-9
            assert all(
                b[n].min() >= 0 and abs(b[n].sum(1) - 1).max() < 1e-12
                for n in ("W1", "W2")
            )
            sgaps.extend(i["bound"] for i in choices["W1"])
            agaps.extend(i["gap"] for i in choices["Affine"])
            a = w - w[..., :1, :]
            res = a.transpose(-2, -1) @ b["W1"].T - (t - w[..., :1, :]).transpose(
                -2, -1
            )
            grad = (
                (res / (res.square() + 1e-12).sqrt()).reshape(-1, 3).T
                @ a.transpose(-2, -1).reshape(-1, 9)
                / (res.numel() // 3)
            )
            assert ((grad * b["W1"]).sum(1) - grad.min(1).values + 1e-6).max() < 3e-6
            for group in [va, te]:
                w, t = arrays(group, o)
                base = w[..., 5:6, :]
                dz = deviations(w)
                z = (dz - b["mu"]) / b["sd"]
                preds = {
                    name: mlp(z, b, name).reshape(*base.shape[:3], -1, base.shape[-1])
                    + base
                    for name in ("MLP", "Single")
                }
                if group == va:
                    grid = (w.unsqueeze(-3) - t.unsqueeze(-2)).abs().mean((0, 1, 2, 5))
                    assert torch.equal(grid.argmin(-1), b["sel"].long())
                    for name, u in preds.items():
                        rec = choices[name]
                        assert len(rec["grid"]) == 6 and rec["best"] == min(
                            rec["grid"], key=lambda a: (a["mae"], a["lr"], a["epoch"])
                        )
                        tgt = t if name == "MLP" else t[..., 1:2, :]
                        mvals.append(
                            abs(float((u - tgt).abs().mean()) - rec["best"]["mae"])
                        )
                    continue
                preds.update(
                    Hold=w[..., :1, :],
                    Mean12=base,
                    Equal=w.mean(-2, keepdim=True),
                    Long=w[..., b["sel"].long(), :],
                )
                for name in ("W1", "W2"):
                    preds[name] = b[name] @ w
                preds["Affine"] = base + (
                    dz.flatten(-2) @ b["Affine"][1:] + b["Affine"][0]
                ).reshape_as(t)
                for name, u in preds.items():
                    e = (u - (t if name != "Single" else t[..., 1:2, :])).abs() / scale
                    if name == "MLP" and o == "Q":
                        checks.append(int(((u < 0) | (u > 10)).sum()))
                    for step in [1, 101]:
                        v = e[:, :, ::step].mean((2, 4)).cpu().numpy()
                        for i, k in enumerate(te):
                            for ix, h in enumerate(
                                [1000] if name == "Single" else [100, 1000, 5000]
                            ):
                                ref = table[k, o, h, name, step]
                                obs = v[i, :, ix]
                                err.append(np.max(np.abs(ref - np.r_[obs.mean(), obs])))
    assert (
        len(err) == len(table) == len(ids) * 150
        and len(order) == len(set(order)) == len(ids)
        and max(err) < 1e-8
        and max(mvals) < 1e-5
    )
    e2 = []
    gains = {}
    for r in rows(R / "summary.csv"):
        keys = sorted(
            ids
            if r["panel"] == "rotating"
            else [a["id"] for a in selected if a["role"] == "test"]
        )
        m, base = r["model"], r["ref"]
        o = r["obs"]
        stride = int(r["stride"])
        ps = int(r["ps"])
        x, y = (
            np.array([table[k, o, ps, n, stride][1:].mean() for k in keys])
            for n in [m, base]
        )
        g = 100 * (y - x) / y
        assert (
            int(r["wins"]) == int((g > 0).sum())
            and int(r["ties"]) == int((g == 0).sum())
            and int(r["n"]) == len(x)
        )
        loo = [np.delete(g, k).mean() for k in range(len(g))]
        u = (
            np.random.default_rng(20261222)
            .choice(g, (20000, len(g)), replace=True)
            .mean(1)
        )
        e2.append(
            max(
                abs(float(r[k]) - v)
                for k, v in zip(
                    [
                        "mean",
                        "median",
                        "mae",
                        "ref_mae",
                        "gap",
                        "loo_min",
                        "loo_max",
                        "p025",
                        "p975",
                    ],
                    [
                        g.mean(),
                        np.median(g),
                        x.mean(),
                        y.mean(),
                        y.mean() - x.mean(),
                        min(loo),
                        max(loo),
                        *np.percentile(u, [2.5, 97.5]),
                    ],
                )
            )
        )
        if (m, base) == ("MLP", "W1"):
            gains[r["panel"], o, ps, stride] = g
    for r in rows(R / "differences.csv"):
        lhs, rhs = r["contrast"].split(" minus ")
        a, b = [
            gains[r["panel"], n, int(r["ps"]), int(r["stride"])] for n in [lhs, rhs]
        ]
        assert abs((a - b).mean() - float(r["mean"])) < 1e-9
    assert len(e2) == 564 and max(e2) < 1e-8
    with (R / "descriptors.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=orig[0].keys())
        w.writeheader()
        w.writerows(orig)
    panel = {
        o: float(np.median([i["lag_1ns"] for i in orig if i["obs"] == o]))
        for o in "CPQ"
    }
    report = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        gpu=torch.cuda.get_device_name(),
        chains=len(ids),
        frames_per_archive_member=dict(frames),
        contact_counts=[min(q0), float(np.median(q0)), max(q0)],
        pair_distance_range=[min(dist), max(dist)],
        eligible_sequence_checks=len(aa),
        max_paired_identity=max(int(r["identical"]) / int(r["paired"]) for r in aa),
        max_W1_bound=max(sgaps),
        max_affine_dual_gap=max(agaps),
        lag_1ns_median_by_chain=panel,
        verified_score_rows=len(err),
        max_abs_score_error=max(err),
        validation_ensembles=len(mvals),
        max_abs_validation_error=max(mvals),
        verified_summary_rows=len(e2),
        max_abs_table_error=max(e2),
        MLP_Q_outside_range=sum(checks),
    )
    (R / "independent_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
