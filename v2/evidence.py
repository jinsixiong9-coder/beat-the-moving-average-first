"""Fail-closed, read-only checks of sampling, public assignment and fitting evidence.

No network retrieval and no held-out inference. Validation replay accepts only
role_ids(...)[1] from ATLAS. The release binds these checks and their inputs.
"""

import csv
from collections import Counter

import numpy as np

from cohort import rank
from common import CFG, META, REPO, ROOT, digest, encode, ensure, read, sha
from design import (
    NETWORKS,
    SEEDS,
    arms,
    checked_split,
    collect,
    grid,
    inputs,
    panel,
    role_ids,
)
from external import INDEX_SHA, REVISION
from fit import configure, infer, load_net, path, selection, torch


def atlas_evidence():
    sample = read(META / "sampling.json")
    manifest = read(META / "atlas.json")
    atlas = manifest["entries"]
    ensure(
        sample["seed"] == CFG["seed"]
        and manifest["plan"] == sha(META / "sampling.json"),
        "ATLAS plan mismatch",
    )
    with (REPO / "analysis/legacy/panel.csv").open(newline="") as f:
        old = {r["PDB"] for r in csv.DictReader(f)}
    ensure(len(old) == 32 and old.isdisjoint(atlas), "legacy contamination")
    ensure(
        Counter(r["stratum"] for r in atlas.values()) == sample["quotas"],
        "stratum totals changed",
    )
    rejected = manifest["rejections"]
    seen = set()
    for cls, quota in sample["quotas"].items():
        pool = sample["ranked"][cls]
        ensure(
            pool == sorted(pool, key=lambda x: rank("atlas", x["id"])),
            "ATLAS rank changed",
        )
        for item in pool:
            if not quota:
                break
            k = item["id"]
            ensure(k not in seen, "duplicate candidate")
            seen.add(k)
            if k in rejected:
                ensure(k not in atlas, "accepted rejection")
                continue
            row = atlas[k]
            ensure(
                row["sequence_verified"] and all(row[f] == v for f, v in item.items()),
                "chain mismatch",
            )
            ensure(len(row["members"]) == 4, "missing ATLAS source member")
            quota -= 1
        ensure(quota == 0, "quota not filled")
    ensure(seen == set(atlas) | set(rejected), "unreported ATLAS candidate")
    split = checked_split()
    locked = {
        k for name, v in split["bins"].items() if name.startswith("locked") for k in v
    }
    public = split["public"]
    hashes = {}
    for role, expected in public["roles"].items():
        for project, ref in CFG["public"].items():
            p = ROOT / "sources/public" / project / f"atlas_{role}.csv"
            rec = read(p.with_name(p.name + ".source.json"))
            h = sha(p)
            ensure(
                rec["url"]
                == f"https://raw.githubusercontent.com/bjing2016/{project}/{ref}/splits/{p.name}"
                and h == rec["sha256"] == hashes.setdefault(role, h),
                "public source mismatch",
            )
            with p.open(encoding="utf-8-sig", newline="") as f:
                ids = {r["name"].strip() for r in csv.DictReader(f)}
            ensure(
                sorted((set(atlas) - locked) & ids) == expected,
                "published role mismatch",
            )
    ensure(
        public["usable"] == all(public["roles"].values()),
        "published role status changed",
    )
    return dict(
        n=len(atlas),
        components=len(split["components"]),
        locked=len(locked),
        public_hashes=hashes,
        hard_qc=len(rejected),
    )


def external_evidence():
    atlas = panel("atlas")
    plan = read(META / "mdcath_plan.json")
    doc = read(META / "mdcath.json")
    release = read(META / "mdcath_release.json")
    ensure(
        release == dict(repo=CFG["mdcath_repo"], revision=REVISION)
        and plan["index"]["sha256"] == INDEX_SHA,
        "mdCATH distribution changed",
    )
    ensure(
        doc["plan"] == sha(META / "mdcath_plan.json")
        and doc["atlas"] == sha(META / "atlas.json"),
        "mdCATH screen mismatch",
    )
    pool = plan["eligible"]
    accepted = doc["entries"]
    rejected = doc["rejections"]
    ensure(
        pool == sorted(pool, key=lambda x: rank("mdcath", x["id"])),
        "domain order changed",
    )
    n = len(accepted) + len(rejected)
    ensure(
        set(accepted).isdisjoint(rejected)
        and set(accepted) | set(rejected) == {x["id"] for x in pool[:n]},
        "non-prefix domain sampling",
    )
    ensure(
        doc["shortfall"] == CFG["n"] - len(accepted) >= 0
        and (not doc["shortfall"] or n == len(pool)),
        "external shortfall not accounted for",
    )
    pdbs = {k[:4].lower() for k in atlas}
    known = {v for row in atlas.values() for v in row["topologies"]}
    hits = set()
    match_hashes = {}
    for path0 in sorted((META / "mdcath_matches").glob("*.json")):
        data = read(path0)
        match_hashes[path0.name] = sha(path0)
        hits.update(hit[0] for hit in data["forward"]["hits"])
        hits.update(hit[1] for hit in data["reverse"]["hits"])
    ensure(
        match_hashes
        and hits == {k for k, v in rejected.items() if v == "MMseqs2 overlap"},
        "external MMseqs2 audit",
    )
    for item in pool[:n]:
        k = item["id"]
        if k not in accepted:
            continue
        r = accepted[k]
        ensure(
            k[:4].lower() not in pdbs and k not in hits,
            "external PDB or sequence overlap",
        )
        ensure(
            r["frames"] == item["frames"]
            and len(r["frames"]) == 5
            and min(r["frames"]) >= 101
            and len(r["sequence"]) == r["length"] >= CFG["minimum_residues"],
            "external eligibility",
        )
        ensure(
            r["overlap"] == (r["topology"] in known if r["topology"] else None),
            "topology audit",
        )
    return dict(
        n=len(accepted),
        screened=n,
        sequence_exclusions=len(hits),
        searches=digest(encode(match_hashes)),
    )


def validation_replay():
    """Read existing checkpoints; never refit, update selection or use test histories."""
    configure()
    counts = Counter()
    gap = 0.0
    for scheme in ("strict", "public", "coarse"):
        if scheme == "public" and not checked_split()["public"]["usable"]:
            continue
        widths, lags = grid(scheme)
        for q in range(1 if scheme == "public" else 4):
            tr, va, te = map(set, role_ids(scheme, q))
            ensure(
                tr and va and te and not (tr & va or tr & te or va & te),
                "overlap in validation replay",
            )
            data = collect(scheme, q, "val", "M_raw501" in arms(scheme))
            for arm in arms(scheme):
                doc = selection(scheme, q, arm, True)
                folder = path(scheme, q, arm)
                if arm == "Long":
                    err = [
                        np.abs(
                            data["y"]
                            - data["level"][:, None]
                            - data["s"][:, None, :, j]
                        ).mean((0, 2))
                        for j in range(len(widths))
                    ]
                    np.testing.assert_allclose(
                        doc["validation"], err, rtol=0, atol=1e-10
                    )
                    best = np.argmin(err, axis=0)
                    with np.load(folder / "parameters.npz", allow_pickle=False) as z:
                        np.testing.assert_array_equal(z["idx"], best)
                    ensure(
                        doc["widths"] == [widths[j] for j in best],
                        "single window selected without validation",
                    )
                    counts["long_horizons"] += len(lags)
                if arm in ("W1", "W2", "Mix4"):
                    with np.load(folder / "parameters.npz", allow_pickle=False) as z:
                        w = z["weights"]
                    ensure(
                        w.shape == (4 if arm == "Mix4" else 9, len(lags))
                        and np.isfinite(w).all()
                        and w.min() >= 0
                        and np.max(np.abs(w.sum(0) - 1)) < 1e-10,
                        "invalid simplex",
                    )
                    ensure(
                        len(doc["certificates"]) == len(lags)
                        and all(
                            0 <= c["training_bound"] < (3e-6 if arm == "W1" else 5e-6)
                            for c in doc["certificates"]
                        ),
                        "invalid optimizer bound",
                    )
                    np.testing.assert_array_equal(w.T, doc["weights"])
                    counts["simplex_horizons"] += len(lags)
                if arm not in NETWORKS:
                    continue
                with np.load(folder / "parameters.npz", allow_pickle=False) as p:
                    x = torch.as_tensor(
                        inputs(data, arm, (p["mu"], p["sd"]))[0], device="cuda"
                    )
                for cell in doc["grid"]:
                    hats = []
                    for s in SEEDS:
                        part = f"rate{cell['lr']:g}/seed{s}/epoch{cell['epoch']}.pt"
                        ensure(
                            part == cell["files"][str(s)] and part in doc["files"],
                            "validation checkpoint binding",
                        )
                        hats.append(infer(load_net(folder / part, arm, s, scheme), x))
                        counts["seed_checkpoints"] += 1
                    residual = data["y"] - data["base"][:, None] - sum(hats) / len(hats)
                    actual = np.abs(residual).mean((0, 2))
                    diff = float(np.max(np.abs(actual - cell["horizons"])))
                    ensure(
                        diff <= 1e-6 and abs(actual.mean() - cell["mae"]) <= 1e-6,
                        "validation score discrepancy",
                    )
                    gap = max(gap, diff)
                    counts["validation_settings"] += 1
                del x
                counts["network_selections"] += 1
            del data
            print("Validation evidence checked", scheme, q, flush=True)
    return dict(counts=counts, max_validation_error_A=gap)
