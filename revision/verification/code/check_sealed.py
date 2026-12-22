"""Optional post hoc component sensitivity for the ORIGINAL, sealed v2 files in Colab.
Read-only for the source: no authentication, fetching, modeling, predictions or updates.
All inputs are pinned by the v2 decision log and the v2 paper CSV, not by file names alone.
Writes a NEW private result ZIP only after all checks. Run explicitly by the archive owner.
"""

import csv, hashlib, io, json, math, statistics, zipfile
from pathlib import Path

AUDIT = "26e148aeeb1f05fdab3d79ba8393aec62906b3537d2bc8805cefa1013672097c"
SPLIT = "075af83acec7cb2e56d083f4d086b7c44c3a65abd75743b960a9526460f96854"
PRIMARY = "6cc68619af2cd79d4926738f1d17bd68952adc2110494daa661d7e4a0c63ee1a"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def read_checked(p, digest):
    b = p.read_bytes()
    need(hashlib.sha256(b).hexdigest() == digest, "Receipt mismatch: " + p.name)
    return b


def csvdata(b):
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))


def textrows(rows):
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def analyze(split, allrows, primary):
    from statistics import fmean

    b = split["bins"]
    expected = {
        f"{key}{j}": n
        for key, size in [
            ("dev", [24] * 4),
            ("open", [6] * 4),
            ("locked", [8, 8, 7, 7]),
        ]
        for j, n in enumerate(size)
    }
    need({key: len(members) for key, members in b.items()} == expected, "Bin inventory")
    members = [key for values in b.values() for key in values]
    compkeys = [key for group in split["components"] for key in group]
    need(
        len(members) == len(set(members)) == 150
        and sorted(members) == sorted(compkeys),
        "Chain partition",
    )
    assignment = {k: key for key, values in b.items() for k in values}
    need(
        len(split["components"]) == 106
        and all(len({assignment[k] for k in g}) == 1 for g in split["components"]),
        "Component inventory or separation",
    )
    fold = {k: j for j in range(4) for k in b["locked" + str(j)]}
    need(
        len(fold) == 30 and [len(b[f"locked{i}"]) for i in range(4)] == [8, 8, 7, 7],
        "Locked bins do not match",
    )
    components = [sorted(c) for c in split["components"] if set(c) & set(fold)]
    need(
        len(components) == 21
        and sorted(k for g in components for k in g) == sorted(fold),
        "Expected 21 whole components",
    )
    need(all(len({fold[k] for k in g}) == 1 for g in components), "Split component")
    need(
        [sum(fold[g[0]] == j for g in components) for j in range(4)] == [3, 6, 6, 6],
        "Components per locked bin",
    )
    names = {k: f"G{j:02d}" for j, g in enumerate(components, 1) for k in g}
    vals = {}
    for r in allrows:
        if not (
            r["panel"] == "locked"
            and r["ps"] == "1000"
            and r["stride"] == "1"
            and r["model"] in ("M9_L1", "W1")
        ):
            continue
        k = r["id"]
        key = (k, r["model"])
        v = float(r["mae_A"])
        need(
            k in fold
            and key not in vals
            and int(r["fold"]) == fold[k]
            and r["replicas"] == "3"
            and r["origins"] == "9000",
            "Key or exposure mismatch",
        )
        need(math.isfinite(v) and v > 0, "Invalid MAE")
        vals[key] = v
    need(len(vals) == 60, "Expected 60 source MAEs")
    data = []
    for k in sorted(fold):
        a = vals[k, "M9_L1"]
        w = vals[k, "W1"]
        data.append(
            dict(
                chain=k,
                fold=fold[k],
                component=names[k],
                mae_A=a,
                w1_A=w,
                gain_pct=100 * (1 - a / w),
            )
        )
    g = [r["gain_pct"] for r in data]
    measures = dict(
        mae_A=fmean(r["mae_A"] for r in data),
        reference_mae_A=fmean(r["w1_A"] for r in data),
        mean_gain_pct=fmean(g),
        median_gain_pct=statistics.median(g),
        wins=sum(v > 0 for v in g),
        ties=sum(v == 0 for v in g),
        n=len(g),
    )
    for j in range(4):
        measures[f"fold{j}"] = fmean(r["gain_pct"] for r in data if r["fold"] == j)
    foldvals = [measures[f"fold{j}"] for j in range(4)]
    measures.update(fold_min_pct=min(foldvals), fold_max_pct=max(foldvals))
    for k, v in measures.items():
        need(abs(float(primary[k]) - v) < 1e-9, "Failed primary audit: " + k)
    groupstats = []
    for label in sorted(set(names.values())):
        own = [r["gain_pct"] for r in data if r["component"] == label]
        rest = [r["gain_pct"] for r in data if r["component"] != label]
        groupstats.append(
            dict(
                component=label,
                n=len(own),
                component_mean_pct=fmean(own),
                remaining_chain_mean_pct=fmean(rest),
            )
        )
    residual = [r["remaining_chain_mean_pct"] for r in groupstats]
    result = {
        "design": "Exploratory, after the locked summary. No refitting, no population interval. The original 30-chain estimate remains primary.",
        "primary_recheck": measures,
        "components": len(components),
        "equal_component_mean_pct": fmean(r["component_mean_pct"] for r in groupstats),
        "range_after_deleting_each_component_pct": [min(residual), max(residual)],
        "source_sha256": dict(audit=AUDIT, split=SPLIT, primary=PRIMARY),
    }
    return data, groupstats, result


def run(folder, output):
    folder = Path(folder).resolve(strict=True)
    out = Path(output).resolve()
    need(
        not out.is_relative_to(folder) and not out.exists(),
        "Select a new output file OUTSIDE the source archive",
    )
    receipt = json.loads(read_checked(folder / "audit/final.json", AUDIT))
    need(receipt["status"] == "verified", "Audit status")
    need(
        receipt["split"] == SPLIT
        and receipt["tables"]["primary.csv"] == PRIMARY
        and receipt["counts"]["entry_scores.csv"] == 17388,
        "Receipt cross-check",
    )
    split = json.loads(read_checked(folder / "manifests/split.json", SPLIT))
    scores = read_checked(
        folder / "tables/final/entry_scores.csv", receipt["tables"]["entry_scores.csv"]
    )
    raw = read_checked(folder / "tables/final/primary.csv", PRIMARY)
    (ref,) = csvdata(raw)
    need(
        ref["panel"] == "locked"
        and ref["ps"] == "1000"
        and ref["stride"] == "1"
        and ref["analysis"] == "primary"
        and ref["model"] == "M9_L1"
        and ref["reference"] == "W1",
        "Wrong reference",
    )
    rows = csvdata(scores)
    need(len(rows) == 17388, "Wrong entry score count")
    data, stats, result = analyze(split, rows, ref)
    result["source_sha256"]["entry_scores"] = receipt["tables"]["entry_scores.csv"]
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("locked30.csv", textrows(data))
        z.writestr("components21.csv", textrows(stats))
        z.writestr("posthoc.json", json.dumps(result, indent=2, allow_nan=False))
        z.writestr("tables/entry_scores.csv", scores)
        z.writestr("tables/primary.csv", raw)
        z.writestr(
            "tables/roles.csv",
            textrows(
                [
                    dict(id=k, bin=name, component="A%03d" % i)
                    for i, comp in enumerate(split["components"], 1)
                    for k in comp
                    for name, bin_ids in split["bins"].items()
                    if k in bin_ids
                ]
            ),
        )
        z.writestr(
            "README.txt",
            "PRIVATE working copy. Only component IDs local to this export. Gxx indexes the 21 locked components, Axxx all 106. Map by chain ID. The original primary contrast is unchanged. No raw trajectories or model inference. Retain ATLAS (Vander Meersche et al., 10.1093/nar/gkad1084, CC BY-NC 4.0) and mdCATH (Mirarchi et al., 10.1038/s41597-024-04140-z, CC BY 4.0) attribution for derived scores; see the research package for license links, transformations and sources. Review before any release.\n",
        )
    with zipfile.ZipFile(out) as z:
        need(z.testzip() is None, "Output verification failed")
    print(json.dumps(result, indent=2))
    print("Private export:", out.name)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.source, a.output)
