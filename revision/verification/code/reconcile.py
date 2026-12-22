"""Independent arithmetic from archived score CSVs. No model code, predictions or network calls."""

from collections import defaultdict, Counter
from decimal import Decimal as D, localcontext
from pathlib import Path
from statistics import median
import csv, json, sys, zipfile
from check_sealed import need, read_checked, csvdata, AUDIT, SPLIT, PRIMARY, run

HIST = "7ef5c9a89c49927404522bf6099b5bc8dea6ef2bbef32e2fc97b220d3fb25585"
NATIVE = set(
    "Hold Mean12 W1 W2 M9_L1 Long Equal Mix4 VAR DVAR M M0 P P0 M9 P9 P9_L1 P9_log M_raw501".split()
)
COARSE = set("Hold Mean12 Equal W1 W2 M9_L1 P9_L1 M9 P9".split())
TOL = D("1e-9")


def avg(xs):
    a = list(xs)
    return sum(a, D(0)) / len(a)


def audit(root, out):
    sealed = root / "sealed"
    saved = sealed / "tables/final"
    references = root / "results"
    receipt = json.loads(read_checked(sealed / "audit/final.json", AUDIT))
    roles = json.loads(read_checked(sealed / "manifests/split.json", SPLIT))
    need(
        receipt["status"] == "verified"
        and receipt["split"] == SPLIT
        and receipt["tables"]["primary.csv"] == PRIMARY,
        "unrecognized receipt",
    )
    need(
        not roles["public"]["usable"] and not any(roles["leaks"].values()),
        "unexpected split",
    )
    original = csvdata(
        read_checked(saved / "entry_scores.csv", receipt["tables"]["entry_scores.csv"])
    )
    history = csvdata(read_checked(root / "historical/ns_by_entry.csv", HIST))
    need(len(original) == 17388, "missing scores")
    run(sealed, out / "primary_copy.zip")
    with zipfile.ZipFile(out / "primary_copy.zip") as z:
        for name in [
            "posthoc.json",
            "locked30.csv",
            "components21.csv",
            "tables/roles.csv",
        ]:
            (out / Path(name).name).write_bytes(z.read(name))
    gr = csvdata((out / "components21.csv").read_bytes())
    primary = csvdata((out / "locked30.csv").read_bytes())
    group_stats = dict(
        size_counts=dict(Counter(int(v["n"]) for v in gr)),
        positive=sum(D(v["component_mean_pct"]) > 0 for v in gr),
        tied=sum(not D(v["component_mean_pct"]) for v in gr),
        negative=sum(D(v["component_mean_pct"]) < 0 for v in gr),
        groups=len(gr),
    )
    names = {"Mix_L1": "W1", "Mix": "W2", "A": "Mean12"}
    by = defaultdict(dict)
    used = set()
    types = Counter()

    def add(panel, h, s, identifier, fold, model, mae):
        m = D(mae)
        key = (panel, int(h), int(s))
        idx = (identifier, int(fold), model)
        need(m.is_finite() and m > 0 and idx not in by[key], "invalid or duplicate MAE")
        by[key][idx] = m
        types[panel] += 1

    for v in original:
        p = v["panel"]
        coarse = p in ("matched", "external")
        s = int(v["stride"])
        q = int(v["fold"])
        need(
            p in ("matched", "external", "open", "locked") and q in range(4),
            "unknown panel/fit",
        )
        if p != "external":
            need(
                v["id"] in roles["bins"][("open" if p == "matched" else p) + str(q)],
                "role mismatch",
            )
        need(
            int(v["replicas"]) == (5 if p == "external" else 3)
            and int(v["origins"]) == (71 if coarse else (9000 if s == 1 else 9)),
            "exposure",
        )
        m2 = D(v["mse_A2"])
        need(m2.is_finite() and m2 > 0, "invalid stored second moment")
        add(p, v["ps"], s, v["id"], q, v["model"], v["mae_A"])
    for v in history:
        m = names.get(v["model"], v["model"])
        if v["regime"] == "transfer" and m in NATIVE:
            add("legacy32", v["ps"], 1, v["id"], v["group"], m, v["mae"])
    panels = {"legacy32": 32, "locked": 30, "open": 24, "matched": 24, "external": 150}
    grids = {
        (p, h, s)
        for p in panels
        for h in ([1000, 5000] if p in ("matched", "external") else [100, 1000, 5000])
        for s in ([1, 1001] if p in ("locked", "open") else [1])
    }
    need(set(by) == grids, "incomplete grids")
    ext = None
    old = None
    for (p, h, s), data in by.items():
        ids = {i for i, q, m in data}
        pairs = {(i, q) for i, q, m in data}
        models = COARSE if p in ("matched", "external") else NATIVE
        need(
            len(ids) == panels[p]
            and len(pairs) == len(ids) * (4 if p == "external" else 1),
            "unexpected panel count",
        )
        need(
            set(data) == {(i, q, m) for i, q in pairs for m in models},
            "incomplete comparison",
        )
        if p == "external":
            if ext is None:
                ext = pairs
            need(pairs == ext, "external ID mismatch")
        if p == "legacy32":
            if old is None:
                old = pairs
            need(pairs == old, "legacy ID mismatch")
    checks = []
    counts = {}
    maxima = {}
    panels_checked = Counter()
    seen = set()
    for file in ["native.csv", "sparse.csv", "matched_grid.csv", "primary.csv"]:
        ref = (saved if file == "primary.csv" else references) / file
        rows = csvdata(read_checked(ref, receipt["tables"][file]))
        need(len(rows) == receipt["counts"][file], file)
        counts[file] = len(rows)
        maxima[file] = 0.0
        idxs = set()
        for v in rows:
            p = v["panel"]
            h = int(v["ps"])
            s = int(v["stride"])
            m = v["model"]
            b = v["reference"]
            idx = (p, h, s, m, b)
            need(idx not in idxs, "repeated contrast")
            idxs.add(idx)
            main = idx == ("locked", 1000, 1, "M9_L1", "W1")
            need(v["analysis"] == ("primary" if main else "exploratory"), "label")
            if file == "primary.csv":
                need(main, "duplicate not primary")
            else:
                need(idx not in seen, "duplicate cross-table")
                seen.add(idx)
                panels_checked[p] += 1
            data = by[p, h, s]
            case = defaultdict(list)
            grp = defaultdict(list)

            def gain(a, b):
                if p == "legacy32" and abs(a - b) < D("1e-10"):
                    return D(0)
                return (b - a) * 100 / b

            for i, q, arm in data:
                if arm != m:
                    continue
                a0 = data[i, q, m]
                b0 = data[i, q, b]
                used.add(((p, h, s), (i, q, m)))
                used.add(((p, h, s), (i, q, b)))
                case[i].append((a0, b0))
                grp[q].append(gain(a0, b0))
            ma = [avg(a for a, c in pairs) for pairs in case.values()]
            mb = [avg(c for a, c in pairs) for pairs in case.values()]
            g = [gain(a, c) for a, c in zip(ma, mb)]
            gq = [avg(grp[q]) for q in range(4)]
            for col, val in dict(
                n=len(g), wins=sum(x > 0 for x in g), ties=sum(x == 0 for x in g)
            ).items():
                need(int(v[col]) == val, str((idx, col, val, v[col])))
            numeric = dict(
                mae_A=avg(ma),
                reference_mae_A=avg(mb),
                mean_gain_pct=avg(g),
                median_gain_pct=median(g),
                fold_min_pct=min(gq),
                fold_max_pct=max(gq),
                **{f"fold{j}": a for j, a in enumerate(gq)},
            )
            diffs = {col: abs(val - D(v[col])) for col, val in numeric.items()}
            worst = max(diffs, key=diffs.get)
            d = diffs[worst]
            need(d <= TOL, "aggregation discrepancy " + str((idx, worst, d)))
            maxima[file] = max(maxima[file], float(d))
            checks.append(
                dict(
                    table=file,
                    panel=p,
                    model=m,
                    reference=b,
                    ps=h,
                    stride=s,
                    n=len(g),
                    wins=sum(x > 0 for x in g),
                    ties=sum(x == 0 for x in g),
                    mean_gain_pct=float(avg(g)),
                    largest_delta_field=worst,
                    max_abs_delta=float(d),
                )
            )
            if main:
                need({v["chain"] for v in primary} == set(case), "locked30")
                for row in primary:
                    need(
                        abs(gain(*case[row["chain"]][0]) - D(row["gain_pct"]))
                        < D("1e-10"),
                        "per-chain delta",
                    )
    need(len(used) == sum(map(len, by.values())), "unused score")
    info = dict(
        verified=True,
        source_scores=dict(types),
        v2_score_rows=len(original),
        legacy_rows=types["legacy32"],
        distinct_summary_rows=len(seen),
        by_panel=dict(panels_checked),
        table_rows=counts,
        extra_primary_duplicate=1,
        max_abs_delta=maxima,
        absolute_tolerance=float(TOL),
        components=group_stats,
        method="40-digit decimal reconstruction of MAE contrasts. Counts exact. No source forecast recomputation; MSE checked only for validity. Legacy tie tolerance 1e-10 A. External MAEs averaged over four fits within domain before calculating gains.",
    )
    with (out / "contrasts.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(checks[0]))
        w.writeheader()
        w.writerows(checks)
    (out / "tables_check.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    print("SCORES_OK", json.dumps(info))


if __name__ == "__main__":
    path, dest = map(Path, sys.argv[1:])
    dest.mkdir(exist_ok=False)
    with localcontext() as ctx:
        ctx.prec = 40
        audit(path, dest)
