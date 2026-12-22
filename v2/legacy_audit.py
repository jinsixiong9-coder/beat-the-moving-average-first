"""Read-only arithmetic/printed-cell verification for the nine immutable old tables.

Historical archives have scores and checkpoints, not saved per-origin forecasts
for every arm. This module audits the saved *scores*. It does not fit, rerun,
rewrite or claim forecast-level reproduction of those historical experiments.
"""

import csv
import itertools
import math
import re
from collections import defaultdict
from functools import lru_cache
from statistics import mean, median

import numpy as np

from common import REPO, ensure, read

T = REPO / "analysis/tables"
L = REPO / "analysis/legacy"
TOL = 1e-6


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def approximately(a, b, where):
    err = abs(float(a) - float(b))
    ensure(math.isfinite(err) and err <= TOL, f"{where}: error {err} > {TOL}")
    return err


@lru_cache(maxsize=1)
def bootstrap():
    return np.random.default_rng(20261221).integers(24, size=(50000, 24))


def pairs(tag, models):
    short = tag == "primary"
    dim = "train" if short else "regime"
    groups = defaultdict(dict)
    for r in rows(T / f"{tag}_by_entry.csv"):
        g = groups[r[dim], r["ps"], r["model"]]
        ensure(r["id"] not in g, f"duplicate {tag} score")
        g[r["id"]] = r
    ref = {}
    max_gap = 0.0
    for p in rows(T / f"{tag}_pairs.csv"):
        a, t, m, b = [p[k] for k in (dim, "ps", "model", "reference")]
        v, w = groups[a, t, m], groups[a, t, b]
        ids = [k for k in models if k in v]
        n = 24 if short else 32
        ensure(
            set(v) == set(w) == set(ids) and len(ids) == n == int(p["n"]), "legacy IDs"
        )
        u, z = ([float(g[k]["mae"]) for k in ids] for g in (v, w))
        ensure(len(z) == n and min(z) > 0, "legacy denominator")
        gain = [
            0.0 if not short and abs(x - y) < 1e-10 else 100 * (1 - x / y)
            for x, y in zip(u, z)
        ]
        agg = dict(
            n=n, gain=mean(gain), median=median(gain), wins=sum(x > 0 for x in gain)
        )
        agg.update(
            {
                "error" if short else "mae": mean(u),
                "base" if short else "ref_mae": mean(z),
            }
        )
        if short:
            agg["lo"], agg["hi"] = np.percentile(
                np.asarray(gain)[bootstrap()].mean(1), [2.5, 97.5]
            )
        else:
            agg.update(ties=sum(x == 0 for x in gain))
            if a == "transfer":
                agg.update(
                    {
                        f"fold{q}": mean(x for x, k in zip(gain, ids) if models[k] == q)
                        for q in range(4)
                    }
                )
        if p["mse"]:
            agg["mse"] = mean(float(v[k]["mse"]) for k in ids)
        else:
            ensure(all(not v[k]["mse"] for k in ids), "partial legacy MSE")
        for field, value in agg.items():
            where = f"{tag} {a}/{t}/{m}/{b}/{field}"
            if field in {"n", "wins", "ties"}:
                ensure(value == int(p[field]), where)
            else:
                max_gap = max(max_gap, approximately(value, p[field], where))
        ref[a, int(t), m, b] = agg
    return ref, groups, max_gap


class Printed:
    def __init__(self):
        self.tex = (REPO / "paper/main.tex").read_text()
        self.cells = {}

    def check(self, table, expected):
        body = self.tex.split(r"\mt{t:" + table + "}", 1)[1].split(
            r"\end{tabular*}", 1
        )[0]
        observed = []
        for line in body.splitlines():
            if "&" not in line:
                continue
            fields = line.split("&")[1:]
            # Numeric data start in the first non-label column. Ignore headers,
            # units, TeX length arguments and all text after the row terminator.
            numeric = fields[int(table == "loss")]
            if not re.match(r"\s*\$?[+\-]?\d", numeric):
                continue
            if line.startswith(("Model &", "Method &", "Horizon &", "Candidate &")):
                continue
            raw = (
                "&".join(fields).split(r"\\", 1)[0].replace(",", "")
                if table == "split"
                else "&".join(fields).split(r"\\", 1)[0]
            )
            found = re.findall(r"[+\-]?\d+(?:\.\d+)?", raw)
            if table == "loss":
                # Drop the 1/2 in reference macros: the first two are labels.
                found = re.findall(
                    r"[+\-]?\d+(?:\.\d+)?", "&".join(fields[1:]).split(r"\\", 1)[0]
                )
            observed.append(found)
        ensure(len(observed) == len(expected), f"printed row count {table}: {observed}")
        for i, (actual, values) in enumerate(zip(observed, expected), 1):
            ensure(
                len(actual) == len(values),
                f"printed column count {table} row {i}: {actual}",
            )
            for token, (v, d) in zip(actual, values):
                want = f"{v:.{d}f}"
                ensure(
                    float(token) == float(want)
                    and (d == 0 or len(token.split(".")[-1]) == d),
                    f"printed {table} row {i}: {token} != {want}",
                )
        self.cells[table] = sum(map(len, expected))


def check_printed():
    tbl = Printed()
    ids = {r["id"]: int(r["fold"]) for r in rows(L / "split.csv")}
    # Match the paper's bootstrap order, not fold order.
    pool = {r["PDB"]: ids[r["PDB"]] for r in rows(L / "panel.csv")}
    s, sg, e0 = pairs("primary", pool)
    a, ag, e1 = pairs("ns", pool)
    hs = [100, 1000, 5000]

    def columns(v, d=5):
        return [(x, d) for x in v]

    def maes(part, h, m, src=ag, field="mae"):
        v = src[str(part), str(h), m]
        return mean(float(r[field]) for r in v.values())

    def sr(m, b, h=100, n=1):
        return s[str(n), h, m, b]

    def nr(reg, m, b, h):
        return a[reg, h, m, b]

    short = []
    for h in (10, 50, 100):
        cur, ma = sr("M", "Hold", h), sr("M", "A", h)
        short.append(
            columns([cur["base"], ma["base"], ma["error"]])
            + columns([cur["gain"], ma["gain"]], 2)
            + columns([ma["wins"], ma["n"]], 0)
        )
    tbl.check("short", short)
    main = []
    for m in ("OLS", "Diff", "M", "M0", "P", "P0"):
        rr = [sr(m, "A", n=n) for n in (1, 2)]
        main.append(
            sum(
                (
                    columns([v["error"]])
                    + columns([v["gain"], v["lo"], v["hi"]], 2)
                    + columns([v["wins"]], 0)
                    for v in rr
                ),
                [],
            )
        )
    tbl.check("main", main)

    sd = rows(L / "split_demo.csv")
    block = rows(T / "blocked_by_fold.csv")
    ensure(len(sd) == 96 and len(block) == 96 * 16, "legacy split cardinality")
    full = read(L / "summary_100ps.json")["all"]
    by_design = {r["design"]: r for r in rows(T / "blocked_summary.csv")}
    sdavg = {
        k: mean(float(v[k]) for v in sd)
        for k in ["target_in_train_history", "Mean12", "random", "past", "other"]
    }
    gaps = [e0, e1] + [
        approximately(v, full["demo_" + k], f"legacy split {k}")
        for k, v in sdavg.items()
    ]
    result = []
    for m in ("random", "past", "other"):
        reuse = 100 * sdavg["target_in_train_history"] if m == "random" else 0
        result.append(
            columns([2489, 2490], 0)
            + [(reuse, 2 if m == "random" else 0)]
            + columns([sdavg[m], sdavg["Mean12"]])
        )
    for name in ("interleaved", "blocked", "purged", "forward"):
        sub = [v for v in block if v["design"] == name]
        doc = by_design[name]
        n = sum(int(v["ntest"]) for v in sub)
        ensure(n == 96 * int(doc["ntest_per_replica"]), "legacy block coverage")
        ensure({v["ntrain"] for v in sub} == {doc["ntrain"]}, "legacy train counts")
        values = {
            k: sum(float(v[k]) * int(v["ntest"]) for v in sub) / n
            for k in ("ols", "mean12")
        }
        values.update(
            {
                k + "_pct": 100 * sum(int(v[k]) for v in sub) / n
                for k in ("target_reused", "any_shared")
            }
        )
        gaps += [
            approximately(v, doc[k], f"legacy {name} {k}") for k, v in values.items()
        ]
        result.append(
            columns([int(doc["ntrain"]), n // 96], 0)
            + [
                (
                    values["target_reused_pct"],
                    2 if name in ("interleaved", "blocked") else 0,
                )
            ]
            + columns([values["ols"], values["mean12"]])
        )
    tbl.check("split", result)

    tbl.check(
        "extended",
        [
            columns(
                maes(reg, h, m)
                for reg, h in itertools.product(("local", "transfer"), hs)
            )
            for m in (
                "A",
                "VAR",
                "DVAR",
                "M",
                "M0",
                "P",
                "P0",
                "Long",
                "Mix",
                "M9",
                "P9",
            )
        ],
    )
    tbl.check(
        "loss",
        [
            sum(
                (
                    [(r["gain"], 2), (r["wins"], 0)]
                    for r in [nr("transfer", m, b, h) for h in hs]
                ),
                [],
            )
            for m, b in [(m, "Mix") for m in ["M9", "P9", "M9_L1", "P9_L1", "Mix_L1"]]
            + [(m, "Mix_L1") for m in ["M9_L1", "P9_L1"]]
        ],
    )
    tbl.check(
        "raw",
        [
            columns(maes("transfer", h, m) for h in hs)
            + columns((nr("transfer", m, "Mix", h)["gain"] for h in hs), 2)
            for m in ("M_raw501", "P9_log", "M9_L1", "P9_L1", "Mix_L1")
        ],
    )
    tbl.check(
        "state",
        [
            columns(maes("local", h, m) for h in hs)
            for m in ("Hold", "OU", "EDMD", "MSM")
        ],
    )
    tbl.check(
        "mse",
        [
            columns(
                maes(n, 100, m, sg, "mse")
                for m in ("A", "OLS", "Diff", "M", "M0", "P", "P0")
            )
            for n in [1, 2]
        ],
    )
    tbl.check(
        "l1",
        [
            columns(maes("local", h, m) for h in hs)
            + columns((nr("local", m, "A", h)["gain"] for h in hs), 2)
            for m in ("M_L1", "M0_L1", "P_L1", "P0_L1")
        ],
    )
    return dict(
        level="archived entry/fold scores, not historical per-origin forecasts",
        tables=tbl.cells,
        max_abs_discrepancy=max(gaps),
    )
