"""Typeset the manuscript's main data tables directly from archived CSV fields.
No inference, refitting or re-estimation. Python 3.10+ standard library.
"""

import csv, sys
from pathlib import Path

root = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "tables"
out.mkdir(exist_ok=True, parents=True)


def read(n):
    with (root / n).open(encoding="utf-8") as fd:
        return list(csv.DictReader(fd))


def pick(tab, **qs):
    (rr,) = [r for r in tab if all(r[k] == str(v) for k, v in qs.items())]
    return rr


def cell(v, d=3):
    return f"${float(v):+.{d}f}$"


def mae(v):
    return f"{float(v):.6f}"


def line(*a):
    return " & ".join(map(str, a)) + r"\\"


def write(name, lines):
    (out / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


nat, coarse, sparse = [
    read("v2/results/" + x + ".csv") for x in ["native", "matched_grid", "sparse"]
]
s = read("extension/obs96/summary.csv")
inf = read("extension/influence/ranges.csv")
diff = read("extension/obs96/differences.csv")


def v2(t, p, h, m="M9_L1", b="W1"):
    return pick(t, panel=p, ps=h, model=m, reference=b)


def comparison(t, p, h, b="W1"):
    r = v2(t, p, h, b=b)
    return cell(r["mean_gain_pct"]) + " (" + r["wins"] + ")"


write(
    "native",
    [
        line(label, n, *[comparison(table, p, h) for h in [100, 1000, 5000]])
        for table, p, label, n in [
            (nat, "legacy32", "Historical", 32),
            (nat, "open", "Open", 24),
            (nat, "locked", r"\textbf{Locked}", 30),
            (sparse, "locked", "Locked, sparse", 30),
        ]
    ],
)
write(
    "external",
    [
        line(
            label,
            h // 1000,
            mae(v2(coarse, p, h)["mae_A"]),
            mae(v2(coarse, p, h)["reference_mae_A"]),
            *[comparison(coarse, p, h, b) for b in ["Mean12", "W2", "W1"]],
        )
        for p, label in [("matched", "Open (24)"), ("external", "mdCATH (150)")]
        for h in [1000, 5000]
    ],
)
lines = []
for panel, sample in [("holdout", "Test (12)"), ("rotating", "Rotating (37)")]:
    if panel == "rotating":
        lines.append(r"\midrule")
    for o in "CPQ":

        def get(h=1000, ref="W1", m="MLP", d=1):
            return pick(s, panel=panel, obs=o, ps=h, model=m, ref=ref, stride=d)

        r = get()
        others = [get(ref=a) for a in ["Mean12", "W2", "W1"]]
        lines.append(
            line(
                sample if o == "C" else "",
                o,
                mae(r["mae"]),
                mae(r["ref_mae"]),
                *[cell(k["mean"]) for k in others],
                r["wins"],
            )
        )
write("targets", lines)
lines = []
for o in "CPQ":
    r = pick(s, panel="holdout", obs=o, ps=1000, model="MLP", ref="W1", stride=1)
    for ref in ("W1", "W2"):
        a = pick(inf, obs=o, ref=ref)
        e = pick(s, panel="holdout", obs=o, ps=1000, model="MLP", ref=ref, stride=1)
        lines.append(
            line(
                o if ref == "W1" else "",
                ref,
                cell(a["original"]),
                cell(e["loo_min"]) + " to " + cell(e["loo_max"]),
                cell(a["minimum"]) + " to " + cell(a["maximum"]),
                cell(a["median"]),
                a["positive"] + "/19",
            )
        )
write("influence", lines)
lines = []
for panel, sample in [("holdout", "Test (12)"), ("rotating", "Rotating (37)")]:
    if panel == "rotating":
        lines.append(r"\midrule")
    for o in "CPQ":

        def look(h=1000, m="MLP", d=1):
            return pick(s, panel=panel, obs=o, ps=h, model=m, ref="W1", stride=d)

        lines.append(
            line(
                sample if o == "C" else "",
                o,
                *[
                    cell(r["mean"])
                    for r in [
                        look(100),
                        look(1000),
                        look(5000),
                        look(d=101),
                        look(m="Single"),
                        look(m="Affine"),
                    ]
                ],
            )
        )
write("controls", lines)
lines = []
for i, (m, label) in enumerate(
    [
        ("Hold", "Persistence"),
        ("Mean12", "12-frame mean"),
        ("Long", "Validation-selected width"),
        ("Equal", "Uniform scale mixture"),
        ("Mix4", "Four-scale simplex"),
        ("W2", "Squared-loss simplex"),
        ("W1", "Absolute-loss simplex"),
        ("VAR", "Linear, full"),
        ("DVAR", r"Linear, $\Delta$"),
        ("M", "MLP, full"),
        ("M0", r"MLP, $\Delta$"),
        ("P", "T+, full"),
        ("P0", r"T+, $\Delta$"),
        ("M9", "Nine-scale MLP, squared"),
        ("M9_L1", "Nine-scale MLP, absolute"),
        ("P9", "Nine-scale T+, squared"),
        ("P9_L1", "Nine-scale T+, absolute"),
        ("P9_log", "Log-width T+, squared"),
        ("M_raw501", "Raw-history MLP, squared"),
    ]
):
    if i in [7, 13]:
        lines.append(r"\midrule")
    vals = []
    for t, p, h in [
        (nat, "locked", 100),
        (nat, "locked", 1000),
        (nat, "locked", 5000),
        (coarse, "external", 1000),
        (coarse, "external", 5000),
    ]:
        if t == coarse and not any(z["model"] == m for z in t):
            vals.append("---")
            continue
        r = v2(t, p, h, m, "W1" if m != "W1" else "Mean12")
        v = mae(r["mae_A"])
        vals.append(
            r"\textbf{" + v + "}"
            if p == "locked" and h == 1000 and m in ["W1", "M9_L1"]
            else v
        )
    lines.append(line(label, r"\texttt{" + m.replace("_", r"\_") + "}", *vals))
write("models", lines)
