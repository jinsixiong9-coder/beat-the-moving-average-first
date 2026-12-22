"""Publication graphics from saved rows (and, for Fig. 3B, two saved coefficient vectors).
Run from the unpacked archive: python figures.py [output-directory]. No refitting.
Dependencies: numpy, reportlab. Arial or Liberation Sans preferred; fallback Vera.
"""

from pathlib import Path
import csv, sys
import numpy as np
import reportlab
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
OUT.mkdir(exist_ok=True, parents=True)
for root, pair in [
    ("/System/Library/Fonts/Supplemental", ("Arial.ttf", "Arial Bold.ttf")),
    (
        "/usr/share/fonts/truetype/liberation2",
        ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
    ),
    (Path(reportlab.__file__).parent / "fonts", ("Vera.ttf", "VeraBd.ttf")),
]:
    paths = [Path(root) / s for s in pair]
    if all(x.is_file() for x in paths):
        break
for face, file in zip(("R", "B"), paths):
    fm.registerFont(TTFont(face, str(file)))


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select(data, **q):
    return [r for r in data if all(r[k] == str(v) for k, v in q.items())]


def one(data, **q):
    (r,) = select(data, **q)
    return r


ink = "#142E40"
muted = "#405866"
teal = "#00696A"
rust = "#AB421E"
gray = "#8197A2"
grid = "#D3DFE1"
sky = "#3C6694"
pale = "#F0F6F5"
white = "#FFFFFF"


def page(name, h, title):
    global c, H
    H = h
    c = canvas.Canvas(
        str(OUT / (name + ".pdf")), pagesize=(500, H), invariant=1, initialFontName="R"
    )
    c.setAuthor("Aaron Wu")
    c.setTitle(title)


def text(x, y, t, size=10, color=ink, bold=0, align="l"):
    c.setFont("B" if bold else "R", size)
    c.setFillColor(HexColor(color))
    s = str(t)
    getattr(
        c, {"l": "drawString", "c": "drawCentredString", "r": "drawRightString"}[align]
    )(x, H - y, s)


def line(x1, y1, x2, y2, col=grid, w=0.6):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(w)
    c.line(x1, H - y1, x2, H - y2)


def rect(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, H - y - h, w, h, fill=1, stroke=0)


def dot(x, y, r=3, col=teal, kind="o"):
    c.setLineWidth(1.2)
    c.setFillColor(HexColor(col))
    c.setStrokeColor(HexColor(col))
    if kind in ["o", "open"]:
        if kind == "open":
            c.setFillColor(HexColor(white))
        c.circle(x, H - y, r, stroke=int(kind == "open"), fill=1)
    elif kind == "square":
        c.rect(x - r, H - y - r, 2 * r, 2 * r, stroke=0, fill=1)
    elif kind == "diamond":
        p = c.beginPath()
        p.moveTo(x, H - y + r)
        p.lineTo(x + r, H - y)
        p.lineTo(x, H - y - r)
        p.lineTo(x - r, H - y)
        p.close()
        c.drawPath(p, fill=1, stroke=0)
    elif kind == "cross":
        line(x - r, y - r, x + r, y + r, col, 1.7)
        line(x - r, y + r, x + r, y - r, col, 1.7)


def number(v, d=3):
    return f"{v:+.{d}f}".replace("-", "−")


def tick(v):
    return (f"{v:g}").replace("-", "−")


def axis(x, a, b, vals, labels=True):
    for v in vals:
        line(x(v), a, x(v), b, grid if v else muted, 0.56 if v else 0.95)
        if labels:
            text(x(v), b + 12, tick(v), 9.4, muted, align="c")


def finish():
    c.showPage()
    c.save()


native = rows("v2/results/native.csv")
coarse = rows("v2/results/matched_grid.csv")
page("baseline", 185, "MLP gain by comparator and panel")
text(1, 11, "Mean within-unit MAE reduction (%)", 11.6, ink, 1)
dot(266, 7, 3.2, rust, "square")
text(275, 10.6, "vs W2 (squared)", 9.7, muted)
dot(388, 7, 3.8, teal)
text(397, 10.6, "vs W1 (absolute)", 9.7, muted)
for lx, t in [(0, "Test sample"), (163, "Horizon"), (447, "W2"), (499, "W1")]:
    text(lx, 31, t, 9.7, muted, 1, "r" if lx else "l")
rect(0, 84.5, 500, 22, pale)
x = lambda v: 181 + (v + 0.25) * 151
axis(x, 37, 149, [-0.25, 0, 0.25, 0.5, 0.75, 1, 1.25])
line(0, 36, 500, 36, gray)
line(0, 106.5, 500, 106.5)
for i, (source, panel, label, h) in enumerate(
    [
        (native, "legacy32", "Historical ATLAS (32)", 1000),
        (native, "open", "Open ATLAS (24)", 1000),
        (native, "locked", "Locked ATLAS (30)", 1000),
        (coarse, "external", "mdCATH (150)", 1000),
        (coarse, "external", "mdCATH (150)", 5000),
    ]
):
    y = 48 + i * 23.5
    text(1, y + 3.3, label, 10.1, ink, i == 2)
    text(162, y + 3.3, f"{h // 1000} ns", 10, ink, i == 2, "r")
    a, b = [
        float(
            one(source, panel=panel, model="M9_L1", reference=ref, ps=h)[
                "mean_gain_pct"
            ]
        )
        for ref in ["W2", "W1"]
    ]
    line(x(a), y, x(b), y, gray, 1.65)
    dot(x(a), y, 3.3, rust, "square")
    dot(x(b), y, 3.9, teal)
    text(447, y + 3.4, number(a), 10, rust, i == 2, "r")
    text(499, y + 3.4, number(b), 10, teal, i == 2, "r")
text(181, 179, "Negative: smoother wins", 9.2, muted)
text(408, 179, "Positive: MLP wins", 9.2, muted, 0, "r")
finish()

obs = rows("extension/obs96/paired.csv")
ss = rows("extension/obs96/summary.csv")
page("targets", 201, "Gain distributions by observable at 1 ns")
text(0, 11, "MLP vs W1 at 1 ns (%)", 11.5, ink, 1)
dot(184, 7, 3, teal)
text(192, 10.4, "Original test (12)", 9.7, muted)
dot(310, 7, 2.8, sky, "open")
text(318, 10.4, "Additional out-of-fold tests (25)", 9.7, muted)
x = lambda v: 84 + (v + 1.5) * 75.5
axis(x, 36, 168, [-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5])
text(442, 30, "First 12", 9.7, muted, 1, "r")
text(498, 30, "All 37", 9.7, muted, 1, "r")
line(0, 35, 500, 35, gray)
for i, (key, title) in enumerate(zip("CPQ", ("Centroids", "Pairs", "Contacts"))):
    y = 56 + i * 44.5
    text(0, y + 3, key, 10.2, teal, 1)
    text(16, y + 3, title, 10.1, ink, 1)
    if i < 2:
        line(0, y + 22, 500, y + 22)
    subset = dict(obs=key, stride=1, ps=1000, model="MLP", ref="W1")
    hold = {a["id"] for a in select(obs, **subset, panel="holdout")}
    data = select(obs, **subset, panel="rotating")
    assert len(data) == 37 and len(hold) == 12
    # Pack points vertically without changing any horizontal coordinate.
    xx = []
    for row in sorted(data, key=lambda a: float(a["gain"])):
        X = x(float(row["gain"]))
        Y = next(
            y + step * 5.65
            for step in [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5]
            if all((X - q) ** 2 + (y + step * 5.65 - t) ** 2 > 5.73**2 for q, t in xx)
        )
        xx.append((X, Y))
        holdpt = row["id"] in hold
        dot(
            X,
            Y,
            2.78 if holdpt else 2.27,
            teal if holdpt else sky,
            "o" if holdpt else "open",
        )
    for pos, pa in [(442, "holdout"), (498, "rotating")]:
        r = one(ss, **subset, panel=pa)
        text(
            pos,
            y + 3,
            number(float(r["mean"])),
            10.3,
            teal if pa == "holdout" else ink,
            1,
            "r",
        )
text(84, 196, "Lower MAE for W1", 9.2, muted)
text(386, 196, "Lower MAE for MLP", 9.2, muted, 0, "r")
finish()

infl = rows("extension/influence/summary.csv")
page("influence", 303, "Training-chain deletion and contact-smoother weights")
text(0, 11, "A   Gain after one training-chain deletion (%)", 11.2, ink, 1)
dot(8, 28, 3.2, teal, "diamond")
text(16, 31.2, "Full training set", 9.6, muted)
dot(136, 28, 1.95, sky, "o")
text(144, 31.2, "Omit one other chain", 9.6, muted)
dot(278, 28, 3, rust, "cross")
text(286, 31.2, "Omit 2wqi_D", 9.6, muted)
x = lambda g: 85 + (g + 0.25) * 205
axis(x, 42, 175, [-0.25, 0, 0.25, 0.5, 0.75, 1, 1.25])
text(497, 31, "Positive refits", 9.6, muted, 1, "r")
line(0, 40, 500, 40, gray)
for i, title in enumerate(("Centroids", "Pairs", "Contacts")):
    y = 62 + 45 * i
    data = select(infl, obs="CPQ"[i], reference="W1")
    r = one(data, removed="2wqi_D")
    assert len(data) == 19
    text(0, y + 3.5, title, 10, ink, 1)
    text(
        497,
        y + 3.5,
        str(
            one(rows("extension/influence/ranges.csv"), obs="CPQ"[i], ref="W1")[
                "positive"
            ]
        )
        + " / 19",
        10.2,
        ink,
        1,
        "r",
    )
    cross_y = y + 7 if i == 0 else y
    xx = [
        (x(float(r[q])), center + dy)
        for q, center in [("gain", cross_y), ("original", y)]
        for dy in [-2.1, 0, 2.1]
    ]
    for z in sorted(data, key=lambda a: float(a["gain"])):
        if z["removed"] == "2wqi_D":
            continue
        X = x(float(z["gain"]))
        Y = next(
            y + step * 3.1
            for step in [
                0,
                -1,
                1,
                -2,
                2,
                -3,
                3,
                -4,
                4,
                -5,
                5,
                -6,
                6,
                -7,
                7,
                -8,
                8,
                -9,
                9,
            ]
            if all((X - q) ** 2 + (y + step * 3.1 - t) ** 2 > 3.03**2 for q, t in xx)
        )
        xx.append((X, Y))
        dot(X, Y, 1.42, sky, "o")
    dot(x(float(r["original"])), y, 4.1, teal, "diamond")
    dot(x(float(r["gain"])), cross_y, 3.5, rust, "cross")
    if i < 2:
        line(0, y + 22.5, 500, y + 22.5)
text(0, 209, "B   Contact fraction: W1 mixture weights at 1 ns", 11.2, ink, 1)
for pos, label, col in [(287, "Full fit", teal), (360, "Without 2wqi_D", rust)]:
    rect(pos, 201, 8, 8, col)
    text(pos + 13, 209, label, 9.6, muted)
with np.load(ROOT / "extension/obs96/experiments/f0/Q.npz", allow_pickle=False) as f:
    full = f["W1"][1]
with np.load(ROOT / "extension/influence/Q_2wqi_D.npz", allow_pickle=False) as f:
    reduced = f["W1"]
y = lambda v: 277 - v * 184
for j in range(4):
    yy = y(j / 10)
    line(33, yy, 499, yy, grid if j else gray)
    text(27, yy + 3.3, f"{j / 10:.1f}", 9, muted, 0, "r")
for j, width in enumerate([1, 2, 3, 5, 7, 12, 17, 26, 51]):
    X = 58 + j * 51.7
    for d, k, col in [(-11, full, teal), (1, reduced, rust)]:
        rect(X + d, y(k[j]), 10, 277 - y(k[j]), col)
    text(X, 289, str(width), 9.4, ink, align="c")
text(268, 301, "Window width (frames, including the present)", 9.1, muted, align="c")
finish()
