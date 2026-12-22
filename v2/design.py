"""Data roles, origin grids, and causal representations common to fitting and prediction."""

from functools import lru_cache
from io import BytesIO

import numpy as np

from common import CFG, META, ROOT, ensure, put, read, sha

SEEDS = tuple(CFG["train_seeds"])
CORE = ("Hold", "Mean12", "W1", "W2", "M9_L1")
NATIVE = CORE + (
    "Long",
    "Equal",
    "Mix4",
    "VAR",
    "DVAR",
    "M",
    "M0",
    "P",
    "P0",
    "M9",
    "P9",
    "P9_L1",
    "P9_log",
    "M_raw501",
)
COARSE = ("Hold", "Mean12", "Equal", "W1", "W2", "M9_L1", "P9_L1", "M9", "P9")
FIXED = {"Hold", "Mean12", "Equal"}
CLASSIC = FIXED | {"Long", "Mix4", "VAR", "DVAR", "W1", "W2"}
NETWORKS = set(NATIVE) - CLASSIC


def mode(scheme):
    ensure(scheme in ("strict", "public", "coarse"), "undefined scheme")
    return "coarse" if scheme == "coarse" else "native"


def arms(scheme):
    return COARSE if mode(scheme) == "coarse" else NATIVE


def grid(scheme):
    reg = CFG[mode(scheme)]
    widths = reg["widths"] if "widths" in reg else [x + 1 for x in reg["spans_ns"]]
    return widths, np.array(reg["ps"]) // reg["step_ps"]


def role_ids(scheme, q):
    split = checked_split()
    bins = split["bins"]
    if scheme == "public":
        ensure(q == 0 and split["public"]["usable"], "no usable public split")
        return tuple(split["public"]["roles"][r] for r in ["train", "val", "test"])
    ensure(q in range(4) and scheme in ("strict", "coarse"), "bad fold")
    return (
        sorted(k for i in range(4) if i != q for k in bins["dev" + str(i)]),
        bins["dev" + str(q)],
        bins["open" + str(q)],
    )


@lru_cache(None)
def checked_split():
    from splits import audit, strict_split

    split = read(META / "split.json")
    for name, h in split["inputs"].items():
        ensure(sha(META / name) == h, "split source changed: " + name)
    entries = panel("atlas")
    match = read(META / "mmseqs.json")
    rebuilt = strict_split(entries, match)
    ensure(all(split[k] == v for k, v in rebuilt.items()), "partition mismatch")
    locked = {
        k
        for name, ids in split["bins"].items()
        if name.startswith("locked")
        for k in ids
    }
    public = split["public"]["roles"]
    ensure(
        locked.isdisjoint(set().union(*public.values())), "public lock contamination"
    )
    ensure(
        audit(entries, match, public) == split["public"]["leaks"],
        "public split audit mismatch",
    )
    ensure(len(entries) == 150, "unexpected panel size")
    return split


@lru_cache(None)
def panel(db):
    return read(META / f"{db}.json")["entries"]


@lru_cache(192)
def signal(db, k):
    p = ROOT / "signals" / db / (k + ".npy")
    ensure(sha(p) == panel(db)[k]["signal"], "invalid signal " + k)
    d = np.load(p, allow_pickle=False)
    d.setflags(write=False)
    return d


def distances(scheme, db, k):
    d = signal(db, k)
    if db == "mdcath":
        ensure(scheme == "coarse", "external data on native grid")
        return d
    return d[:, 99::100] if scheme == "coarse" else d


def origins(scheme, n, fit=False):
    widths, h = grid(scheme)
    t = np.arange(
        max(widths) - 1, n - int(max(h)), CFG[mode(scheme)]["stride"] if fit else 1
    )
    expected = 71 if scheme == "coarse" else (900 if fit else 9000)
    ensure(len(t) == expected, "unexpected grid")
    return t


def examples(d, scheme, fit=False, raw=False):
    widths, h = grid(scheme)
    t = origins(scheme, d.shape[1], fit)
    level = d[:, t]
    y = d[:, t[:, None] + h]
    history = d[:, t[:, None] + np.arange(-11, 1)].copy()
    history[:, :, :11] -= level[:, :, None]
    cs = np.pad(d.cumsum(axis=1), ((0, 0), (1, 0), (0, 0)))
    s = np.stack(
        [(cs[:, t + 1] - cs[:, t + 1 - w]) / w - level for w in widths], axis=-1
    )
    s[:, :, :, 0] = 0
    ensure(
        np.max(np.abs(s[:, :, :, widths.index(12)] - history[:, :, :11].sum(2) / 12))
        < 1e-8,
        "offset mismatch",
    )

    def flat(x):
        return x.reshape(-1, *x.shape[2:])

    out = dict(
        x=flat(history),
        s=flat(s),
        y=flat(y),
        level=flat(level),
        base=flat(level + s[:, :, :, widths.index(12)]),
    )
    if raw:
        ensure(scheme != "coarse", "raw not specified on this grid")
        view = np.lib.stride_tricks.sliding_window_view(d, 501, axis=1)
        z = np.empty((len(d), len(t), 500, 3), dtype=np.float32)
        for j in range(len(d)):
            for i in range(0, len(t), 500):
                sl = slice(i, i + 500)
                z[j, sl] = (
                    view[j, t[sl] - 500, :, :500].transpose(0, 2, 1)
                    - level[j, sl, None]
                )
        out["raw"] = flat(z)
    return out


def collect(scheme, q, role, raw=False):
    ensure(role in ("train", "val"), "forbidden fit access")
    ids = role_ids(scheme, q)[int(role == "val")]
    out = {}
    for i, k in enumerate(ids):
        e = examples(distances(scheme, "atlas", k), scheme, True, raw)
        for key, v in e.items():
            if not i:
                out[key] = np.empty((len(ids) * len(v), *v.shape[1:]), dtype=v.dtype)
            out[key][i * len(v) : (i + 1) * len(v)] = v
    return out


def stats(x):
    mean = x.mean((0, 1), dtype=np.float64)
    sd = x.std((0, 1), dtype=np.float64)
    ensure(np.all(sd > 0), "degenerate standardization")
    return mean, sd


def standard(x):
    a, b = stats(x[:, :11])
    c, d = stats(x[:, 11:])
    return np.array([a] * 11 + [c]), np.array([b] * 11 + [d])


def inputs(e, arm, moments=None):
    if arm == "M_raw501":
        z = e["raw"]
        mu, sd = stats(z) if moments is None else moments
        # As in raw501.py, the two standardization operations round to float32.
        x = z.copy()
        x -= mu
        x /= sd
        x = x.reshape(len(z), 1500)
    elif "9" in arm:
        z = e["s"][:, :, 1:][:, :, ::-1].transpose(0, 2, 1)
        mu, sd = stats(z) if moments is None else moments
        x = np.zeros((len(z), 12, 3), dtype=np.float32)
        x[:, 3:11] = (z - mu) / sd
    else:
        mu, sd = standard(e["x"]) if moments is None else moments
        x = ((e["x"] - mu) / sd).astype(np.float32)
        if arm.endswith("0"):
            x[:, 11] = 0
    return x, (mu, sd)


def npz(p, **arrays):
    s = BytesIO()
    np.savez(s, **arrays)
    put(p, s.getvalue())
