"""Compare a standard reader's exact float32 output to frozen signals on a fresh GPU runtime.
No import of the original extractor, no fitting/scoring, no access to Drive or the network.
"""

import csv, hashlib, json, platform, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import scipy
from scipy.spatial.distance import cdist
import torch

COLLECTION = "5a5375aa0ba3952946635cfdd2489c1435c62a5cf540288e971e4ad8c7147122"
SPLIT = "41bf07115ad33d20bf400b8d0e78d285b4936c69f226c79800a9ac6ac31aba4e"
TOL = 1.0e-9  # angstrom, fixed before comparison on the lattice
QTOL = 1.0e-12  # fraction


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def writecsv(p, rows, head=None):
    with p.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reference(d, meta, expected_n):
    pdb = d["pdb_bytes"].tobytes()
    need(digest(pdb) == meta["pdb_sha"], "PDB hash")
    # Fixed PDB fields retain the original decimal angstrom values (no conversion via float32).
    atoms = [x for x in pdb.splitlines() if x[:6] in (b"ATOM  ", b"HETATM")]
    idx = [j for j, v in enumerate(atoms) if v[12:16].strip() == b"CA"]
    need(
        len(atoms) == int(d["pdb_atoms"])
        and len(idx) == expected_n
        and np.array_equal(idx, d["pdb_indices"]),
        "MDTraj topology or atom order",
    )
    need(len({atoms[j][21:27] for j in idx}) == expected_n, "duplicate residue ID")
    x = np.array(
        [[float(atoms[j][a : a + 8]) for a in range(30, 54, 8)] for j in idx],
        np.float64,
    )
    dist = cdist(x, x)
    n = len(idx)
    candidates = sorted(
        (round(abs(float(dist[i, j]) - 8), 10), i, j)
        for i in range(n)
        for j in range(i + 12, n)
    )
    selected = []
    taken = set()
    for _, i, j in candidates:
        if not {i, j} & taken:
            selected.append((i, j))
            taken |= {i, j}
        if len(selected) == 3:
            break
    refs = [(i, j) for i in range(n) for j in range(i + 6, n) if dist[i, j] <= 8.0]
    need(
        len(selected) == 3 and len(refs) == meta["reference_contacts"] > 0, "P/Q count"
    )
    for (i, j), (a, b, e) in zip(selected, meta["pairs_zero_based_A"], strict=True):
        need((i, j) == (a, b) and abs(dist[i, j] - e) < TOL, "P selection or order")
    # Explicit segment membership matrix rather than array_split + mean.
    q, r = divmod(n, 3)
    labels = np.repeat(np.arange(3), [q + int(j < r) for j in range(3)])
    U = (labels == np.arange(3)[:, None]).astype(float)
    U /= U.sum(1)[:, None]
    return (
        len(atoms),
        torch.tensor(U, device="cuda"),
        torch.tensor(selected, device="cuda").T,
        torch.tensor(refs, device="cuda").T,
    )


def norm(d):
    v = d.square()
    return (v[..., 0] + v[..., 1] + v[..., 2]).sqrt()


def cp(x, U, p):
    v = U @ x
    return [norm(v[:, [0, 1, 0]] - v[:, [1, 2, 2]]), norm(x[:, p[0]] - x[:, p[1]])]


def maxerr(x, y):
    return float(torch.max(torch.abs(x - y)).item())


def check_file(k, r, d, stored, meta, row, ref, events):
    a, U, pairs, contacts = ref
    n = int(row["length"])
    m = contacts.shape[1]
    saved = meta["replicas"][r - 1]
    h = d[f"header{r}"]
    t = d[f"time{r}"]
    st = d[f"step{r}"]
    sha = str(d[f"xtcsha{r}"])
    need(
        sha == saved["xtc_sha"]
        and h.shape == (1001, 4)
        and int(d[f"natom{r}"]) == a
        and np.all(h[:, 0] == a),
        "XTC hash/atoms/header",
    )
    need(
        np.array_equal(t, h[:, 2])
        and np.array_equal(st, h[:, 1])
        and np.array_equal(t, np.arange(0, 100001, 100)),
        "time grid and steps",
    )
    need(
        (len(t), t[0], t[-1]) == (saved["frames"], saved["first_ps"], saved["last_ps"]),
        "archived times",
    )
    need(
        np.all(h[:, 3] == h[0, 3])
        and 0 < h[0, 3] <= 100000
        and float(h[0, 3]).is_integer(),
        "nonuniform or unsupported precision",
    )
    prec = int(h[0, 3])
    frames = (t > 0) & (t < 100000)
    times = t[frames]
    need(np.array_equal(times, np.arange(100, 100000, 100)), "positive interior times")
    nm = (
        np.ascontiguousarray(d[f"xyz{r}"].transpose(1, 2, 3, 0))
        .view("<f4")
        .reshape(n, 3, len(t))
        .transpose(2, 0, 1)
    )
    need(np.isfinite(nm).all() and len(times) == 999, "nonfinite coordinates or length")
    X = torch.tensor(nm[frames].copy(), device="cuda", dtype=torch.float64)
    # XTC scale is read, not inferred from a fit to the expected observables.
    raw = X * 10.0
    lx = X * prec
    lattice = lx.round()
    deviation = maxerr(lx, lattice)
    need(
        deviation < 0.01 and lattice.abs().max().item() < 10000000,
        "coordinates off encoded lattice",
    )
    pos = lattice * (10.0 / prec)
    adj = norm(pos[:, 1:] - pos[:, :-1])
    amin, amax = adj.min().item(), adj.max().item()
    need(
        2.4 < amin < amax < 5.0
        and max(abs(amin - saved["ca_min"]), abs(amax - saved["ca_max"])) < TOL,
        "adjacent CA spacing",
    )
    signals = [
        torch.tensor(stored[name][r - 1], device="cuda", dtype=torch.float64)
        for name in "CPQ"
    ]
    C, P, Q = signals
    need(
        C.shape == P.shape == (999, 3)
        and Q.shape == (999, 1)
        and all(torch.isfinite(x).all() for x in signals),
        "stored shape/finite",
    )
    Q = Q.flatten()
    V = (Q * m).round().long()
    need(maxerr(V.double() / m, Q) < QTOL, "nonintegral stored count")
    cr, pr = cp(raw, U, pairs)
    cg, pg = cp(pos, U, pairs)
    diff = lambda v: v[:, contacts[0]] - v[:, contacts[1]]
    raw_mask = norm(diff(raw)) <= 8.0
    grid_mask = norm(diff(pos)) <= 8.0
    # Independent exact-integer comparison: (10/p)^2*||delta||^2 <= 64.
    delta = 25 * diff(lattice.long()).square().sum(-1) - 16 * prec**2
    exact_mask = delta <= 0
    near = delta == 0
    raw_n = raw_mask.sum(1)
    grid_n = grid_mask.sum(1)
    exact_n = exact_mask.sum(1)
    raw_diff = raw_n != V
    grid_diff = grid_n != V
    exact_diff = exact_n != V
    flagged = (
        raw_diff
        | grid_diff
        | exact_diff
        | near.any(1)
        | (raw_mask != exact_mask).any(1)
        | (grid_mask != exact_mask).any(1)
    )
    for i in torch.where(flagged)[0].tolist():
        events.append(
            dict(
                id=k,
                role=row["role"],
                replica=r,
                ps=int(times[i]),
                contacts=m,
                archive_count=int(V[i]),
                direct_count=int(raw_n[i]),
                lattice_count=int(grid_n[i]),
                exact_count=int(exact_n[i]),
                exactly_8A_pairs=int(near[i].sum()),
                min_abs_squared_gap_A2=float(delta[i].abs().min()) * 4 / prec**2,
            )
        )
    vals = dict(
        id=k,
        role=row["role"],
        replica=r,
        n_ca=n,
        n_atoms=a,
        source_frames=len(t),
        start_ps=int(t[0]),
        end_ps=int(t[-1]),
        step_ps=int(t[1] - t[0]),
        retained=len(times),
        first_ps=int(times[0]),
        last_ps=int(times[-1]),
        precision_per_nm=prec,
        max_lattice_residual_ticks=deviation,
        ca_min_A=amin,
        ca_max_A=amax,
        reference_contacts=m,
        contact_tests=m * len(times),
        C_direct_max_A=maxerr(cr, C),
        P_direct_max_A=maxerr(pr, P),
        Q_direct_max=maxerr(raw_n.double() / m, Q),
        Q_direct_mismatch_frames=int(raw_diff.sum()),
        C_lattice_max_A=maxerr(cg, C),
        P_lattice_max_A=maxerr(pg, P),
        Q_lattice_max=maxerr(grid_n.double() / m, Q),
        Q_lattice_mismatch_frames=int(grid_diff.sum()),
        Q_exact_max=maxerr(exact_n.double() / m, Q),
        Q_exact_mismatch_frames=int(exact_diff.sum()),
        exactly_8A_pairs=int(near.sum()),
        direct_vs_exact_pairs=int((raw_mask != exact_mask).sum()),
        lattice_vs_exact_pairs=int((grid_mask != exact_mask).sum()),
        archive_vs_exact_off_boundary_frames=int((exact_diff & ~near.any(1)).sum()),
        xtc_sha256=sha,
        pdb_sha256=meta["pdb_sha"],
        signal_sha256=meta["signal_sha"],
        received_zip_sha256=str(d["zipsha"]),
        same_container=int(str(d["zipsha"]) == meta["zip_sha"]),
    )
    return vals


def main(root, out):
    out.mkdir(exist_ok=False)
    obs = root / "obs96"
    rows = []
    events = []
    versions = set()
    transport = {}
    need(torch.cuda.is_available(), "use requested Colab GPU runtime")
    for file, expected in [("collection.json", COLLECTION), ("split.csv", SPLIT)]:
        need(digest((obs / file).read_bytes()) == expected, file)
    ids = json.loads((obs / "collection.json").read_bytes())["accepted"]
    split = list(csv.DictReader((obs / "split.csv").open()))
    need(
        [r["id"] for r in split] == ids and len(ids) == len(set(ids)) == 37,
        "chain selection",
    )
    for k, row in zip(ids, split):
        meta = json.loads((obs / f"{k}.json").read_bytes())
        src = root / "interchange" / f"{k}.npz"
        expected = obs / "signals" / f"{k}.npz"
        need(
            meta["ok"]
            and meta["id"] == k
            and digest(expected.read_bytes()) == meta["signal_sha"],
            "input hash",
        )
        transport[k] = digest(src.read_bytes())
        with (
            np.load(src, allow_pickle=False) as d,
            np.load(expected, allow_pickle=False) as stored,
        ):
            versions.add(tuple(str(d[f]) for f in ("python", "numpy", "mdtraj")))
            for key, size in zip("CPQ", (3, 3, 1)):
                need(stored[key].shape == (3, 999, size), "source signal dimensions")
            ref = reference(d, meta, int(row["length"]))
            for r in [1, 2, 3]:
                rows.append(check_file(k, r, d, stored, meta, row, ref, events))
        if len(rows) % 30 == 0:
            print("compared", len(rows), "of 111", flush=True)
    need(
        len(rows) == len({v["xtc_sha256"] for v in rows}) == 111 and len(versions) == 1,
        "replica/version coverage",
    )
    writecsv(out / "replicas.csv", rows)
    writecsv(
        out / "threshold_diagnostics.csv",
        events,
        "id role replica ps contacts archive_count direct_count lattice_count exact_count exactly_8A_pairs min_abs_squared_gap_A2".split(),
    )
    (out / "conversion_sha256.json").write_text(json.dumps(transport, indent=2))
    maxkeys = "max_lattice_residual_ticks C_direct_max_A P_direct_max_A Q_direct_max C_lattice_max_A P_lattice_max_A Q_lattice_max Q_exact_max".split()
    sumkeys = "source_frames retained contact_tests Q_direct_mismatch_frames Q_lattice_mismatch_frames Q_exact_mismatch_frames exactly_8A_pairs direct_vs_exact_pairs lattice_vs_exact_pairs archive_vs_exact_off_boundary_frames".split()
    sums = {f: sum(x[f] for x in rows) for f in sumkeys}
    maxima = {f: max(x[f] for x in rows) for f in maxkeys}
    env = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
    )
    summary = dict(
        environment=env,
        reader=dict(zip(("python", "numpy", "mdtraj"), next(iter(versions)))),
        chains=len(ids),
        xtc_files=len(rows),
        matching_zip_wrappers=sum(x["same_container"] for x in rows[::3]),
        all_pdb_xtc_and_saved_signal_hashes_match=True,
        precision_per_nm=sorted(set(x["precision_per_nm"] for x in rows)),
        all_timestamps_and_ca_indices_match=True,
        all_pair_selections_and_contact_counts_match=True,
        ca_range_A=[min(x["ca_min_A"] for x in rows), max(x["ca_max_A"] for x in rows)],
        n_scalar_values=7 * sums["retained"],
        totals=sums,
        max_abs=maxima,
        flagged_frames=len(events),
        float64_distance_tolerance_A=TOL,
        fraction_tolerance=QTOL,
        archive_lattice_agreement=(
            max(maxima["C_lattice_max_A"], maxima["P_lattice_max_A"]) < TOL
            and maxima["Q_lattice_max"] < QTOL
            and not sums["Q_lattice_mismatch_frames"]
        ),
        scope="All 37 extension chains only; direct float32 values promoted before conversion. Lattice method uses the stored scale and float64 geometry; exact uses an integer inequality for contacts on that lattice. No model refitting, inference or score changes.",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("TRAJECTORIES_DONE", json.dumps(summary))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
