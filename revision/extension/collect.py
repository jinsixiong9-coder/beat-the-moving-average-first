"""ATLAS geometric-observable audit; public data only. Run on a fresh Colab VM.
Portions of the XTC reader adapt the author's ATLAS_new24 reference notebook.
No packages installed, no Drive mount, no previous test data loaded.
"""

import csv
import hashlib
import io
import json
import platform
import re
import struct
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numba
import numpy as np
import requests
import scipy
import torch
from numba import njit

R = Path("obs96")
S = R / "signals"
S.mkdir(parents=True, exist_ok=True)
A = Path("public_analysis")
A.mkdir(exist_ok=True)
URL = "https://www.dsimb.inserm.fr/ATLAS/"
CAT = URL + "data/download/distributions/2024_11_18_ATLAS_info.tsv"
HASH = "844c52cbc829fb3a47bf91ecaa4209cc00be689c7ea401c814091ca68fb6ebe6"
OLD = "1nh2_B 4jqu_B 4aqr_D 3mcb_B 1bxy_A 4zmk_A 5jx1_A 4zya_A 3bpj_B 4ytw_C 2y1y_A 4xqm_A 3mhs_B 3onj_A 1tov_A 1puc_A 2qsa_A 3cyi_A 3mxz_A 6jpt_A 3klr_A 2w0g_A 4zds_B 5dje_B 1ab1_A 1yu5_X 1x3o_A 2ppp_A 5pal_A 7rsa_A 1cuo_A 2w9y_A".split()
PLAN_SHA = "17f1e9cae0da5574da11093d925885747ae999d17f728df0678dd0ba1fa879ad"


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def rank(p, k):
    return sha((p + ":" + k).encode()), k


def save(p, o):
    data = (
        json.dumps(o, ensure_ascii=True, sort_keys=True, indent=1, allow_nan=False)
        + "\n"
    )
    if p.exists():
        assert p.read_text() == data, p
    else:
        p.write_text(data)


def writecsv(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def env():
    assert torch.cuda.is_available()
    return dict(
        utc=stamp(),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        python=platform.python_version(),
        numba=numba.__version__,
        scipy=scipy.__version__,
        numpy=np.__version__,
        requests=requests.__version__,
    )


def get(url, p, cat=False):
    if p.exists():
        return p.read_bytes()
    for i in range(5):
        try:
            res = requests.get(url, timeout=(15, 100))
            res.raise_for_status()
            b = res.content
            if cat:
                assert sha(b) == HASH
            else:
                assert zipfile.is_zipfile(io.BytesIO(b))
            p.write_bytes(b)
            return b
        except Exception as e:
            print("transport", p.name, i, type(e).__name__, flush=True)
            if i == 4:
                raise
            time.sleep(2**i)


@njit(nogil=True)
def align(a, b):
    # Global dynamic program carrying paired positions and matches along the chosen path.
    m = len(b)
    col = -2 * np.arange(m + 1, dtype=np.int32)
    pairs = np.zeros(m + 1, np.int32)
    ident = pairs.copy()
    for i in range(1, len(a) + 1):
        diag = col[0]
        col[0] = -2 * i
        dp = 0
        di = 0
        for j in range(1, m + 1):
            hit = int(a[i - 1] == b[j - 1])
            score = diag + 3 * hit - 1
            npair = dp + 1
            nid = di + hit
            diag = col[j]
            dp = pairs[j]
            di = ident[j]
            if col[j] - 2 > score:
                score = col[j] - 2
                npair = dp
                nid = di
            if col[j - 1] - 2 > score:
                score = col[j - 1] - 2
                npair = pairs[j - 1]
                nid = ident[j - 1]
            col[j] = score
            pairs[j] = npair
            ident[j] = nid
    return ident[m], pairs[m]


def sampling():
    data = get(CAT, A / "catalogue.tsv", True)
    assert sha(data) == HASH
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter="\t"))
    D = {r["PDB"]: r for r in rows}
    assert len(D) == len(rows) == 1938 and set(OLD) <= D.keys()
    top = {}
    up = {}
    seq = {}
    classes = {}
    prev = list(OLD)
    for k, r in D.items():
        s = r["sequence"].strip().upper()
        seq[k] = np.frombuffer(s.encode(), dtype="u1")
        cats = re.split(r"[,;|/\s]+", r["CATH_ID"].strip())
        valid = [c for c in cats if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", c)]
        top[k] = {c.rsplit(".", 1)[0] for c in valid}
        up[k] = set(re.split(r"[,;|/\s]+", r["UniProt"].strip())) - {
            "-",
            "",
            "NA",
            "None",
        }
        st = {c.split(".")[0] for c in valid}
        if k in OLD or len(valid) != len(cats) or len(st) != 1 or len(s) < 45:
            continue
        if (
            not re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", s)
            or str(len(s)) != r["length"].strip()
            or not re.fullmatch(r"[A-Za-z0-9]{4}_[A-Za-z0-9]", k)
        ):
            continue
        classes[k] = next(iter(st))
    assert Counter(classes.values()) == {"1": 315, "2": 167, "3": 583, "4": 26, "6": 32}
    for c, n in zip("12346", [42, 22, 78, 4, 4]):
        prev += sorted(
            [k for k in classes if classes[k] == c],
            key=lambda k: rank("20261221:atlas", k),
        )[:n]
    assert len(set(prev)) == 182
    chosen = []
    excluded = []
    matches = []
    for k in sorted(classes, key=lambda k: rank("20261222:obs", k)):
        if len(chosen) >= 96:
            break
        ref = prev + chosen
        why = None
        if k in prev:
            why = "previous"
        elif len(seq[k]) > 200:
            why = "length"
        elif len(top[k]) != 1 or not up[k]:
            why = "annotation"
        elif any(k[:4].lower() == b[:4].lower() for b in ref):
            why = "PDB"
        elif any(top[k] & top[b] for b in ref):
            why = "CATH"
        elif any(up[k] & up[b] for b in ref):
            why = "UniProt"
        else:
            for b in ref:
                longest = max(len(seq[k]), len(seq[b]))
                shortest = min(len(seq[k]), len(seq[b]))
                if 5 * shortest < 4 * longest:
                    continue
                hits, pair = align(seq[k], seq[b])
                matches.append(
                    dict(id=k, ref=b, identical=hits, paired=pair, longer=longest)
                )
                if pair * 5 >= 4 * longest and hits * 10 >= 3 * pair:
                    why = "global sequence"
                    break
        if why:
            excluded.append([k, why])
            continue
        chosen.append(k)
    assert len(chosen) >= 24, "insufficient sample"
    slots = ["train"] * 3 + ["validation", "test", "test"]
    split = [
        dict(
            id=k,
            rank=i + 1,
            role=slots[i % 6],
            length=len(seq[k]),
            CATH=next(iter(top[k])),
            UniProt=";".join(sorted(up[k])),
        )
        for i, k in enumerate(chosen)
    ]
    writecsv(R / "sequence_checks.csv", matches)
    writecsv(R / "split.csv", split)
    save(
        R / "sampling.json",
        dict(
            plan_sha=PLAN_SHA,
            source=CAT,
            digest=HASH,
            prior_atlas=prev,
            ranking_exclusions=excluded,
            split=split,
        ),
    )
    print(
        "PRE-OUTCOME SPLIT:",
        Counter(a["role"] for a in split),
        "prior ATLAS excluded",
        len(prev),
        "split SHA",
        sha((R / "split.csv").read_bytes()),
        flush=True,
    )
    return [(k, D[k]["sequence"].strip().upper()) for k in chosen]


# XTC compressed-frame bit reader for the ATLAS analysis archives (no large-range mode).
@njit(boundscheck=True, inline="always")
def take(src, p, n):
    a = 0
    for j in range(p, p + n):
        a = 2 * a + ((src[j // 8] >> (7 - j % 8)) & 1)
    return a


@njit(boundscheck=True, inline="always")
def triple(src, p, n, ry, rz):
    a = 0
    for j in range(0, n, 8):
        a += take(src, p + j, min(n - j, 8)) << j
    return (a // rz // ry, (a // rz) % ry, a % rz)


@njit(nogil=True, boundscheck=True)
def decode_frame(src, p, m, nx, ny, nz, idx, xyz):
    bases = (
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        8,
        10,
        12,
        16,
        20,
        25,
        32,
        40,
        50,
        64,
        80,
        101,
        128,
        161,
        203,
        256,
        322,
        406,
        512,
        645,
        812,
        1024,
        1290,
        1625,
        2048,
        2580,
        3250,
        4096,
        5060,
        6501,
        8192,
        10321,
        13003,
        16384,
        20642,
        26007,
    )
    q = nx * ny * nz
    width = 0
    while q > 0:
        width += 1
        q //= 2
    at = 0
    run = 0
    while at < m:
        x, y, z = triple(src, p, width, ny, nz)
        p += width
        change = take(src, p, 1)
        p += 1
        shift = 0
        if change:
            ctl = take(src, p, 5)
            p += 5
            run = ctl // 3
            shift = ctl % 3 - 1
        xyz[at, 0] = x
        xyz[at, 1] = y
        xyz[at, 2] = z
        at += 1
        if run:
            assert 9 <= idx < len(bases)
            base = bases[idx]
            half = base // 2
            for j in range(run):
                dx, dy, dz = triple(src, p, idx, base, base)
                p += idx
                x += dx - half
                y += dy - half
                z += dz - half
                xyz[at, 0] = x
                xyz[at, 1] = y
                xyz[at, 2] = z
                at += 1
                if j == 0:
                    for c in range(3):
                        xyz[at - 1, c], xyz[at - 2, c] = xyz[at - 2, c], xyz[at - 1, c]
        idx += shift
    assert at == m
    return p


def trajectory(raw, n, ca):
    a = np.frombuffer(raw, dtype=np.uint8)
    xyz = np.empty((n, 3), np.int32)
    pos = 0
    points = np.empty((999, len(ca), 3), dtype=np.float64)
    count = 0
    first = None
    frames = 0
    while pos < len(raw):
        h = struct.unpack_from(">3i10fif8i", raw, pos)
        ti = h[3]
        if first is None:
            first = ti
        assert (
            first in (0, 100)
            and ti == first + frames * 100
            and h[0] == 1995
            and h[1] == n == h[13]
            and h[14] > 0
        )
        low = np.array(h[15:18], np.int64)
        dx, dy, dz = map(int, np.array(h[18:21]) - low + 1)
        assert (
            min(dx, dy, dz) > 0
            and max(dx, dy, dz) < 2**24
            and dx * dy * dz < 2**62
            and 0 < h[22] < 10**7
        )
        pos += 92
        frames += 1
        if 100 <= ti <= 99900:
            last = decode_frame(a, 8 * pos, n, dx, dy, dz, h[21], xyz)
            assert (last + 7) // 8 == pos + h[22] and last <= 8 * len(a)
            points[count] = (xyz[ca] + low) * (10.0 / h[14])
            count += 1
        pos += 4 * ((h[22] + 3) // 4)
    assert (
        pos == len(raw)
        and count == 999
        and frames in (1000, 1001)
        and np.isfinite(points).all()
    )
    d = np.linalg.norm(np.diff(points, axis=1), axis=2)
    return points, dict(
        frames=frames,
        first_ps=int(first),
        last_ps=int(ti),
        ca_min=float(d.min()),
        ca_max=float(d.max()),
        xtc_sha=sha(raw),
    )


def read_pdb(pdb, seq):
    atoms = [
        a
        for a in pdb.decode("ascii").splitlines()
        if a.startswith(("ATOM  ", "HETATM"))
    ]
    ca = np.array([i for i, a in enumerate(atoms) if a[12:16].strip() == "CA"])
    assert (
        len(ca) == len(seq) == len(set(atoms[i][21:27] for i in ca))
        and len(set(atoms[i][21] for i in ca)) == 1
    )
    code = dict(
        zip(
            "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
            "ACDEFGHIKLMNPQRSTVWY",
        )
    )
    code.update(
        HSD="H",
        HSE="H",
        HSP="H",
        HID="H",
        HIE="H",
        HIP="H",
        CYX="C",
        CYM="C",
        ASH="D",
        GLH="E",
        LYN="K",
    )
    assert "".join(code[atoms[i][17:20].strip()] for i in ca) == seq
    p = np.array([[float(atoms[i][j : j + 8]) for j in (30, 38, 46)] for i in ca])
    assert np.isfinite(p).all()
    i, j = np.triu_indices(len(ca), 6)
    d = np.linalg.norm(p[i] - p[j], axis=1)
    q = d <= 8.0
    pool = np.where(j - i >= 12)[0]
    pairs = []
    used = set()
    for z in pool[np.lexsort((j[pool], i[pool], np.round(abs(d[pool] - 8), 10)))]:
        if i[z] in used or j[z] in used:
            continue
        pairs.append([int(i[z]), int(j[z]), float(d[z])])
        used.update((i[z], j[z]))
        if len(pairs) == 3:
            break
    assert len(pairs) == 3 and q.sum() > 0
    return len(atoms), ca, pairs, i[q], j[q]


def reduce_one(k, seq):
    rec = R / (k + ".json")
    data = S / (k + ".npz")
    if rec.exists():
        inf = json.loads(rec.read_text())
        assert inf["signal_sha"] == sha(data.read_bytes())
        return inf
    url = URL + "api/ATLAS/analysis/" + k
    b = get(url, A / (k + ".zip"))
    reps = []
    C = []
    P = []
    Q = []
    with zipfile.ZipFile(io.BytesIO(b)) as z:

        def read(name, limit):
            assert 0 < z.getinfo(name).file_size < limit
            return z.read(name)

        pdb = read(k + ".pdb", 3000000)
        n, ca, pairs, qi, qj = read_pdb(pdb, seq)
        for r in (1, 2, 3):
            xyz, meta = trajectory(read(k + "_R%d.xtc" % r, 85000000), n, ca)
            reps.append(meta)
            x, y, z0 = [a.mean(1) for a in np.array_split(xyz, 3, axis=1)]
            C.append(np.linalg.norm(np.stack((x - y, y - z0, x - z0), 1), axis=-1))
            P.append(
                np.stack(
                    [
                        np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
                        for i, j, _ in pairs
                    ],
                    1,
                )
            )
            Q.append(
                (np.linalg.norm(xyz[:, qi] - xyz[:, qj], axis=-1) <= 8).mean(
                    1, keepdims=True
                )
            )
    assert len({a["xtc_sha"] for a in reps}) == 3 and all(
        np.isfinite(d).all() for d in [C, P, Q]
    )
    valid = all(2.4 < a["ca_min"] < a["ca_max"] < 5.0 for a in reps)
    np.savez_compressed(data, C=C, P=P, Q=Q)
    inf = dict(
        id=k,
        ok=valid,
        url=url,
        zip_sha=sha(b),
        size=len(b),
        pdb_sha=sha(pdb),
        signal_sha=sha(data.read_bytes()),
        pairs_zero_based_A=pairs,
        reference_contacts=int(len(qi)),
        replicas=reps,
    )
    save(rec, inf)
    return inf


def main():
    start = time.monotonic()
    env0 = env()
    print("START", env0, flush=True)
    if not (R / "begin.json").exists():
        save(
            R / "begin.json",
            dict(**env0, code=sha(Path(__file__).read_bytes()), plan=PLAN_SHA),
        )
    chosen = sampling()
    print("First entry:", chosen[0][0], flush=True)
    rows = [reduce_one(*chosen[0])]
    print("first QC", rows[0]["id"], rows[0]["ok"], rows[0]["replicas"][0], flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        jobs = {ex.submit(reduce_one, *r): r[0] for r in chosen[1:]}
        for job in as_completed(jobs):
            try:
                rows.append(job.result())
            except Exception as exc:
                print(
                    "ERROR", jobs[job], type(exc).__name__, str(exc)[:200], flush=True
                )
                raise
            if len(rows) % 8 == 0:
                print(
                    "QC",
                    len(rows),
                    "/",
                    len(chosen),
                    "%.1f s" % (time.monotonic() - start),
                    flush=True,
                )
    status = {v["id"]: v["ok"] for v in rows}
    out = dict(
        source_bytes=sum(v["size"] for v in rows),
        accepted=[k for k, _ in chosen if status[k]],
        rejected_chain_breaks=[k for k, _ in chosen if not status[k]],
        code=sha(Path(__file__).read_bytes()),
    )
    save(R / "collection.json", out)
    print(
        "COLLECTED",
        len(out["accepted"]),
        out["rejected_chain_breaks"],
        out["source_bytes"],
        stamp(),
        flush=True,
    )


if __name__ == "__main__":
    main()
