"""ATLAS acquisition and identical C-alpha projection. Run only on Colab."""

import csv
import io
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import CFG, META, REPO, ROOT, digest, ensure, fetch, put, read, save, sha


class Reject(Exception):
    """A prespecified hard data failure, not a network or infrastructure error."""


def check(ok, reason):
    if not ok:
        raise Reject(reason)


def rank(source, key):
    return digest(f"{CFG['seed']}:{source}:{key}".encode()), key


def parse(r):
    k = r["PDB"].strip()
    seq = r["sequence"].strip().upper()
    check(re.fullmatch(r"[A-Za-z0-9]{4}_[A-Za-z0-9]", k), "ambiguous ID")
    check(
        re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", seq)
        and str(len(seq)) == r["length"].strip(),
        "ambiguous sequence",
    )
    check(len(seq) >= CFG["minimum_residues"], "short")
    field = r["CATH_ID"].strip()
    labels = re.split(r"[,;|/\s]+", field)
    check(
        all(re.fullmatch(r"\d+\.\d+\.\d+\.\d+", c) for c in labels),
        "missing or malformed CATH",
    )
    classes = {c.split(".")[0] for c in labels}
    check(len(classes) == 1, "mixed CATH classes")
    topo = sorted({c.rsplit(".", 1)[0] for c in labels})
    uniprot = sorted(
        set(re.split(r"[,;|/\s]+", r["UniProt"].strip())) - {"-", "", "NA", "None"}
    )
    return dict(
        id=k,
        sequence=seq,
        length=len(seq),
        stratum=classes.pop(),
        topologies=topo,
        uniprot=uniprot,
    )


def quotas(strata, n):
    total = sum(map(len, strata.values()))
    ensure(total >= n, "insufficient eligible chains")
    q = {c: n * len(v) // total for c, v in strata.items()}
    for c in sorted(strata, key=lambda c: (-(n * len(strata[c]) % total), int(c)))[
        : n - sum(q.values())
    ]:
        q[c] += 1
    return q


def catalogue():
    dest = ROOT / "sources/atlas/catalogue.tsv"
    src = fetch(
        CFG["atlas_catalog"],
        dest,
        expected="844c52cbc829fb3a47bf91ecaa4209cc00be689c7ea401c814091ca68fb6ebe6",
    )
    ensure(sha(dest) == src["sha256"], "catalogue has changed")
    with (REPO / "analysis/legacy/panel.csv").open(newline="") as f:
        old = {r["PDB"] for r in csv.DictReader(f)}
    ensure(len(old) == 32, "historical exclusion list changed")
    with dest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    counts = Counter(r["PDB"] for r in rows)
    ensure(old <= counts.keys(), "check catalogue ID convention before sampling")
    strata = defaultdict(list)
    excluded = []
    for row in rows:
        k = row["PDB"]
        try:
            check(k not in old, "legacy")
            check(counts[k] == 1, "duplicate ID")
            item = parse(row)
            strata[item["stratum"]].append(item)
        except Reject as exc:
            excluded.append(dict(id=k, reason=str(exc)))
    for group in strata.values():
        group.sort(key=lambda r: rank("atlas", r["id"]))
    q = quotas(strata, CFG["n"])
    plan = dict(
        source=src,
        total=len(rows),
        excluded=excluded,
        ranked=dict(strata),
        quotas=q,
        seed=CFG["seed"],
    )
    save(META / "sampling.json", plan)
    print(
        "catalogue",
        len(rows),
        "excluded",
        Counter(x["reason"] for x in excluded),
        "eligible",
        {c: len(v) for c, v in strata.items()},
        "quotas",
        q,
        flush=True,
    )
    return plan


def atom_map(pdb, expected=None):
    lines = [
        s
        for s in pdb.decode("ascii").splitlines()
        if s.startswith(("ATOM  ", "HETATM"))
    ]
    ca = [j for j, s in enumerate(lines) if s[12:16].strip() == "CA"]
    check(
        len(ca) >= CFG["minimum_residues"]
        and (expected is None or len(ca) == expected),
        "C-alpha count",
    )
    check(len({lines[j][21:27] for j in ca}) == len(ca), "duplicate residue")
    check(len({lines[j][21] for j in ca}) == 1, "multiple chains")
    return (
        len(lines),
        np.array(ca, dtype=np.int32),
        [lines[j][17:20].strip() for j in ca],
    )


def check_sequence(item, residues):
    # Three-letter CHARMM histidine/cysteine variants have the same one-letter identity.
    codes = dict(
        zip(
            "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
            "ACDEFGHIKLMNPQRSTVWY",
            strict=True,
        )
    )
    codes.update(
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
    unknown = set(residues) - codes.keys()
    ensure(
        not unknown,
        f"Inspect ATLAS PDB residue labels in {item['id']}: {sorted(unknown)}",
    )
    check(
        "".join(codes[r] for r in residues) == item["sequence"],
        "PDB/catalogue sequence mismatch",
    )


def project(points):
    points = np.asarray(points, dtype=np.float64)
    check(np.isfinite(points).all(), "nonfinite coordinates")
    adj = np.linalg.norm(np.diff(points, axis=1), axis=2)
    check(adj.min() > 2.4 and adj.max() < 5.0, "broken C-alpha chain")
    a, b, c = [part.mean(axis=1) for part in np.array_split(points, 3, axis=1)]
    return np.stack([np.linalg.norm(z, axis=1) for z in (a - b, b - c, a - c)], axis=1)


def atlas_signal(archive, item):
    from mdtraj.formats import XTCTrajectoryFile

    k = item["id"]
    signals = []
    hashes = {}
    with (
        zipfile.ZipFile(archive) as z,
        tempfile.TemporaryDirectory(dir="/content") as tmp,
    ):

        def member(name):
            candidates = [f for f in z.namelist() if f.split("/")[-1] == name]
            check(len(candidates) == 1, "missing or duplicate " + name)
            return candidates[0]

        pdb = z.read(member(k + ".pdb"))
        hashes["pdb"] = digest(pdb)
        n, ca, residues = atom_map(pdb, item["length"])
        check_sequence(item, residues)
        for rep in [1, 2, 3]:
            name = f"{k}_prod_R{rep}_fit.xtc"
            xtc = Path(tmp) / "run.xtc"
            with z.open(member(name)) as src, xtc.open("wb") as dst:
                import shutil

                shutil.copyfileobj(src, dst, 4 << 20)
            hashes[name] = sha(xtc)
            first = 0
            parts = []
            with XTCTrajectoryFile(str(xtc), "r") as f:
                while True:
                    xyz, tt, _, _ = f.read(n_frames=250)
                    if not len(xyz):
                        break
                    check(
                        xyz.shape[1:] == (n, 3) and np.isfinite(xyz).all(),
                        "invalid frame",
                    )
                    check(
                        np.array_equal(tt, np.arange(first, first + len(xyz)) * 10),
                        "irregular timing",
                    )
                    points = xyz[int(first == 0) :, ca, :].astype(np.float64) * 10.0
                    if len(points):
                        parts.append(project(points))
                    first += len(xyz)
            check(first == 10001, "incomplete trajectory")
            signals.append(np.concatenate(parts))
    return np.stack(signals), hashes


def store_signal(db, k, d):
    check(d.shape == ((3, 10000, 3) if db == "atlas" else (5, 100, 3)), "shape")
    check(np.isfinite(d).all() and (d.std(axis=1) > 0).all(), "constant or nonfinite")
    check(len({digest(t.tobytes()) for t in d}) == len(d), "duplicate replicas")
    buf = io.BytesIO()
    np.save(buf, d.astype("<f8"), allow_pickle=False)
    put(ROOT / "signals" / db / (k + ".npy"), buf.getvalue())
    return digest(buf.getvalue())


def acquire(item):
    k = item["id"]
    done = META / "atlas_qc" / (k + ".json")
    if done.exists():
        rec = read(done)
        ensure(
            all(rec.get(field) == value for field, value in item.items()),
            "stale ATLAS QC record",
        )
        if "signal" in rec:
            # Early receipts may predate the explicit sequence identity check. Recheck
            # their PDB member (not the forecast) without overwriting any saved result.
            if not rec.get("sequence_verified"):
                with zipfile.ZipFile(ROOT / "sources/atlas" / (k + ".zip")) as z:
                    pdb = z.read(
                        next(
                            name
                            for name in z.namelist()
                            if name.split("/")[-1] == k + ".pdb"
                        )
                    )
                ensure(digest(pdb) == rec["members"]["pdb"], "changed coordinates")
                try:
                    check_sequence(item, atom_map(pdb, item["length"])[2])
                except Reject as exc:
                    return dict(item, source=rec["source"], rejected=str(exc))
                rec["sequence_verified"] = True
            ensure(
                rec["signal"] == sha(ROOT / "signals/atlas" / (k + ".npy")),
                f"changed signal {k}",
            )
        return rec
    dst = ROOT / "sources/atlas" / (k + ".zip")
    source = fetch(CFG["atlas_protein"] + k, dst, kind="zip")
    rec = dict(item, source=source)
    try:
        d, hashes = atlas_signal(dst, item)
        rec.update(
            signal=store_signal("atlas", k, d), members=hashes, sequence_verified=True
        )
    except Reject as exc:
        rec["rejected"] = str(exc)
    save(done, rec)
    print("ATLAS", k, rec.get("rejected", "QC OK"), flush=True)
    return rec


def sample():
    plan = catalogue()
    accepted = {}
    rejected = {}
    # Never replace a timeout or allocate a place by download completion order.
    # Four single-stream transfers, no segmentation. Results are consumed in
    # rank order. Submit only guaranteed slots and refill only after hard failures.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c in sorted(plan["quotas"], key=int):
            remaining = plan["quotas"][c]
            pending = iter(plan["ranked"][c])
            while remaining:
                batch = [next(pending, None) for _ in range(remaining)]
                ensure(None not in batch, "stratum exhausted: " + c)
                for rec in pool.map(acquire, batch):
                    if "rejected" in rec:
                        rejected[rec["id"]] = rec["rejected"]
                    else:
                        accepted[rec["id"]] = rec
                        remaining -= 1
                        print("accepted", len(accepted), "/", CFG["n"], flush=True)
                    ensure(
                        len(rejected) < 4 or accepted,
                        "check ATLAS file conventions before continuing QC",
                    )
    ensure(len(accepted) == CFG["n"], "panel size")
    save(
        META / "atlas.json",
        dict(entries=accepted, rejections=rejected, plan=sha(META / "sampling.json")),
    )
    return accepted
