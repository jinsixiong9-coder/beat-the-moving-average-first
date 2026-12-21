"""mdCATH 320 K: select by declared length and coverage before forecasting."""

import re
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

from cohort import Reject, atom_map, check, project, rank, store_signal
from common import CFG, META, ROOT, ensure, fetch, read, save, sha
from splits import mmseqs

DIR = ROOT / "sources/mdcath"
AA = dict(
    zip(
        "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
        "ACDEFGHIKLMNPQRSTVWY",
    )
)
AA.update(
    HSD="H",
    HSE="H",
    HSP="H",
    HIE="H",
    HID="H",
    HIP="H",
    CYX="C",
    CYM="C",
    ASH="D",
    GLH="E",
    LYN="K",
)


def snapshot():
    p = META / "mdcath_release.json"
    if not p.exists():
        import requests

        r = requests.get(
            "https://huggingface.co/api/datasets/" + CFG["mdcath_repo"], timeout=60
        )
        r.raise_for_status()
        rev = r.json()["sha"]
        ensure(re.fullmatch("[0-9a-f]{40}", rev), "unversioned mdCATH source")
        save(p, dict(repo=CFG["mdcath_repo"], revision=rev))
    return (
        "https://huggingface.co/datasets/"
        + CFG["mdcath_repo"]
        + "/resolve/"
        + read(p)["revision"]
        + "/"
    )


def annotations():
    # The paper used CATH 4.2.0. Missing annotation is not evidence of independence.
    p = DIR / "cath-domain-list-v4_2_0.txt"
    try:
        fetch(
            "https://download.cathdb.info/cath/releases/all-releases/v4_2_0/cath-classification-data/"
            + p.name,
            p,
        )
    except RuntimeError as e:
        print("CATH overlap unavailable:", str(e), flush=True)
        return {}
    out = {}
    with p.open() as f:
        for line in f:
            cols = line.split()
            if len(cols) >= 5 and all(c.isdigit() for c in cols[1:4]):
                out[cols[0]] = ".".join(cols[1:4])
    return out


def plan(base, atlas):
    dst = DIR / "mdcath_source.h5"
    rec = fetch(base + dst.name, dst, kind="h5")
    ensure(sha(dst) == rec["sha256"], "changed mdCATH index")
    pdbs = {k[:4].lower() for k in atlas}
    eligible = []
    rejected = {}
    with h5py.File(dst, "r") as h:
        for k in sorted(h, key=lambda k: rank("mdcath", k)):
            g = h[k]
            try:
                check(re.fullmatch("[a-zA-Z0-9_]{7}", k), "domain identifier")
                check(k[:4].lower() not in pdbs, "PDB overlap")
                check(int(g.attrs["numResidues"]) >= CFG["minimum_residues"], "short")
                check(
                    "320" in g and all(str(j) in g["320"] for j in range(5)),
                    "missing replica",
                )
                lengths = [int(g["320"][str(j)].attrs["numFrames"]) for j in range(5)]
                check(min(lengths) >= 101, "insufficient frames")
                eligible.append(dict(id=k, frames=lengths))
            except Reject as exc:
                rejected[k] = str(exc)
    ensure(eligible, "no eligible mdCATH domains; verify source schema")
    save(
        META / "mdcath_plan.json", dict(index=rec, eligible=eligible, rejected=rejected)
    )
    return eligible


def domain(base, item):
    k = item["id"]
    mark = META / "mdcath_qc" / (k + ".json")
    if mark.exists():
        rec = read(mark)
        if "signal" in rec:
            ensure(
                rec["signal"] == sha(ROOT / "signals/mdcath" / (k + ".npy")),
                "mdCATH signal changed",
            )
        return rec
    dst = DIR / ("mdcath_dataset_" + k + ".h5")
    rec = dict(item, source=fetch(base + "data/" + dst.name, dst, kind="h5"))
    try:
        with h5py.File(dst, "r") as f:
            g = f[k]
            pdb = g["pdbProteinAtoms"][()]
            if isinstance(pdb, np.ndarray):
                pdb = pdb.item()
            n, ca, res = atom_map(bytes(pdb))
            check(n == len(g["z"]), "PDB/coords atom count")
            names = [
                s.decode().strip() if isinstance(s, bytes) else str(s).strip()
                for s in g["resname"][:][ca]
            ]
            check(all(s in AA for s in names), "ambiguous sequence")
            check(
                all(s[:3] == t[:3] for s, t in zip(res, names)),
                "PDB/coords residue mismatch",
            )
            seq = "".join(AA[s] for s in names)
            runs = []
            for j, num in enumerate(item["frames"]):
                g0 = g["320"][str(j)]
                coords = g0["coords"]
                check(
                    coords.shape == (num, n, 3)
                    and num == int(g0.attrs["numFrames"])
                    and num >= 101,
                    "incomplete replica",
                )
                # The publisher stores coordinates in angstroms; never read other temperatures or forces.
                xyz = coords[1:101]
                check(np.isfinite(xyz).all(), "nonfinite frames")
                runs.append(project(xyz[:, ca]))
            rec.update(
                signal=store_signal("mdcath", k, np.stack(runs)),
                sequence=seq,
                length=len(seq),
            )
    except Reject as exc:
        rec["rejected"] = str(exc)
    save(mark, rec)
    print("mdCATH", k, rec.get("rejected", "QC OK"), flush=True)
    return rec


def external():
    atlas = read(META / "atlas.json")["entries"]
    aseq = {k: v["sequence"] for k, v in atlas.items()}
    base = snapshot()
    pool = plan(base, atlas)
    accepted = {}
    rejected = {}
    cursor = 0
    topology = annotations()
    known = {t for r in atlas.values() for t in r["topologies"]}
    with ThreadPoolExecutor(max_workers=2) as jobs:
        while len(accepted) < CFG["n"] and cursor < len(pool):
            group = pool[cursor : cursor + min(16, CFG["n"] - len(accepted))]
            rows = list(jobs.map(lambda item: domain(base, item), group))
            seq = {r["id"]: r["sequence"] for r in rows if "signal" in r}
            hits = set()
            if seq:
                a, b = mmseqs(seq, aseq), mmseqs(aseq, seq)
                save(
                    META / "mdcath_matches" / f"{cursor:05d}.json",
                    dict(forward=a, reverse=b),
                )
                hits = {x[0] for x in a["hits"]} | {x[1] for x in b["hits"]}
            for row in rows:
                k = row["id"]
                if "rejected" in row or k in hits:
                    rejected[k] = row.get("rejected", "MMseqs2 overlap")
                else:
                    top = topology.get(k)
                    accepted[k] = dict(
                        row, topology=top, overlap=(top in known if top else None)
                    )
            cursor += len(group)
            print("mdCATH accepted", len(accepted), "screened", cursor, flush=True)
            ensure(
                cursor < 16 or accepted, "check mdCATH mapping before downloading more"
            )
    ensure(accepted, "no eligible external domains")
    save(
        META / "mdcath.json",
        dict(
            entries=accepted,
            rejections=rejected,
            shortfall=CFG["n"] - len(accepted),
            plan=sha(META / "mdcath_plan.json"),
            atlas=sha(META / "atlas.json"),
            cath_annotated=len(topology),
        ),
    )
