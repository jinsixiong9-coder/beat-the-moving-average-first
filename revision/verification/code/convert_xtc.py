"""I/O only: standard MDTraj file reader -> lossless interchange for the separate Colab comparison.
No original collection module, no stats, unit conversions, averaging, or cutoff selection.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys, json, zipfile, platform, struct, time
import mdtraj as md
import numpy as np
from obtain_public import member, sha


def headers(raw):
    # Read only metadata (not compressed coordinates) to carry each frame's quantization scale.
    start = 0
    frames = []
    while start < len(raw):
        magic, n, step, t = struct.unpack_from(">iiif", raw, start)
        n_again, scale = struct.unpack_from(">if", raw, start + 52)
        size = struct.unpack_from(">i", raw, start + 88)[0]
        if magic != 1995 or n != n_again or n <= 9 or size <= 0:
            raise ValueError("unexpected frame header")
        frames.append((n, step, t, scale))
        start += 92 + ((size + 3) // 4) * 4
    if start != len(raw):
        raise ValueError("truncated data")
    return np.array(frames, dtype=np.float64)


def convert(obs, raw, dst, k):
    filename = dst / (k + ".npz")
    rec = json.loads((obs / (k + ".json")).read_bytes())
    if filename.exists():
        return
    source = raw / (k + ".zip")
    with TemporaryDirectory(dir=dst) as td, zipfile.ZipFile(source) as z:
        pdb = member(z, k + ".pdb", rec["pdb_sha"], 3000000)
        pp = Path(td) / "original.pdb"
        pp.write_bytes(pdb)
        with md.formats.PDBTrajectoryFile(str(pp), "r", standard_names=False) as f:
            top = f.topology
            ca = [a.index for a in top.atoms if a.name == "CA"]
        fields = dict(
            pdb_bytes=np.frombuffer(pdb, "u1"),
            pdb_indices=np.asarray(ca),
            pdb_atoms=top.n_atoms,
        )
        for r, t in enumerate(rec["replicas"], 1):
            name = f"{k}_R{r}.xtc"
            data = member(z, name, t["xtc_sha"], 85000000)
            fn = Path(td) / name
            fn.write_bytes(data)
            with md.formats.XTCTrajectoryFile(str(fn), "r") as f:
                coords, times, steps = f.read()[:3]
            # Preserve every bit of the float32 coordinate output. Byte planes, no rounding.
            sub = np.ascontiguousarray(coords[:, ca, :].transpose(1, 2, 0))
            if sub.dtype != np.dtype("<f4"):
                raise ValueError("Expected float32 LE")
            fields[f"xyz{r}"] = (
                sub.view("u1").reshape(sub.shape + (4,)).transpose(3, 0, 1, 2).copy()
            )
            fields[f"time{r}"] = times
            fields[f"step{r}"] = steps
            fields[f"header{r}"] = headers(data)
            fields[f"natom{r}"] = coords.shape[1]
            fields[f"xtcsha{r}"] = sha(data)
        fields.update(
            mdtraj=md.__version__,
            numpy=np.__version__,
            python=platform.python_version(),
            zipsha=sha(source.read_bytes()),
        )
        tmp = Path(td) / "converted.npz"
        np.savez_compressed(tmp, **fields)
        tmp.rename(filename)
    print(k, filename.stat().st_size, "bytes converted", flush=True)


if __name__ == "__main__":
    obs, raw, dst = map(Path, sys.argv[1:4])
    dst.mkdir(exist_ok=True)
    ids = json.loads((obs / "collection.json").read_bytes())["accepted"]
    remain = ids.copy()
    t0 = time.time()
    while remain:
        for k in remain.copy():
            if (raw / (k + ".zip")).exists():
                convert(obs, raw, dst, k)
                remain.remove(k)
        if not remain or "--wait" not in sys.argv:
            break
        if time.time() - t0 > 1200:
            break
        time.sleep(3)
    if remain:
        raise RuntimeError("Not yet available: " + str(remain))
