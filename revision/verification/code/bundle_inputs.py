"""Create transfer files for an empty Colab runtime; read only the required inputs.
Usage: python bundle_inputs.py PATH_TO_EVIDENCE INTERCHANGE_DIR NEW_OUTPUT_DIR
If used in the author's workspace, keep the pre-release sources in the current directory.
"""

from pathlib import Path
import sys, zipfile, json, hashlib
from run_checks import SCRIPTS


def bundle(evidence, converted, out):
    code = Path(__file__).resolve().parent
    archived = evidence / "verification/sealed"
    if not archived.is_dir():
        archived = code / "sealed"
    obs = evidence / "extension/obs96"
    out.mkdir(parents=True, exist_ok=False)
    ids = json.loads((obs / "collection.json").read_bytes())["accepted"]
    assert len(set(ids)) == len(ids) == 37
    blocks = []

    def writezip(name, pairs):
        target = out / name
        with zipfile.ZipFile(
            target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5
        ) as z:
            for path, arc in pairs:
                if path.is_symlink() or not path.is_file():
                    raise FileNotFoundError(path)
                z.write(
                    path,
                    arc,
                    compress_type=zipfile.ZIP_STORED
                    if path.suffix == ".npz"
                    else zipfile.ZIP_DEFLATED,
                )
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
        blocks.append(
            (
                name,
                hashlib.sha256(target.read_bytes()).hexdigest(),
                target.stat().st_size,
            )
        )
        print(*blocks[-1], flush=True)

    base = [(code / s, s) for s in SCRIPTS]
    for s in [
        "audit/final.json",
        "manifests/split.json",
        "tables/final/primary.csv",
        "tables/final/entry_scores.csv",
    ]:
        base.append((archived / s, "sealed/" + s))
    for s in ["native.csv", "matched_grid.csv", "sparse.csv"]:
        base.append((evidence / "v2/results" / s, "results/" + s))
    base.append((evidence / "historical/ns_by_entry.csv", "historical/ns_by_entry.csv"))
    for s in (
        ["collection.json", "split.csv"]
        + [k + ".json" for k in ids]
        + ["signals/" + k + ".npz" for k in ids]
    ):
        base.append((obs / s, "obs96/" + s))
    writezip("BTMA_check_inputs.zip", base)
    if str(converted) != "-":
        for j in range(0, len(ids), 8):
            writezip(
                "BTMA_read_%d.zip" % (1 + j // 8),
                [
                    (converted / (k + ".npz"), "interchange/" + k + ".npz")
                    for k in ids[j : j + 8]
                ],
            )
    (out / "transfer.json").write_text(json.dumps(blocks, indent=2))


if __name__ == "__main__":
    bundle(*map(Path, sys.argv[1:]))
