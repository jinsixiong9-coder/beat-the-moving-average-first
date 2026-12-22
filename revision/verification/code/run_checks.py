"""Run two self-contained read-only checks on the unpacked inputs. No external connections."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess, sys, time, zipfile
from datetime import datetime, timezone

SCRIPTS = ["check_sealed.py", "reconcile.py", "trajectory_check.py", "run_checks.py"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def launch(mode, source, dest):
    source = source.resolve(strict=True)
    dest = dest.resolve()
    if dest.is_relative_to(source) or dest.exists():
        raise ValueError("Destination must be new and outside inputs")
    dest.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    print("Runtime GPU:", gpu, flush=True)
    receipt = dict(
        began_utc=datetime.now(timezone.utc).isoformat(),
        gpu=gpu,
        python=platform.python_version(),
        mode=mode,
        code={s: sha(source / s) for s in SCRIPTS},
    )
    for part, prog in [("scores", "reconcile.py"), ("geometry", "trajectory_check.py")]:
        if mode not in (part, "both"):
            continue
        start = time.monotonic()
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-u",
                str(source / prog),
                str(source),
                str(dest / part),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        (dest / f"{part}.log").write_text(proc.stdout)
        if proc.returncode:
            print(proc.stdout[-1600:])
            raise RuntimeError("Stopped: " + part)
        receipt[part + "_seconds"] = time.monotonic() - start
        if part == "scores":
            for name in ("posthoc.json", "tables_check.json"):
                print((dest / part / name).read_text(), flush=True)
        else:
            print((dest / part / "summary.json").read_text(), flush=True)
    files = sorted(
        p
        for p in dest.rglob("*")
        if p.is_file() and p.suffix in (".json", ".csv", ".log")
    )
    receipt.update(
        finished_utc=datetime.now(timezone.utc).isoformat(),
        output={str(p.relative_to(dest)): sha(p) for p in files},
    )
    rec = dest / "receipt.json"
    rec.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    compressed = dest.with_suffix(".zip")
    with zipfile.ZipFile(compressed, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in files + [rec]:
            z.write(p, p.relative_to(dest))
    with zipfile.ZipFile(compressed) as z:
        if z.testzip() is not None:
            raise RuntimeError("Output archive error")
    print(
        "EXPORT",
        compressed.name,
        compressed.stat().st_size,
        sha(compressed),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["scores", "geometry", "both"])
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    a = ap.parse_args()
    launch(a.mode, a.source, a.destination)
