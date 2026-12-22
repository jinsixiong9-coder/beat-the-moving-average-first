"""Read-only input checks and output helpers shared by the post hoc entry points."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PLAN_COMMIT = "d14b8f15c2faa60fcc3b09d3218d85006d8441f1"
PLAN_SHA256 = "db168ec124afa9e9943bea949dcb8c2c3134b86520643d0f135e7f6b9e1046cd"
V2_COMMIT = "9168826613190387605e8a0fcd454a2b951a649f"
BASE_COMMIT = "d85a4973374de0156dbfe676891e652aef71dd49"
DRIVE = Path("/content/drive/MyDrive")
V2_DEFAULT = DRIVE / "beat-ma-v2"
ORIGINAL_SEEDS = (11, 29, 47)
PRIMARY = {
    "n": 30,
    "wins": 27,
    "ties": 0,
    "mean_gain_pct": 0.3276448683996096,
    "mae_A": 0.2868509472093946,
    "reference_mae_A": 0.28768219891507596,
}
PRIMARY_TOL = 1e-10


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(cwd, *args):
    return subprocess.run(
        ["git", "-C", str(cwd), *args], capture_output=True, check=True, text=True,
    ).stdout.strip()


def plan_gate():
    path = "revision/posthoc/PLAN.md"
    require(sha(HERE / "PLAN.md") == PLAN_SHA256, "PLAN.md changed")
    git(REPO, "merge-base", "--is-ancestor", PLAN_COMMIT, "HEAD")
    require(not git(REPO, "diff", "--name-only", "HEAD", "--", path), "Dirty PLAN.md")
    require(
        git(REPO, "log", "-1", "--format=%H", "--", path) == PLAN_COMMIT,
        "PLAN.md history changed after its original commit",
    )


def v2_reference(checkout):
    require(checkout.resolve() != REPO, "Use a separate v2 checkout")
    require(git(checkout, "rev-parse", "HEAD") == V2_COMMIT, "Wrong v2 revision")
    require(not git(checkout, "diff", "--name-only", "HEAD", "--", "v2"), "Dirty pinned v2")
    return checkout / "v2"


def checked_root(path):
    """Fail without creating or (re)mounting anything."""
    path = path.resolve(strict=True)
    with os.scandir(path) as entries:
        require(next(entries, None) is not None, f"Empty input: {path}")
    return path


def apart(output, *inputs):
    output = output.resolve()
    for path in (REPO, *inputs):
        path = path.resolve()
        require(
            not (output.is_relative_to(path) or path.is_relative_to(output)),
            f"Output and protected path overlap: {output} / {path}",
        )
    return output


def read(path):
    def reject_dup(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"Duplicate JSON keys in {path}")
        return obj

    return json.loads(path.read_bytes(), object_pairs_hook=reject_dup)


def encoded(obj):
    # v2/common.py:encode definition; used to verify archived forecast keys.
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def csv_bytes(rows, fields=None):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if fields is None else fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def publish(path, raw):
    """Single writer: same-directory atomic rename; no replacement of existing output."""
    if path.exists():
        require(path.read_bytes() == raw, f"Not overwriting changed/conflicting output: {path}")
        return digest(raw)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.pending")
    try:
        with pending.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        require(not path.exists(), f"Output concurrently created: {path}")
        os.rename(pending, path)
        require(sha(path) == digest(raw), f"Persistence verification failed: {path}")
    finally:
        pending.unlink(missing_ok=True)
    return digest(raw)


def primary_gate(row):
    failures = []
    for k, target in PRIMARY.items():
        x = row[k]
        # Explicit finiteness comes from this comparison: NaN fails <=.
        ok = x == target if type(target) is int else abs(x - target) <= PRIMARY_TOL
        if not ok:
            failures.append(f"{k} expected {target!r}, saw {x!r}")
    require(not failures, "Ensemble reproduction failed; stop: " + "; ".join(failures))
