"""Drive-only persistence and provenance; importing this file performs no I/O on Drive."""

import csv
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CFG = json.loads((HERE / "config.json").read_text())
ROOT = Path(CFG["root"])
META = ROOT / "manifests"


def ensure(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
        + "\n"
    ).encode()


def read(p):
    return json.loads(p.read_bytes())


def put(p, data, *, replace=False):
    """One writer per run; immutable unless explicitly writing a progress journal."""
    ensure(p.is_relative_to(ROOT), "unexpected destination")
    p.parent.mkdir(parents=True, exist_ok=True)
    if not replace and p.exists():
        ensure(sha(p) == digest(data), f"artifact conflict: {p}")
        return
    tmp = p.with_name("." + p.name + "." + uuid.uuid4().hex + ".part")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def save(p, obj, **kw):
    put(p, encode(obj), **kw)


def save_csv(p, rows):
    rows = list(rows)
    ensure(rows, f"empty table {p}")
    s = io.StringIO(newline="")
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    put(p, s.getvalue().encode())


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def clean_revision():
    tip = git("rev-parse", "HEAD")
    ensure(not git("status", "--porcelain"), "dirty tree")
    ensure(
        git("rev-parse", "origin/" + CFG["branch"]) == tip, "not at fetched remote tip"
    )
    git("merge-base", "--is-ancestor", CFG["protocol"], tip)
    ensure(
        not git("diff", "--name-only", CFG["protocol"], "--", "v2/PROTOCOL.md"),
        "protocol changed",
    )
    ensure(
        not git("diff", "--name-only", CFG["legacy"], "--", ".", ":(exclude)v2/**"),
        "legacy tree changed",
    )
    return tip


def runtime():
    import importlib.util

    ensure(
        Path("/content/drive/MyDrive").is_dir()
        and os.path.ismount("/content/drive")
        and importlib.util.find_spec("google.colab") is not None,
        "requires Colab and a mounted Drive",
    )
    import torch

    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    return dict(
        git=clean_revision(),
        gpu=gpu,
        cuda=torch.version.cuda,
        torch=str(torch.__version__),
        python=platform.python_version(),
        protocol=CFG["protocol"],
        config=sha(HERE / "config.json"),
    )


@contextmanager
def run(stage):
    info = runtime()
    start = time.monotonic()
    log = (
        ROOT / "logs" / (now().replace(":", "-") + "-" + uuid.uuid4().hex[:8] + ".json")
    )
    info.update(stage=stage, started=now(), status="started", argv=sys.argv[1:])
    save(log, info)
    print(
        "START",
        stage,
        info["git"],
        info["gpu"],
        info["cuda"],
        info["torch"],
        flush=True,
    )
    try:
        ensure(info["gpu"], "No GPU: progress retained, switch runtime to GPU")
        versions = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "pip",
                "list",
                "--format=freeze",
                "--disable-pip-version-check",
            ]
        )
        # pip list, not pip freeze: never log authenticated index URLs or VCS paths.
        ensure(b"://" not in versions, "unexpected package list")
        info["environment"] = digest(versions)
        put(ROOT / "environment" / (digest(versions) + ".txt"), versions)
        yield info
        info["status"] = "complete"
    except BaseException as exc:
        info.update(status="interrupted", error_type=type(exc).__name__)
        raise
    finally:
        info.update(finished=now(), wall_seconds=time.monotonic() - start)
        save(log, info, replace=True)
        print("END", stage, info["status"], round(info["wall_seconds"], 2), flush=True)


def fetch(url, dest, *, kind=None, expected=None):
    """HTTP Range + durable partial file. Never append a full 200 or a mismatched range."""
    import zipfile

    import requests

    dest.parent.mkdir(exist_ok=True, parents=True)
    part = dest.with_name(dest.name + ".part")
    receipt = dest.with_name(dest.name + ".source.json")
    if receipt.exists():
        rec = read(receipt)
        ensure(
            rec["url"] == url and dest.is_file() and dest.stat().st_size == rec["size"],
            f"source mismatch {dest}",
        )
        ensure(
            not expected or rec["sha256"] == expected, f"digest mismatch: {dest.name}"
        )
        return rec

    def finish(file):
        ensure(file.stat().st_size > 0, "empty download")
        if kind == "zip":
            if not zipfile.is_zipfile(file):
                raise ValueError("invalid ZIP")
        if kind == "h5":
            with file.open("rb") as f:
                if f.read(8) != b"\x89HDF\r\n\x1a\n":
                    raise ValueError("invalid HDF5")
        fingerprint = sha(file)
        if expected and fingerprint != expected:
            raise ValueError("source digest mismatch")
        if file != dest:
            os.replace(file, dest)
        rec = dict(url=url, sha256=fingerprint, size=dest.stat().st_size, utc=now())
        save(receipt, rec)
        return rec

    if dest.exists():
        return finish(dest)
    for attempt in range(7):
        n = part.stat().st_size if part.exists() else 0
        headers = {
            "Accept-Encoding": "identity",
            "User-Agent": "BeatMA-Research/2 (academic analysis)",
        }
        if n:
            headers["Range"] = f"bytes={n}-"
        try:
            with requests.get(
                url, headers=headers, stream=True, timeout=(30, 240)
            ) as r:
                if r.status_code == 416 and n:
                    if r.headers.get("Content-Range") == f"bytes */{n}":
                        return finish(part)
                    part.unlink()
                    continue
                r.raise_for_status()
                ensure(r.status_code in (200, 206), "unexpected response")
                if r.status_code == 206:
                    m = re.fullmatch(
                        r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", "")
                    )
                    ensure(m and int(m[1]) == n, "invalid resume offset")
                    total = int(m[3])
                else:
                    n = 0
                    total = (
                        int(r.headers.get("Content-Length", "0"))
                        if not r.headers.get("Content-Encoding")
                        else 0
                    )
                with part.open("ab" if n else "wb") as f:
                    for piece in r.iter_content(4 << 20):
                        f.write(piece)
                    f.flush()
                    os.fsync(f.fileno())
                if total and part.stat().st_size != total:
                    raise requests.exceptions.ChunkedEncodingError("incomplete")
            return finish(part)
        except (requests.RequestException, ValueError) as exc:
            if isinstance(exc, ValueError) and part.exists():
                part.unlink()
            if attempt == 6:
                raise RuntimeError(
                    f"Download failed for {dest.name}: {type(exc).__name__}; rerun to resume"
                ) from None
            time.sleep(min(120, 3 * 2**attempt))
    raise RuntimeError(f"Cannot resume {dest.name}")
