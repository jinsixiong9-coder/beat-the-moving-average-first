"""Fetch the fixed public inputs; no user data or third-party code is downloaded."""

import concurrent.futures, json, hashlib, zipfile, re, subprocess, sys, time
from pathlib import Path

BASE = "https://www.dsimb.inserm.fr/ATLAS/api/ATLAS/analysis/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def member(z, name, pin, limit):
    if z.namelist().count(name) != 1 or not 0 < z.getinfo(name).file_size < limit:
        raise ValueError(name)
    b = z.read(name)
    if sha(b) != pin:
        raise ValueError("Source member changed: " + name)
    return b


def check(out, rec):
    k = rec["id"]
    with zipfile.ZipFile(out) as z:
        member(z, k + ".pdb", rec["pdb_sha"], 3000000)
        for j, t in enumerate(rec["replicas"], 1):
            member(z, f"{k}_R{j}.xtc", t["xtc_sha"], 85000000)


def fetch(obs, dest, k):
    if not re.fullmatch(r"[a-z0-9]{4}_[A-Za-z0-9]", k):
        raise ValueError(k)
    rec = json.loads((obs / (k + ".json")).read_bytes())
    url = BASE + k
    if (
        not rec["ok"]
        or rec["id"] != k
        or rec["url"] != url
        or len(rec["replicas"]) != 3
    ):
        raise ValueError(k)
    out = dest / (k + ".zip")
    tmp = out.with_suffix(".part")
    if not out.exists():
        for attempt in range(3):
            p = subprocess.run(
                [
                    "curl",
                    "-sSfL",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--max-time",
                    "160",
                    "--max-filesize",
                    "160000000",
                    "--connect-timeout",
                    "20",
                    url,
                    "-o",
                    str(tmp),
                ]
            )
            if p.returncode == 0 and zipfile.is_zipfile(tmp):
                break
            time.sleep(2**attempt)
        else:
            raise RuntimeError("download failed: " + k)
        check(tmp, rec)
        tmp.rename(out)
    else:
        check(out, rec)
    print(k, out.stat().st_size, "all four member hashes OK", flush=True)


if __name__ == "__main__":
    obs, dest = map(Path, sys.argv[1:])
    dest.mkdir(exist_ok=True)
    ids = json.loads((obs / "collection.json").read_bytes())["accepted"]
    assert len(set(ids)) == len(ids) == 37
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda k: fetch(obs, dest, k), ids))
