"""Inference and one-way lock transaction. No aggregate score during locked inference."""

import io
import os
import time
from functools import lru_cache

import numpy as np

from common import (
    CFG,
    HERE,
    META,
    ROOT,
    clean_revision,
    digest,
    encode,
    ensure,
    now,
    put,
    read,
    save,
    sha,
)
from design import (
    CORE,
    FIXED,
    NETWORKS,
    SEEDS,
    arms,
    checked_split,
    distances,
    examples,
    inputs,
    origins,
    panel,
    role_ids,
)
from fit import classic_predict, configure, infer, load_net, path, selection, torch

RELEASE = ROOT / "release"
PRED = ROOT / "forecasts"
SETTINGS = {
    "open": "strict",
    "published": "public",
    "matched": "coarse",
    "external": "coarse",
    "locked": "strict",
}


def targets(label):
    scheme = SETTINGS[label]
    if scheme == "public" and not checked_split()["public"]["usable"]:
        return
    for q in range(1 if scheme == "public" else 4):
        if label == "external":
            ids = sorted(panel("mdcath"))
        elif label == "locked":
            ids = checked_split()["bins"]["locked" + str(q)]
        else:
            ids = role_ids(scheme, q)[2]
        for k in ids:
            yield q, k


def exclusive(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as f:
        f.write(encode(obj))
        f.flush()
        os.fsync(f.fileno())


@lru_cache(256)
def model_info(scheme, q, arm):
    folder = path(scheme, q, arm)
    doc = selection(scheme, q, arm, True)
    params = {}
    if arm not in FIXED:
        with np.load(folder / "parameters.npz", allow_pickle=False) as z:
            params = dict(z)
    return doc, params, sha(folder / "selected.json")


@lru_cache(64)
def predictor(scheme, q, arm, s):
    doc, _, _ = model_info(scheme, q, arm)
    p = path(scheme, q, arm) / doc["best"]["files"][str(s)]
    return load_net(p, arm, s, scheme)


def keys(arm):
    return SEEDS if arm in NETWORKS else ("fixed",)


def folder_for(label, q, k):
    return PRED / label / str(q) / k


def expected_key(label, q, k, arm, s):
    scheme = SETTINGS[label]
    db = "mdcath" if label == "external" else "atlas"
    return dict(
        label=label,
        fold=q,
        id=k,
        arm=arm,
        seed=s,
        selection=model_info(scheme, q, arm)[2],
        signal=panel(db)[k]["signal"],
        split=split_hash(),
    )


@lru_cache(None)
def split_hash():
    return sha(META / "split.json")


def read_prediction(p, key, shape):
    with np.load(p, allow_pickle=False) as ar:
        ensure(
            ar["key"].item() == digest(encode(key)),
            "forecast metadata mismatch: " + str(p),
        )
        hat = ar["forecast"]
        ensure(hat.shape == shape and np.isfinite(hat).all(), "forecast size/values")
        ensure(ar["sha"].item() == digest(hat.tobytes()), "forecast checksum")
        return hat


def entry(label, q, k, which, release_key=None):
    scheme = SETTINGS[label]
    db = "mdcath" if label == "external" else "atlas"
    if label == "locked":
        ensure(
            release_key
            and read(RELEASE / "started.json")["freeze"] == release_key
            and not (RELEASE / "completed.json").exists(),
            "no active release",
        )
    else:
        ensure(not (RELEASE / "started.json").exists(), "no post-unlock forecasting")
    folder = folder_for(label, q, k)
    d = distances(scheme, db, k)
    t = origins(scheme, d.shape[1])
    shape = (
        len(d),
        len(t),
        len(CFG["coarse" if scheme == "coarse" else "native"]["ps"]),
        3,
    )
    e = None
    hashes = {}
    for arm in which:
        _, params, _ = model_info(scheme, q, arm)
        x = None
        for s in keys(arm):
            key = expected_key(label, q, k, arm, s)
            out = folder / f"{arm}_{s}.npz"
            if out.exists():
                read_prediction(out, key, shape)
            else:
                if e is None:
                    e = examples(d, scheme, False, "M_raw501" in which)
                if arm in NETWORKS and x is None:
                    z, _ = inputs(e, arm, (params["mu"], params["sd"]))
                    x = torch.as_tensor(z, device="cuda")
                if arm in NETWORKS:
                    net = predictor(scheme, q, arm, s)
                if label == "locked":
                    # An interrupted, uncommitted inference is *not* silently repeated.
                    exclusive(
                        out.with_suffix(".claim"),
                        dict(key=key, freeze=release_key, utc=now()),
                    )
                if arm in NETWORKS:
                    hat = e["base"][:, None] + infer(net, x)
                else:
                    hat = classic_predict(e, arm, params)
                hat = np.ascontiguousarray(hat.reshape(shape), dtype=np.float64)
                ensure(np.isfinite(hat).all(), "nonfinite forecast")
                buf = io.BytesIO()
                np.savez_compressed(
                    buf,
                    forecast=hat,
                    key=digest(encode(key)),
                    sha=digest(hat.tobytes()),
                )
                put(out, buf.getvalue())
            hashes[out.name] = sha(out)
    save(folder / ("core.json" if tuple(which) == CORE else "manifest.json"), hashes)


def predict(label, primary=False):
    ensure(
        label != "locked" and (not primary or label == "open"),
        "use release transaction",
    )
    configure()
    which = CORE if primary else arms(SETTINGS[label])
    for q, k in targets(label):
        entry(label, q, k, which)
        print("forecast", label, q, k, flush=True)


def inventory():
    out = {}
    for name in (
        "atlas.json",
        "mdcath.json",
        "sampling.json",
        "mdcath_plan.json",
        "split.json",
        "mmseqs.json",
        "mdcath_release.json",
    ):
        out["manifests/" + name] = sha(META / name)
    for db in ["atlas", "mdcath"]:
        for k, r in panel(db).items():
            p = ROOT / "signals" / db / (k + ".npy")
            ensure(sha(p) == r["signal"], "input changed")
            out[str(p.relative_to(ROOT))] = r["signal"]
    for scheme in ("strict", "public", "coarse"):
        if scheme == "public" and not checked_split()["public"]["usable"]:
            continue
        for q in range(1 if scheme == "public" else 4):
            for arm in arms(scheme):
                doc = selection(scheme, q, arm, True)
                folder = path(scheme, q, arm)
                for fn, h in doc["files"].items():
                    out[str((folder / fn).relative_to(ROOT))] = h
                out[str((folder / "selected.json").relative_to(ROOT))] = sha(
                    folder / "selected.json"
                )
    for label in ["open", "published", "matched", "external"]:
        expected = {f"{a}_{s}.npz" for a in arms(SETTINGS[label]) for s in keys(a)}
        for q, k in targets(label):
            p = folder_for(label, q, k) / "manifest.json"
            ensure(set(read(p)) == expected, "incomplete exploratory forecasts")
            out[str(p.relative_to(ROOT))] = sha(p)
    return out


def release(info):
    configure()
    ensure(
        not (RELEASE / "completed.json").exists(),
        "locked assessment already completed; use check_all.py",
    )
    revision = clean_revision()
    ensure(info["git"] == revision, "revision mismatch")
    pre = read(ROOT / "audit/prelock.json")
    ensure(
        pre["revision"] == revision
        and pre["status"] == "verified"
        and pre["split"] == split_hash(),
        "prelock audit must pass on current revision",
    )
    inventory_now = inventory()
    ensure(
        digest(encode(inventory_now)) == pre["inventory_digest"]
        and pre["validation"]["counts"]["seed_checkpoints"] > 0,
        "prelock evidence does not match current inputs",
    )
    pre_manifests = {
        str(folder_for(lab, q, k).relative_to(ROOT)): sha(
            folder_for(lab, q, k) / "manifest.json"
        )
        for lab in ("open", "published", "matched", "external")
        for q, k in targets(lab)
    }
    ensure(
        pre["manifest_digest"] == digest(encode(pre_manifests)),
        "prelock forecasts changed after audit",
    )
    ensure(
        all(sha(ROOT / "tables/prelock" / n) == h for n, h in pre["tables"].items()),
        "prelock tables changed",
    )
    frozen = dict(
        protocol=CFG["protocol"],
        revision=revision,
        settings=CFG,
        inputs=inventory_now,
        code={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        audit=sha(ROOT / "audit/prelock.json"),
        jobs=list(targets("locked")),
        environment=info["environment"],
        gpu=info["gpu"],
        cuda=info["cuda"],
        torch=info["torch"],
    )
    save(RELEASE / "freeze.json", frozen)
    key = sha(RELEASE / "freeze.json")
    start = RELEASE / "started.json"
    if start.exists():
        ensure(read(start)["freeze"] == key, "cannot change frozen run")
    else:
        ensure(not (PRED / "locked").exists(), "earlier locked output exists")
        exclusive(
            start, dict(utc=now(), git=revision, protocol=CFG["protocol"], freeze=key)
        )
    print("LOCKED TRANSACTION", read(start)["utc"], revision, key, flush=True)
    begin = time.monotonic()
    manifests = {}
    for q, k in targets("locked"):
        entry("locked", q, k, arms("strict"), key)
        manifests[k] = sha(folder_for("locked", q, k) / "manifest.json")
    exclusive(
        RELEASE / "completed.json",
        dict(
            utc=now(),
            git=revision,
            freeze=key,
            manifests=manifests,
            final_session_s=time.monotonic() - begin,
        ),
    )
    print("LOCKED ASSESSMENT COMPLETE", len(manifests), revision, flush=True)
