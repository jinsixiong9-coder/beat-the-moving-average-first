"""Colab-only training. This module has no interface for test-based model selection."""

import importlib.util
import io
import os
import time
from functools import lru_cache

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from scipy.optimize import minimize

from common import (
    CFG,
    HERE,
    META,
    REPO,
    ROOT,
    digest,
    encode,
    ensure,
    git,
    put,
    read,
    save,
    sha,
)
from design import (
    CLASSIC,
    CORE,
    FIXED,
    NETWORKS,
    SEEDS,
    arms,
    collect,
    grid,
    inputs,
    npz,
    role_ids,
    standard,
)

_spec = importlib.util.spec_from_file_location(
    "frozen_networks", REPO / "analysis/legacy/models.py"
)
_arch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_arch)
initials = _arch.initials


def configure():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    ensure(torch.cuda.is_available(), "CUDA required")


def path(scheme, q, arm):
    return ROOT / "fits" / scheme / str(q) / arm


@lru_cache(None)
def signature(scheme, q):
    tr, va, _ = role_ids(scheme, q)
    # Bind resumed arms to executable code, roles and signals, not unrelated documentation edits.
    code = {
        f.name: sha(f)
        for f in [
            HERE / "config.json",
            HERE / "design.py",
            HERE / "fit.py",
            REPO / "analysis/legacy/models.py",
        ]
    }
    return digest(
        encode(
            dict(
                scheme=scheme,
                fold=q,
                train=tr,
                val=va,
                split=sha(META / "split.json"),
                code=code,
            )
        )
    )


def selection(scheme, q, arm, verify=False):
    folder = path(scheme, q, arm)
    doc = read(folder / "selected.json")
    ensure(
        doc["signature"] == signature(scheme, q) and doc["arm"] == arm,
        "stale selection",
    )
    if arm in NETWORKS:
        grid0 = doc["grid"]
        ensure(
            [(v["lr"], v["epoch"]) for v in grid0]
            == [(r, e) for r in CFG["rates"] for e in CFG["epochs"]],
            "bad validation grid",
        )
        ensure(
            all(
                np.isfinite(v["mae"])
                and abs(v["mae"] - np.mean(v["horizons"])) < 1.0e-12
                for v in grid0
            ),
            "bad validation MAE",
        )
        ensure(
            doc["best"] == min(grid0, key=lambda x: x["mae"]), "not validation minimum"
        )
    if verify:
        for name, h in doc["files"].items():
            ensure(sha(folder / name) == h, "changed model: " + str(folder / name))
    return doc


def simplex(s, y, absolute):
    x = np.ascontiguousarray(s.reshape(-1, s.shape[-1]), dtype=np.float64)
    y = y.reshape(-1)
    n = x.shape[-1]
    if absolute:
        X = torch.as_tensor(x, dtype=torch.float64, device="cuda")
        Y = torch.as_tensor(y, dtype=torch.float64, device="cuda")

        def obj(w):
            r = X @ torch.as_tensor(w, device="cuda") - Y
            sm = torch.sqrt(r.square() + 1.0e-12)
            return sm.mean().item(), ((r / sm) @ X / len(X)).cpu().numpy()
    else:
        g = x.T @ x / len(x)
        p = x.T @ y / len(x)

        def obj(w):
            return 0.5 * w @ g @ w - w @ p, g @ w - p

    result = minimize(
        obj,
        np.ones(n) / n,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[
            dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(n))
        ],
        options=dict(ftol=1e-14, maxiter=1200 if absolute else 500),
    )
    ensure(result.success, "simplex optimization failure: " + result.message)
    w = np.maximum(0, result.x)
    w /= w.sum()
    _, grad = obj(w)
    gap = max(0.0, float(w @ grad - grad.min()))
    bound = gap + (1e-6 if absolute else 0.0)
    ensure(
        bound < (3e-6 if absolute else 5e-6) and abs(w.sum() - 1) < 1.0e-10,
        "unverified weight fit",
    )
    return w, dict(
        gap=gap,
        training_bound=bound,
        iterations=int(result.nit),
        train_mae=float(np.abs(x @ w - y).mean()),
    )


def linear(x, mu, sd, delta):
    design = ((x - mu) / sd).reshape(len(x), -1)
    return np.column_stack((np.ones(len(x)), design[:, :-3] if delta else design))


def classic(tr, va, arm, scheme):
    widths, h = grid(scheme)
    if arm in FIXED:
        return {}, {}
    y = tr["y"] - tr["level"][:, None]
    if arm == "Long":
        val = va["y"] - va["level"][:, None]
        err = np.stack(
            [
                np.abs(val - va["s"][:, None, :, j]).mean((0, 2))
                for j in range(len(widths))
            ]
        )
        idx = err.argmin(0)
        return dict(idx=idx), dict(
            widths=[widths[i] for i in idx], validation=err.tolist()
        )
    if arm in ("VAR", "DVAR"):
        mu, sd = standard(tr["x"])
        z = linear(tr["x"], mu, sd, arm == "DVAR")
        b, _, r, _ = np.linalg.lstsq(z, y.reshape(len(z), -1), rcond=None)
        ensure(r == z.shape[1], "rank deficient VAR")
        return dict(mu=mu, sd=sd, b=b), dict(rank=int(r))
    ensure(arm in ("Mix4", "W1", "W2"), "bad baseline")
    s = tr["s"][:, :, : 4 if arm == "Mix4" else 9]
    w, cert = zip(*(simplex(s, y[:, j], arm == "W1") for j in range(len(h))))
    return dict(weights=np.stack(w, axis=1)), dict(
        certificates=cert, weights=[a.tolist() for a in w]
    )


def classic_predict(e, arm, params):
    level = e["level"][:, None]
    if arm in ("Hold", "Mean12", "Equal"):
        value = {
            "Hold": level,
            "Mean12": e["base"][:, None],
            "Equal": level + e["s"].mean(-1)[:, None],
        }[arm]
        return np.broadcast_to(value, e["y"].shape)
    if arm == "Long":
        return level + e["s"][:, :, params["idx"]].transpose(0, 2, 1)
    if arm in ("VAR", "DVAR"):
        z = linear(e["x"], params["mu"], params["sd"], arm == "DVAR")
        return level + (z @ params["b"]).reshape(e["y"].shape)
    w = params["weights"]
    return level + (e["s"][:, :, : len(w)] @ w).transpose(0, 2, 1)


def network(arm, seed, scheme):
    ensure(arm in NETWORKS, "unknown neural arm")
    if arm == "M_raw501":
        torch.manual_seed(seed)
        n = torch.nn
        model = n.Sequential(
            n.Linear(1500, 46), n.SiLU(), n.Linear(46, 65), n.SiLU(), n.Linear(65, 9)
        )
        ensure(sum(p.numel() for p in model.parameters()) == 72695, "raw model size")
    else:
        model = initials(arm[0], seed)
        if scheme == "coarse":
            if arm[0] == "M":
                model.layers[-1] = torch.nn.Linear(65, 6)
            else:
                model.head = torch.nn.Linear(16, 6)
        if arm == "P9_log":
            pos = torch.tensor(
                [11, 10, 9] + [np.log2(w) for w in grid(scheme)[0][:0:-1]],
                dtype=torch.float64,
            )
            phase = pos[:, None] * 10000.0 ** (
                -torch.arange(8, dtype=torch.float64) / 8
            )
            pe = torch.stack([phase.sin(), phase.cos()], -1).flatten(1)
            model.pe.copy_(((pe - pe.mean(0)) * 0.5).float())
    return model.cuda()


@torch.inference_mode()
def infer(model, x):
    model.eval()
    return (
        torch.cat([model(b) for b in x.split(2048)])
        .cpu()
        .numpy()
        .astype(np.float64)
        .reshape(len(x), -1, 3)
    )


def train_seed(scheme, q, arm, lr, seed, x, y):
    folder = path(scheme, q, arm)
    prefix = f"rate{lr:g}/seed{seed}"
    checkpoint = {e: folder / prefix / f"epoch{e}.pt" for e in CFG["epochs"]}
    marker = folder / prefix / "finished.json"
    identity = dict(signature=signature(scheme, q), arm=arm, seed=seed, lr=lr)
    if marker.exists():
        rec = read(marker)
        ensure(
            rec["key"] == identity
            and all(sha(p) == rec["hashes"][str(e)] for e, p in checkpoint.items()),
            "seed conflict",
        )
        return checkpoint
    net = network(arm, seed, scheme)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.05 * lr)
    rng = torch.Generator().manual_seed(seed)
    prev = 0
    elapsed = 0.0
    for e, p in checkpoint.items():
        if not p.exists():
            break
        job = torch.load(p, map_location="cpu", weights_only=True)
        ensure(
            job["key"] == identity and job["epoch"] == e,
            "cannot resume another setting",
        )
        net.load_state_dict(job["state"])
        opt.load_state_dict(job["optimizer"])
        sch.load_state_dict(job["schedule"])
        rng.set_state(job["rng"])
        prev = e
        elapsed = job["wall"]
    start = time.monotonic()
    for ep in range(prev + 1, 13):
        net.train()
        for idx in torch.randperm(len(x), generator=rng).cuda().split(CFG["batch"]):
            opt.zero_grad(set_to_none=True)
            r = net(x[idx]) - y[idx]
            loss = (r.abs() if arm.endswith("_L1") else r.square()).mean()
            loss.backward()
            opt.step()
        sch.step()
        if ep in checkpoint:
            torch.cuda.synchronize()
            ensure(torch.isfinite(loss).item(), "nonfinite fit")
            buf = io.BytesIO()
            torch.save(
                dict(
                    key=identity,
                    epoch=ep,
                    state=net.state_dict(),
                    optimizer=opt.state_dict(),
                    schedule=sch.state_dict(),
                    rng=rng.get_state(),
                    wall=elapsed + time.monotonic() - start,
                ),
                buf,
            )
            put(checkpoint[ep], buf.getvalue())
    save(
        marker,
        dict(key=identity, hashes={str(e): sha(p) for e, p in checkpoint.items()}),
    )
    return checkpoint


def load_net(p, arm, seed, scheme):
    state = torch.load(p, map_location="cpu", weights_only=True)
    ensure(
        state["key"]["seed"] == seed and state["key"]["arm"] == arm, "wrong seed/arm"
    )
    model = network(arm, seed, scheme)
    model.load_state_dict(state["state"])
    return model


def neural(tr, va, arm, scheme, q):
    folder = path(scheme, q, arm)
    x, (mu, sd) = inputs(tr, arm)
    x = torch.as_tensor(x, device="cuda")
    y = torch.as_tensor(
        (tr["y"] - tr["base"][:, None]).reshape(len(x), -1),
        device="cuda",
        dtype=torch.float32,
    )
    v = torch.as_tensor(inputs(va, arm, (mu, sd))[0], device="cuda")
    grid0 = []
    for lr in CFG["rates"]:
        jobs = {s: train_seed(scheme, q, arm, lr, s, x, y) for s in SEEDS}
        for epoch in CFG["epochs"]:
            hats = []
            for s in SEEDS:
                net = load_net(jobs[s][epoch], arm, s, scheme)
                hats.append(infer(net, v))
                del net
            err = np.abs(va["y"] - (np.mean(hats, axis=0) + va["base"][:, None])).mean(
                (0, 2)
            )
            ensure(np.isfinite(err).all(), "nonfinite validation")
            grid0.append(
                dict(
                    lr=lr,
                    epoch=epoch,
                    mae=float(err.mean()),
                    horizons=err.tolist(),
                    files={
                        str(s): str(jobs[s][epoch].relative_to(folder)) for s in SEEDS
                    },
                )
            )
    best = min(grid0, key=lambda z: z["mae"])
    return dict(mu=mu, sd=sd), dict(grid=grid0, best=best)


def fit_fold(scheme, q, which):
    ensure(
        not (ROOT / "release/started.json").exists(),
        "holdout release has begun, no more fitting",
    )
    todo = []
    for arm in which:
        ensure(arm in arms(scheme), "arm not prespecified")
        if (path(scheme, q, arm) / "selected.json").exists():
            selection(scheme, q, arm, True)
        else:
            todo.append(arm)
    if not todo:
        return
    data = None
    for arm in todo:
        start = time.monotonic()
        folder = path(scheme, q, arm)
        if data is None or arm == "M_raw501":
            data = [collect(scheme, q, r, arm == "M_raw501") for r in ("train", "val")]
        if arm in CLASSIC:
            arrays, doc = classic(*data, arm, scheme)
        else:
            arrays, doc = neural(*data, arm, scheme, q)
        if arrays:
            npz(folder / "parameters.npz", **arrays)
        files = {
            str(p.relative_to(folder)): sha(p)
            for p in folder.rglob("*")
            if p.is_file() and p.suffix in (".pt", ".npz")
        }
        save(
            folder / "selected.json",
            dict(
                doc,
                arm=arm,
                signature=signature(scheme, q),
                files=files,
                wall_seconds=time.monotonic() - start,
                git=git("rev-parse", "HEAD"),
            ),
        )
        print(
            "selected",
            scheme,
            q,
            arm,
            round(time.monotonic() - start, 2),
            "s",
            flush=True,
        )


def all_fits(scheme, primary=False):
    configure()
    if scheme == "public":
        from design import checked_split

        if not checked_split()["public"]["usable"]:
            print(
                "Public comparison not estimable: at least one empty role", flush=True
            )
            return
    for q in range(1 if scheme == "public" else 4):
        fit_fold(scheme, q, CORE if primary else arms(scheme))
