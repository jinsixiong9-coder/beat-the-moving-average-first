"""Three geometric observables. Use python -u experiment.py on the same Colab VM as collect.py."""

import os

os.environ.update(
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from collect import PLAN_SHA, R, S, env, save, sha, stamp, writecsv
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn

AMEND = "e5638332ba188acc88a56ddebccb25fbe6f1a1e5f070b39417a857ce0c9cabbb"
W = (1, 2, 3, 5, 7, 12, 17, 26, 51)
H = (1, 10, 50)
Z = (11, 29, 47)
EPS = 1e-6
out = R / "experiments"
out.mkdir(exist_ok=True)


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return sha(p.read_bytes())


def units(obs):
    return 10.0 if obs == "Q" else 1.0


def load(ids, obs):
    a = []
    for k in ids:
        p = S / (k + ".npz")
        info = read(R / (k + ".json"))
        assert info["ok"] and digest(p) == info["signal_sha"]
        with np.load(p, allow_pickle=False) as arr:
            a.append(arr[obs])
    return np.concatenate(a) * units(obs)


def features(d):
    assert d.shape[1] == 999
    t = np.arange(50, 949)
    c = d.shape[2]
    cs = np.pad(d.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    w = np.stack([(cs[:, t + 1] - cs[:, t + 1 - n]) / n for n in W], 2)
    w[:, :, 0] = d[:, t]
    y = np.stack([d[:, t + h] for h in H], 2)
    return w.reshape(-1, 9, c), y.reshape(-1, 3, c)


def dev(w):
    return w[:, 8:0:-1] - w[:, :1]


def flat(d):
    return d.reshape(len(d), -1)


def affx(w):
    return np.column_stack([np.ones(len(w)), flat(dev(w))])


def stdx(w, mu, sd):
    return np.pad(flat((dev(w) - mu) / sd), ((0, 0), (w.shape[-1] * 4, 0)))


def simplex(w, y, l1):
    x = (w - w[:, :1]).transpose(0, 2, 1).reshape(-1, 9).copy()
    v = (y - w[:, 0]).ravel()
    if l1:
        X = torch.as_tensor(x, device="cuda")
        Y = torch.as_tensor(v, device="cuda")

        def obj(b):
            r = X @ torch.as_tensor(b, device="cuda") - Y
            f = (r * r + EPS**2).sqrt()
            return f.mean().item(), (X.T @ (r / f) / len(r)).cpu().numpy()
    else:
        g = x.T @ x / len(v)
        u = x.T @ v / len(v)

        def obj(b):
            return (0.5 * b @ g @ b - b @ u, g @ b - u)

    fit = minimize(
        obj,
        np.ones(9) / 9,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 9,
        constraints={
            "type": "eq",
            "fun": lambda b: b.sum() - 1,
            "jac": lambda b: np.ones(9),
        },
        options={"ftol": 1e-14, "maxiter": 1500},
    )
    b = np.maximum(fit.x, 0.0)
    b /= b.sum()
    _, grad = obj(b)
    bound = float(b @ grad - grad.min()) + (EPS if l1 else 0.0)
    assert fit.success and bound < (3e-6 if l1 else 5e-6), (fit.message, bound)
    return b, dict(bound=bound, iterations=int(fit.nit))


def affine(w, y):
    x = affx(w)
    n = len(x)
    q, r = np.linalg.qr(x, mode="reduced")
    assert np.linalg.matrix_rank(r) == r.shape[0]
    z = np.asfortranarray(q * np.sqrt(n))
    target = flat(y - w[:, 5:6])
    beta = z.T @ target / n
    checks = []
    for j, v in enumerate(target.T):

        def obj(b):
            e = z @ b - v
            f = np.sqrt(e**2 + EPS**2)
            return f.mean(), z.T @ (e / f) / n

        fit = minimize(
            obj,
            beta[:, j],
            method="BFGS",
            jac=True,
            options={"gtol": 2e-6, "maxiter": 600},
        )
        b = fit.x.copy()
        for step in range(50):
            e = z @ b - v
            f = np.sqrt(e * e + EPS**2)
            g = z.T @ (e / f) / n
            if np.abs(g).max() < 1e-10:
                break
            hessian = (z.T * (EPS**2 / f**3)) @ z / n
            direction = np.linalg.solve(hessian + 1e-14 * np.eye(len(b)), g)
            for power in range(40):
                rate = 0.5**power
                new = b - rate * direction
                if obj(new)[0] <= f.mean() - 1e-4 * rate * (direction @ g) + 1e-15:
                    b = new
                    break
            else:
                break
        beta[:, j] = b
        e = z @ b - v
        p = e / np.sqrt(e**2 + EPS**2)
        p -= q @ (q.T @ p)
        p /= max(1.0, np.abs(p).max())
        gap = np.abs(e).mean() + p @ v / n
        orth = np.abs(x.T @ p).max() / n
        assert -1e-9 < gap < 1e-5 and orth < 1e-9, (j, gap, orth)
        checks.append(
            dict(
                output=j,
                steps=step,
                gap=float(gap),
                orth=float(orth),
                bfgs_status=int(fit.status),
            )
        )
    return np.linalg.solve(r, beta * np.sqrt(n)), checks


def neural(w, y, v, t, mu, sd, single):
    x = torch.tensor(stdx(w, mu, sd), dtype=torch.float32, device="cuda")
    xv = torch.tensor(stdx(v, mu, sd), dtype=torch.float32, device="cuda")
    pick = slice(1, 2) if single else slice(None)
    target = flat(y[:, pick] - w[:, 5:6])
    truth = flat(t[:, pick] - v[:, 5:6])
    yt = torch.tensor(target, dtype=torch.float32, device="cuda")
    best = None
    record = []
    for lr in (0.001, 0.003):
        bank = {3: [], 6: [], 12: []}
        preds = {3: [], 6: [], 12: []}
        for seed in Z:
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(x.shape[1], 46),
                nn.SiLU(),
                nn.Linear(46, 65),
                nn.SiLU(),
                nn.Linear(65, yt.shape[1]),
            ).cuda()
            opt = torch.optim.AdamW(
                net.parameters(), lr=lr, weight_decay=0.01, fused=True
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, 12, eta_min=0.05 * lr
            )
            for ep in range(1, 13):
                for ii in torch.randperm(len(x), generator=rng).cuda().split(1024):
                    opt.zero_grad(set_to_none=True)
                    loss = (net(x[ii]) - yt[ii]).abs().mean()
                    loss.backward()
                    opt.step()
                sched.step()
                if ep in bank:
                    with torch.no_grad():
                        preds[ep].append(net(xv).double().cpu().numpy())
                    bank[ep].append(
                        {
                            k: a.detach().cpu().numpy().copy()
                            for k, a in net.state_dict().items()
                        }
                    )
        for ep in bank:
            mae = float(np.abs(np.mean(preds[ep], 0) - truth).mean())
            assert np.isfinite(mae)
            record.append(dict(lr=lr, epoch=ep, mae=mae))
            if best is None or mae < best["mae"]:
                best = record[-1]
                best_weights = {
                    k: np.stack([i[k] for i in bank[ep]]) for k in bank[ep][0]
                }
    return best_weights, dict(best=best, grid=record)


def train(folder, tr, va, obs):
    w, y = features(load(tr, obs))
    v, t = features(load(va, obs))
    mu = dev(w).mean((0, 1))
    sd = dev(w).std((0, 1))
    assert sd.min() > 0
    sel = np.abs(v[:, None] - t[:, :, None]).mean((0, 3)).argmin(1)
    rec = dict(selected=[W[a] for a in sel])
    b = dict(mu=mu, sd=sd, sel=sel)
    for name in ["W1", "W2"]:
        pats = [simplex(w, y[:, j], name == "W1") for j in range(3)]
        b[name] = np.stack([p[0] for p in pats])
        rec[name] = [p[1] for p in pats]
    b["Affine"], rec["Affine"] = affine(w, y)
    for name in ["MLP", "Single"]:
        weights, rec[name] = neural(w, y, v, t, mu, sd, name == "Single")
        b.update({name + k: a for k, a in weights.items()})
    np.savez_compressed(folder / (obs + ".npz"), **b)
    save(folder / (obs + ".json"), rec)
    print(
        "validation",
        folder.name,
        obs,
        rec["MLP"]["best"],
        rec["Single"]["best"],
        stamp(),
        flush=True,
    )


def network(x, b, name):
    pred = []
    for j in range(3):
        z = x
        for ix in (0, 2, 4):
            z = (
                z @ b[f"{name}{ix}.weight"][j].astype(float).T
                + b[f"{name}{ix}.bias"][j]
            )
            if ix != 4:
                z = z * expit(z)
        pred.append(z)
    return np.mean(pred, axis=0)


def predict(w, b):
    outp = {
        k: np.repeat(v, 3, axis=1)
        for k, v in [
            ("Hold", w[:, :1]),
            ("Mean12", w[:, 5:6]),
            ("Equal", w.mean(1, keepdims=True)),
        ]
    }
    outp["Long"] = w[:, b["sel"]]
    for name in ["W1", "W2"]:
        outp[name] = np.einsum("nwc,hw->nhc", w, b[name])
    outp["Affine"] = (affx(w) @ b["Affine"]).reshape(len(w), 3, -1) + w[:, 5:6]
    x = stdx(w, b["mu"], b["sd"])
    for name in ["MLP", "Single"]:
        outp[name] = (
            network(x, b, name).reshape(len(w), 3 if name == "MLP" else 1, -1)
            + w[:, 5:6]
        )
    return outp


def score(folder, ids, obs):
    with np.load(folder / (obs + ".npz"), allow_pickle=False) as f:
        b = dict(f)
    rows = []
    for k in ids:
        w, y = features(load([k], obs))
        pred = predict(w, b)
        for name, p in pred.items():
            hs = [10] if name == "Single" else H
            truth = y[:, 1:2] if name == "Single" else y
            assert p.shape == truth.shape and np.isfinite(p).all()
            a = np.abs(p - truth).reshape(3, 899, len(hs), -1) / units(obs)
            for stride in (1, 101):
                e = a[:, ::stride].mean((1, 3))
                for i, h in enumerate(hs):
                    rows.append(
                        dict(
                            fold=folder.name,
                            id=k,
                            obs=obs,
                            ps=h * 100,
                            model=name,
                            stride=stride,
                            mae=e[:, i].mean(),
                            r1=e[0, i],
                            r2=e[1, i],
                            r3=e[2, i],
                        )
                    )
    return rows


def summ(g, idx):
    a = (g.sum() - g) / (len(g) - 1)
    lo, hi = np.percentile(g[idx].mean(1), [2.5, 97.5])
    return dict(
        n=len(g),
        mean=g.mean(),
        median=np.median(g),
        wins=int((g > 0).sum()),
        ties=int((g == 0).sum()),
        loo_min=a.min(),
        loo_max=a.max(),
        p025=lo,
        p975=hi,
    )


def summarize(rows):
    result = []
    pairs = []
    gap = []
    for panel in ("holdout", "rotating"):
        rr = [r for r in rows if panel == "rotating" or r["fold"] == "f0"]
        ids = sorted(set(r["id"] for r in rr))
        lookup = {
            (r["id"], r["obs"], int(r["ps"]), r["model"], int(r["stride"])): float(
                r["mae"]
            )
            for r in rr
        }
        assert len(lookup) == len(rr) == len(ids) * 3 * 2 * 25
        idx = np.random.default_rng(20261222).integers(len(ids), size=(20000, len(ids)))
        for stride in (1, 101):
            for h in (100, 1000, 5000):
                byobs = {}
                for obs in "CPQ":
                    ms = [
                        "MLP",
                        "Affine",
                        "W1",
                        "W2",
                        "Hold",
                        "Equal",
                        "Mean12",
                        "Long",
                    ] + (["Single"] if h == 1000 else [])
                    E = {
                        m: np.array([lookup[(k, obs, h, m, stride)] for k in ids])
                        for m in ms
                    }
                    for m, ref in (
                        [("MLP", i) for i in ms if i != "MLP"]
                        + [(i, "W1") for i in ms if i not in ("MLP", "W1")]
                        + [("W1", "Mean12"), ("W1", "W2")]
                    ):
                        assert E[ref].min() > 0
                        g = 100 * (1 - E[m] / E[ref])
                        key = dict(
                            panel=panel, obs=obs, stride=stride, ps=h, model=m, ref=ref
                        )
                        result.append(
                            dict(
                                **key,
                                **summ(g, idx),
                                mae=E[m].mean(),
                                ref_mae=E[ref].mean(),
                                gap=(E[ref] - E[m]).mean(),
                            )
                        )
                        if m == "MLP" and ref == "W1":
                            byobs[obs] = g
                            pairs.extend(
                                dict(**key, id=k, gain=g[j]) for j, k in enumerate(ids)
                            )
                for u, v in [("P", "C"), ("Q", "C"), ("Q", "P")]:
                    gap.append(
                        dict(
                            panel=panel,
                            stride=stride,
                            ps=h,
                            contrast=u + " minus " + v,
                            **summ(byobs[u] - byobs[v], idx),
                        )
                    )
    writecsv(R / "summary.csv", result)
    writecsv(R / "paired.csv", pairs)
    writecsv(R / "differences.csv", gap)
    return result


def run():
    assert __debug__
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("BEGIN", env(), flush=True)
    begin = time.monotonic()
    col = read(R / "collection.json")
    sample = read(R / "sampling.json")
    assert col["code"] == digest(Path("collect.py")) and sample["plan_sha"] == PLAN_SHA
    assert (
        digest(R / "split.csv")
        == "41bf07115ad33d20bf400b8d0e78d285b4936c69f226c79800a9ac6ac31aba4e"
    )
    code = digest(Path(__file__))
    valid = set(col["accepted"])
    assert valid.isdisjoint(sample["prior_atlas"])
    if not (R / "settings.json").exists():
        save(
            R / "settings.json",
            dict(
                **env(),
                code=code,
                plan=PLAN_SHA,
                amendment=AMEND,
                widths=W,
                steps=H,
                seeds=Z,
                collection=digest(R / "collection.json"),
            ),
        )
    assert read(R / "settings.json")["code"] == code
    allrows = []
    alltest = []
    for j, (ts, vs) in enumerate([((4, 5), 3), ((0, 1), 5), ((2, 3), 1)]):
        folder = out / f"f{j}"
        folder.mkdir(exist_ok=True)
        tab = {"train": [], "val": [], "test": []}
        for row in sample["split"]:
            if row["id"] not in valid:
                continue
            ix = (row["rank"] - 1) % 6
            role = "test" if ix in ts else "val" if ix == vs else "train"
            if j == 0:
                assert row["role"].startswith(role)
            tab[role].append(row["id"])
        tr, va, te = tab.values()
        alltest += te
        assert set(tr).isdisjoint(va + te) and set(te).isdisjoint(va)
        save(folder / "roles.json", tab)
        if not (folder / "freeze.json").exists():
            for obs in "CPQ":
                if not (folder / (obs + ".json")).exists():
                    train(folder, tr, va, obs)
            files = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
            save(
                folder / "freeze.json",
                dict(
                    utc=stamp(),
                    files=files,
                    code=code,
                    manifest=digest(R / "settings.json"),
                ),
            )
        lock = read(folder / "freeze.json")
        assert lock["code"] == code and all(
            digest(folder / p) == h for p, h in lock["files"].items()
        )
        scores = folder / "scores.csv"
        if not scores.exists():
            score_rows = [a for obs in "CPQ" for a in score(folder, te, obs)]
            writecsv(scores, score_rows)
            save(
                folder / "sealed.json",
                dict(
                    utc=stamp(),
                    scores=digest(scores),
                    freeze=digest(folder / "freeze.json"),
                ),
            )
        assert read(folder / "sealed.json")["scores"] == digest(scores)
        with scores.open() as f:
            allrows.extend(csv.DictReader(f))
        print("SEALED", j, len(te), stamp(), flush=True)
    assert len(alltest) == len(set(alltest)) and set(alltest) == valid
    result = summarize(allrows)
    print(
        "SCORES COMPLETE",
        len(allrows),
        len(result),
        stamp(),
        "seconds:",
        round(time.monotonic() - begin, 2),
        flush=True,
    )
    for r in result:
        if (
            r["stride"] == 1
            and r["ps"] == 1000
            and r["model"] == "MLP"
            and r["ref"] == "W1"
        ):
            print(r["panel"], r["obs"], r["n"], r["mean"], r["wins"])


if __name__ == "__main__":
    run()
