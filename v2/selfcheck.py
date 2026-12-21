"""Colab-only synthetic regression tests. Never loads new trajectory or locked data."""

import tempfile
from pathlib import Path

import numpy as np

from check_all import check_legacy, compare, legacy_rows, summarize
from cohort import Reject, parse, project, quotas
from common import ROOT, ensure, save_csv
from design import SEEDS, examples, grid, inputs
from fit import classic_predict, configure, network, simplex
from splits import mmseqs, strict_split


def selfcheck():
    configure()
    # Eleven ordered C-alpha points: thirds have sizes 4,4,3. Centroids are 6,22,36 Å.
    xyz = np.zeros((1, 11, 3))
    xyz[0, :, 0] = 4 * np.arange(11)
    np.testing.assert_array_equal(project(xyz), [[16.0, 14.0, 30.0]])
    ensure(
        quotas({"1": [1, 2, 3], "2": [1, 2]}, 4) == {"1": 2, "2": 2},
        "largest remainder",
    )
    example = dict(
        PDB="1abc_A",
        sequence="A" * 45,
        length="45",
        CATH_ID="1.2.3.4",
        UniProt="A00001",
    )
    ensure(parse(example)["topologies"] == ["1.2.3"], "CATH topology")
    try:
        parse(dict(example, CATH_ID="-"))
    except Reject:
        pass
    else:
        raise RuntimeError("unannotated chain accepted")
    rng = np.random.default_rng(73)
    seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=130))
    hits = mmseqs({"alpha": seq, "beta": seq, "gamma": seq[::-1]})
    ensure(any(a != b for a, b, *_ in hits["hits"]), "no duplicate detected")
    entries = {
        str(i): dict(stratum="1", topologies=[str(i // 2)], uniprot=[])
        for i in range(150)
    }
    match = dict(groups=[[k, k] for k in entries], hits=[["0", "2"]])
    split = strict_split(entries, match)
    ensure(
        any({"0", "1", "2", "3"} <= set(part) for part in split["bins"].values()),
        "transitive grouping",
    )
    for scheme, n in [("strict", 10000), ("coarse", 100)]:
        d = rng.normal(50.0, 1.0, size=(1, n, 3))
        e = examples(d, scheme, fit=True, raw=scheme == "strict")
        w, h = grid(scheme)
        t = max(w) - 1
        np.testing.assert_array_equal(e["y"][0], d[0, t + h])
        np.testing.assert_allclose(e["base"][0], d[0, t - 11 : t + 1].mean(0))
        for j, width in enumerate(w):
            np.testing.assert_allclose(
                e["s"][0, :, j], d[0, t + 1 - width : t + 1].mean(0) - d[0, t]
            )
        changed = d.copy()
        changed[:, t + 1 :] += 19
        future = examples(changed, scheme, True, raw=scheme == "strict")
        for k in e.keys() - {"y"}:
            np.testing.assert_array_equal(e[k][0], future[k][0])
        for a in ("M9_L1", "P9"):
            v, _ = inputs(e, a)
            ensure(not v[:, [0, 1, 2, 11]].any(), "padding")
            net = network(a, SEEDS[0], scheme)
            from fit import torch

            ensure(
                net(torch.as_tensor(v[:2], device="cuda")).shape == (2, len(h) * 3),
                "head size",
            )
        if scheme == "strict":
            ensure(not inputs(e, "M0")[0][:, 11].any(), "delta current")
            np.testing.assert_allclose(e["raw"][0], d[0, :500] - d[0, 500], rtol=1e-6)
        idx = np.full(len(h), w.index(12))
        np.testing.assert_allclose(
            classic_predict(e, "Long", dict(idx=idx)), classic_predict(e, "Mean12", {})
        )
        for absolute in (True, False):
            weights, _ = simplex(e["s"], e["y"][:, 0] - e["level"], absolute)
            ensure(weights.min() >= 0 and abs(weights.sum() - 1) < 1e-10, "simplex")
    check_legacy(summarize(list(legacy_rows())))
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        p = Path(tmp) / "tolerance.csv"
        save_csv(p, [dict(mae_A=1.0)])
        compare([dict(mae_A=1.0 + 0.9e-6)], p)
        try:
            compare([dict(mae_A=1.0 + 1.1e-6)], p)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("audit accepted out-of-tolerance error")
    print(
        "Synthetic invariants, MMseqs2 smoke test, archived transfer references and tolerance checks passed.",
        flush=True,
    )
