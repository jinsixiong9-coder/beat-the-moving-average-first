"""Only newly fitted, frozen L4 models enter the six post hoc comparisons."""

from collections import Counter
import math
import statistics

import numpy as np

from posthoc_common import ORIGINAL_SEEDS, csv_bytes, require

OBS = 'CPQ'
REFS = ('W1', 'W2')
MODELS = (*REFS, 'MLP')
NEW_SEEDS = [tuple(100 * i + j for j in (1, 2, 3)) for i in range(1, 11)]


def design(train):
    require(len(train) == len(set(train)) == 19, 'Need exactly 19 distinct training chains')
    cases = [('original', '', ORIGINAL_SEEDS)]
    cases += [('delete', k, ORIGINAL_SEEDS) for k in train]
    cases += [('new', '', seeds) for seeds in NEW_SEEDS]
    return [dict(key=f'{i:02}_{obs}', arm=arm, obs=obs, removed=k, seeds=list(seeds),
                 train=[x for x in train if x != k])
            for i, (arm, k, seeds) in enumerate(cases) for obs in OBS]


def independent(e, raw, b, n):
    """Float64 GPU direct window means and torch forward pass; no NumPy features."""
    import torch
    import torch.nn.functional as F
    d = torch.tensor(raw, dtype=torch.float64, device='cuda')
    hw = d.unfold(1, 51, 1)[:, :899]
    windows = torch.stack([hw[..., -a:].mean(-1) for a in e.W], 2).reshape(n, 9, -1)
    bt = {k: torch.tensor(a, dtype=torch.float64, device='cuda') for k, a in b.items()}
    g = (windows.flip(1)[:, :8] - windows[:, :1] - bt['mu']) / bt['sd']
    x = F.pad(g.flatten(1), (4 * g.shape[-1], 0))
    preds = []
    for j in range(3):
        a = x
        for layer in (0, 2, 4):
            a = F.linear(a, bt[f'MLP{layer}.weight'][j], bt[f'MLP{layer}.bias'][j])
            if layer != 4:
                a = F.silu(a)
        preds.append(a.reshape(n, 3, -1)[:, 1])
    out = {ref: bt[ref] @ windows for ref in REFS}
    out['MLP'] = torch.stack(preds).mean(0) + windows[:, 5]
    return {name: (pred - d[:, 60:959].reshape_as(pred)).abs().reshape(12, -1).mean(1).cpu().numpy()
            for name, pred in out.items()}


def evaluate(e, job, test, b, best):
    obs = job['obs']
    raw = e.load(test, obs)
    w, y = e.features(raw)
    x = e.stdx(w, b['mu'], b['sd'])
    p = {ref: np.einsum('nwc,w->nc', w, b[ref]) for ref in REFS}
    p['MLP'] = e.network(x, b, 'MLP').reshape(len(w), 3, -1)[:, 1] + w[:, 5]
    err = {k: np.abs(a - y[:, 1]).reshape(12, 3, 899, -1).mean((1, 2, 3)) / e.units(obs)
           for k, a in p.items()}
    gpu = independent(e, raw, b, len(w))
    worst = 0.0
    for model, a in err.items():
        diff = float(np.max(abs(a - gpu[model] / e.units(obs))))
        require(np.isfinite(a).all() and a.min() > 0 and diff < 1e-8,
                f"{job['key']} {model}: invalid MAE or GPU discrepancy {diff!r}")
        worst = max(worst, diff)
    base = dict(key=job['key'], obs=obs, arm=job['arm'], removed=job['removed'],
                seeds='/'.join(map(str, job['seeds'])), n_train=len(job['train']),
                ps=1000, stride=1, lr=best['lr'], epoch=best['epoch'])
    chains = [dict(**base, id=k, **{m: float(a[i]) for m, a in err.items()})
              for i, k in enumerate(test)]
    rows = []
    for ref in REFS:
        g = 100 * (1 - err['MLP'] / err[ref])
        rows.append(dict(**base, ref=ref, gain_pct=float(g.mean()), wins=int((g > 0).sum()),
                         mae=float(err['MLP'].mean()), ref_mae=float(err[ref].mean())))
    return rows, chains, worst


def compare(rows, train):
    """No rounded reference from the manuscript is an input to this function."""
    fields = ('key', 'obs', 'arm', 'removed', 'seeds', 'n_train', 'ref')
    expected = [(j['key'], j['obs'], j['arm'], j['removed'], '/'.join(map(str, j['seeds'])),
                 len(j['train']), ref) for j in design(train) for ref in REFS]
    require(Counter(expected) == Counter(tuple(r[f] for f in fields) for r in rows)
            and all(math.isfinite(r['gain_pct']) for r in rows), 'Invalid L4 panel')
    ranges, deletions = [], []
    for obs in OBS:
        for ref in REFS:
            part = [r for r in rows if r['obs'] == obs and r['ref'] == ref]
            orig, = [r['gain_pct'] for r in part if r['arm'] == 'original']
            full = [r['gain_pct'] for r in part if r['arm'] != 'delete']
            lo, hi = min(full), max(full)
            drop = [r for r in part if r['arm'] == 'delete']
            require(len(full) == 11 and len(drop) == 19, 'Incomplete comparison')
            sides = Counter()
            for r in drop:
                g = r['gain_pct']
                side = 'below' if g < lo else 'above' if g > hi else 'inside'
                sides[side] += 1
                deletions.append(dict(**r, original_pct=orig, shift_pp=g - orig,
                                      minimum_pct=lo, maximum_pct=hi, result=side,
                                      distance_pp=max(0., lo - g, g - hi)))
            ranges.append(dict(obs=obs, ref=ref, original_pct=orig, n_full=len(full),
                               minimum_pct=lo, maximum_pct=hi, width_pp=hi - lo,
                               median_full_pct=statistics.median(full),
                               min_delete_pct=min(r['gain_pct'] for r in drop),
                               max_delete_pct=max(r['gain_pct'] for r in drop),
                               below=sides['below'], inside=sides['inside'], above=sides['above'],
                               below_original=sum(r['gain_pct'] < orig for r in drop),
                               above_original=sum(r['gain_pct'] > orig for r in drop)))
    return ranges, deletions


def against_rounded(ranges):
    paper = dict(C=0.116, P=0.552, Q=0.892)
    return [dict(obs=r['obs'], ref='W1', original_l4_pct=r['original_pct'],
                 paper_rounded_pct=paper[r['obs']], difference_pp=r['original_pct'] - paper[r['obs']])
            for r in ranges if r['ref'] == 'W1']


def tables(rows, chains, train):
    require(len(chains) == len({(r['key'], r['id']) for r in chains}) == 1080,
            'Expected 90 × 12 distinct test-chain records')
    ranges, checks = compare(rows, train)
    outside = [d for d in checks if d['result'] != 'inside']
    return {'fits.csv': csv_bytes(rows), 'by_chain.csv': csv_bytes(chains),
            'ranges.csv': csv_bytes(ranges), 'deletions.csv': csv_bytes(checks),
            'outside.csv': csv_bytes(outside, fields=list(checks[0])),
            'paper_differences.csv': csv_bytes(against_rounded(ranges))}
