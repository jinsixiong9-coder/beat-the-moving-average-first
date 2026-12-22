"""Post hoc percentile interval for the fixed 1 ns M9_L1 ensemble vs W1.

Input is the private locked30.csv from verification/code/check_sealed.py.
Only aggregates go to stdout. This later request was NOT part of PLAN.md.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


# The archive uses G01,...,G21 in the filtered order of split.json:components.
SCORES_SHA256 = 'a2f4e3827175a0e75e832aac4662157897330f5436dc698fda4be454cc1edce8'
SEED = 20261222
REPLICATES = 20_000


def resample(groups, seed, replicates):
    """Whole components with replacement. Each occurrence carries all its chains."""
    totals = np.array([sum(g) for g in groups], dtype=np.float64)
    sizes = np.array([len(g) for g in groups])
    if not len(groups) or sizes.min() == 0 or not np.isfinite(totals).all():
        raise ValueError('Empty or invalid component')
    draws = np.random.default_rng(seed).integers(len(groups), size=(replicates, len(groups)))
    # In particular, do not divide by 30 or average unweighted component means.
    return totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)


def summary(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SCORES_SHA256:
        raise ValueError('Expected the verified 30-chain CSV (original bytes, LF)')
    rows = sorted(csv.DictReader(io.StringIO(raw.decode())), key=lambda r: r['chain'])
    if len(rows) != 30 or len({r['chain'] for r in rows}) != 30:
        raise ValueError('Invalid locked panel')
    a = np.array([float(r['mae_A']) for r in rows])
    b = np.array([float(r['w1_A']) for r in rows])
    if not (np.isfinite(a).all() and np.isfinite(b).all() and (a >= 0).all() and (b > 0).all()):
        raise ValueError('Invalid errors')
    gains = 100 * (1 - a / b)
    groups = {f'G{i:02d}': [] for i in range(1, 22)}
    for row, gain in zip(rows, gains, strict=True):
        if abs(gain - float(row['gain_pct'])) > 1e-12:
            raise ValueError('Stored gain differs from its MAE ratio')
        groups[row['component']].append(gain)
    boot = resample(list(groups.values()), SEED, REPLICATES)
    low, high = np.percentile(boot, [2.5, 97.5], method='linear')
    return {
        'analysis': 'post hoc, after inspection of the locked results; fixed fits',
        'contrast': 'locked M9_L1 ensemble vs W1, native grid, 1000 ps, stride 1',
        'scores_sha256': SCORES_SHA256, 'numpy': np.__version__,
        'generator': 'numpy.random.default_rng (PCG64)', 'seed': SEED,
        'resamples': REPLICATES, 'components_per_draw': len(groups),
        'resampling': 'whole components with replacement in G01-G21 order; mean over drawn chains with multiplicity',
        'n': len(rows), 'wins': int((a < b).sum()), 'ties': int((a == b).sum()),
        'mae_A': float(a.mean()), 'reference_mae_A': float(b.mean()),
        'mean_gain_pct': float(gains.mean()), 'median_gain_pct': float(np.median(gains)),
        'percentile_method': 'linear', 'p2.5_pct': float(low), 'p97.5_pct': float(high),
        'retrained': False,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', type=Path, help='private locked30.csv')
    print(json.dumps(summary(parser.parse_args().scores), indent=2, allow_nan=False))
