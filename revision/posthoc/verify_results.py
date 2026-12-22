"""Read-only verification of the finished B archive. Does not import models or score predictions."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean, median

from inputs import verify_a
from posthoc_common import (
    ORIGINAL_SEEDS, PLAN_SHA256, REPO, plan_gate, read, require, sha,
)


def close(got, want):
    require(abs(float(got) - want) < 1e-10, f'{got} disagrees with {want}')


def keyed(rows, *names):
    by = {tuple(r[n] for n in names): r for r in rows}
    require(len(by) == len(rows), 'Duplicate entries')
    return by


def verify(out, a):
    plan_gate()
    run = read(out / 'run.json')
    receipt = read(out / 'complete.json')
    frozen = read(out / 'fit_freeze.json')
    require(run['plan_sha256'] == PLAN_SHA256 and run['a_receipt_sha256'] == verify_a(a)
            and run['environment'] == receipt['environment'] and run['environment']['gpu'] == 'NVIDIA L4'
            and run['environment']['deterministic'] and not run['environment']['matmul_tf32']
            and not run['environment']['cudnn_tf32'] and run['environment']['torch_threads'] == 2
            and run['horizon_ps'] == 1000 and run['stride'] == 1, 'Run binding failed')
    require(sha(out / 'run.json') == frozen['run_sha256']
            and sha(out / 'fit_freeze.json') == receipt['fit_freeze_sha256']
            and receipt['status'] == 'complete_posthoc_l4' and receipt['validated_maes'] == 3240
            and 0 <= receipt['max_absolute_mae_discrepancy'] < 1e-8, 'Incomplete scoring')
    for name, digest in run['sources'].items():
        require(sha(REPO / 'revision' / name) == digest, f'{name} does not match run')
    expected = {f'{i:02}_{obs}_{m}.npz' for i in range(30) for obs in 'CPQ'
                for m in ('W1', 'W2', 'MLP')}
    require(set(frozen['checkpoint_sha256']) == expected, 'Unexpected checkpoint roster')
    for name, digest in frozen['checkpoint_sha256'].items():
        require(sha(out / 'checkpoints' / name) == digest, f'Changed checkpoint: {name}')
    for name, digest in receipt['files_sha256'].items():
        require(sha(out / name) == digest, f'Changed table: {name}')

    def table(name):
        require(name + '.csv' in receipt['files_sha256'], f'Unbound result: {name}')
        with (out / (name + '.csv')).open(newline='') as f:
            return list(csv.DictReader(f))

    train, test = run['roles']['train'], run['roles']['test']
    require(len(set(train)) == 19 and len(set(test)) == 12 and not set(train) & set(test),
            'Invalid study split')
    seen = keyed(table('by_chain'), 'key', 'id')
    estimates = keyed(table('fits'), 'key', 'ref')
    intervals = keyed(table('ranges'), 'obs', 'ref')
    d = keyed(table('deletions'), 'obs', 'ref', 'removed')
    paper = keyed(table('paper_differences'), 'obs', 'ref')
    outside = keyed(table('outside'), 'obs', 'ref', 'removed')
    require(tuple(map(len, (seen, estimates, intervals, d, paper))) == (1080, 180, 6, 114, 3),
            'Wrong panel size')
    require(len(run['jobs']) == 90, 'Missing fit sets')
    for j in run['jobs']:
        key = j['key']
        i = int(key.split('_')[0])
        seeds = list(ORIGINAL_SEEDS) if i < 20 else [100 * (i - 19) + x for x in (1, 2, 3)]
        dropped = train[i - 1] if 1 <= i <= 19 else ''
        require(j['seeds'] == seeds and j['removed'] == dropped and j['obs'] == key[-1]
                and j['train'] == [k for k in train if k != dropped], 'Changed job definition')
        for ref in ('W1', 'W2'):
            r = estimates[key, ref]
            require(r['seeds'] == '/'.join(map(str, seeds)) and r['ps'] == '1000'
                    and r['stride'] == '1' and r['removed'] == dropped and r['obs'] == key[-1],
                    'Changed fit label')
            data = [(float(seen[key, k]['MLP']), float(seen[key, k][ref])) for k in test]
            require(all(math.isfinite(a + b) and min(a, b) > 0 for a, b in data), 'Bad MAEs')
            close(r['gain_pct'], fmean((b - a) * 100 / b for a, b in data))
            close(r['mae'], fmean(a for a, b in data))
            close(r['ref_mae'], fmean(b for a, b in data))
            require(int(r['wins']) == sum(a < b for a, b in data), 'Win count mismatch')
    expected_out = {}
    for obs in 'CPQ':
        for ref in ('W1', 'W2'):
            values = [float(estimates[f'{i:02}_{obs}', ref]['gain_pct']) for i in range(30)]
            full = [values[0]] + values[20:]
            low, high = min(full), max(full)
            rg = intervals[obs, ref]
            close(rg['original_pct'], values[0])
            close(rg['minimum_pct'], low)
            close(rg['maximum_pct'], high)
            close(rg['median_full_pct'], median(full))
            if ref == 'W1':
                pr = paper[obs, ref]
                rounded = {'C': .116, 'P': .552, 'Q': .892}[obs]
                close(pr['paper_rounded_pct'], rounded)
                close(pr['original_l4_pct'], values[0])
                close(pr['difference_pp'], values[0] - rounded)
            for i, removed in enumerate(train, 1):
                v = values[i]
                k = obs, ref, removed
                row = d[k]
                close(row['gain_pct'], v)
                close(row['shift_pp'], v - values[0])
                close(row['distance_pp'], 0 if low <= v <= high else min(abs(v - low), abs(v - high)))
                require(row['result'] == ('inside' if low <= v <= high else
                                          'above' if v > high else 'below'), 'Wrong range classification')
                if v < low or v > high:
                    expected_out[k] = row
            for side in ('inside', 'below', 'above'):
                require(int(rg[side]) == sum(d[obs, ref, k]['result'] == side for k in train),
                        'Unexpected count')
    require(expected_out == outside, 'Outside list mismatch')
    print('Verified: 270 frozen models, 3,240 MAEs, 180 mean gains, 114 classifications;',
          len(outside), 'outside.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    verify(args.out, args.a)
