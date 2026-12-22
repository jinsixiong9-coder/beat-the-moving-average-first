"""Verify A and the 37-chain private inputs. This module never imports training code."""

import argparse
import io
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from posthoc_common import (
    HERE, REPO, PLAN_COMMIT, PLAN_SHA256, ORIGINAL_SEEDS, V2_COMMIT, apart,
    checked_root, digest, encoded, plan_gate, primary_gate, publish, read, require, sha,
)

EXT = REPO / 'revision/extension'
RECEIPTS = {
    'receipt.json': 'fb4dbace9caeed79a10a9a462df03bcaccb9202d99b5b28aad3be94232f877fa',
    'receipt_influence.json': '558f31b0163f2ae48c437a4d6dc9abf229213c155b9ac3dec2e71f51fea08908',
}
F0 = 'obs96/experiments/f0/'
FIXED = [F0 + name for name in ('roles.json', 'freeze.json', 'sealed.json')] + [
    'obs96/settings.json', 'obs96/collection.json', 'influence/plan.json', 'influence/freeze.json',
]
SOURCES = ('experiment.py', 'collect.py', 'influence.py', 'certified_resume.py')


def verify_a(folder, v2=None):
    rec = read(folder / 'receipt.json')
    expected = dict(analysis='posthoc_locked_cpu', status='ensemble_reproduced_and_seeds_scored',
                    plan_commit=PLAN_COMMIT, plan_sha256=PLAN_SHA256, pinned_v2=V2_COMMIT,
                    verified_chain_manifests=30, verified_forecasts=120, horizon_ps=1000,
                    stride=1, fold_counts=[8, 8, 7, 7], seeds=list(ORIGINAL_SEEDS), cpu_only=True,
                    scorer_sha256=sha(HERE / 'score_locked.py'))
    for key, value in expected.items():
        require(rec[key] == value, f'CPU receipt mismatch: {key}')
    primary_gate(rec['reproduced'])
    require(rec['files_sha256'] == {k: sha(folder / k) for k in ('summary.csv', 'per_chain.csv')},
            'Missing or modified A results')
    if v2 is not None:
        for name, key in [('release/freeze.json', 'release_freeze_sha256'),
                          ('release/completed.json', 'release_completed_sha256'),
                          ('manifests/split.json', 'split_sha256')]:
            require(sha(v2 / name) == rec[key], f'Drive/A mismatch: {name}')
    return sha(folder / 'receipt.json')


def verify(root):
    import numpy as np
    files, original = dict(RECEIPTS), {}
    for name, signed in RECEIPTS.items():
        require(sha(root / name) == signed, f'Unexpected private archive receipt: {name}')
        original.update(read(root / name)['digests'])

    def check(name):
        require(sha(root / name) == original[name], f'Archive file mismatch: {name}')
        files[name] = original[name]

    for name in FIXED:
        check(name)
    for name in SOURCES:
        require(sha(EXT / name) == original[name], f'Extension code mismatch: {name}')
    roles = read(root / F0 / 'roles.json')
    plan = read(root / 'influence/plan.json')
    f0 = read(root / F0 / 'freeze.json')
    settings = read(root / 'obs96/settings.json')
    collection = read(root / 'obs96/collection.json')
    require(plan['original'] == read(root / F0 / 'sealed.json')
            and plan['original']['freeze'] == files[F0 + 'freeze.json']
            and f0['files']['roles.json'] == files[F0 + 'roles.json']
            and f0['manifest'] == files['obs96/settings.json']
            and f0['code'] == settings['code'] == original['experiment.py']
            and settings['collection'] == files['obs96/collection.json']
            and collection['code'] == original['collect.py']
            and plan['code'] == original['influence.py']
            and read(root / 'influence/freeze.json')['inputs']['plan.json'] == files['influence/plan.json'],
            'Original f0 and influence seals disagree')
    require(settings['seeds'] == list(ORIGINAL_SEEDS) and settings['steps'] == [1, 10, 50]
            and settings['widths'] == [1, 2, 3, 5, 7, 12, 17, 26, 51], 'Unexpected grid')
    ids = []
    for role, count in [('train', 19), ('val', 6), ('test', 12)]:
        require(roles[role] == plan[role] and len(roles[role]) == count, f'Unexpected {role}')
        ids += roles[role]
    require(len(set(ids)) == 37 and set(ids) == set(collection['accepted']), 'Unexpected chain list')
    for key in ids:
        info, name = f'obs96/{key}.json', f'obs96/signals/{key}.npz'
        check(info)
        check(name)
        d = read(root / info)
        require(d['id'] == key and d['ok'] and d['signal_sha'] == files[name], f'Bad signal: {key}')
        with np.load(root / name, allow_pickle=False) as z:
            for obs, dim in [('C', 3), ('P', 3), ('Q', 1)]:
                a = z[obs]
                require(a.shape == (3, 999, dim) and a.dtype == np.float64 and np.isfinite(a).all(),
                        f'Invalid {obs} array: {key}')
    return roles, files


def stage(archive, scratch):
    """Unpack only a bounded private input bundle, never old fits or scores."""
    root = scratch / 'inputs'
    if archive.is_dir():
        roles, files = verify(archive)
        for name in files:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archive / name, root / name)
    else:
        with ZipFile(archive) as z:
            require(len(z.infolist()) == 83 and sum(f.file_size for f in z.infolist()) < 20_000_000,
                    'Expected the minimal 37-chain ZIP created by inputs.py')
            for item in z.infolist():
                p = root / item.filename
                require(p.resolve().is_relative_to(root) and not item.is_dir(), 'Unsafe archive entry')
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open('xb') as f:
                    f.write(z.read(item))
    roles, files = verify(root)
    return root, roles, digest(encoded(files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--extension', type=Path, required=True, help='Private extension directory')
    p.add_argument('--a', type=Path, required=True, help='A result directory')
    p.add_argument('--pack', type=Path, help='Optional new private input ZIP; do not publish')
    args = p.parse_args()
    plan_gate()
    verify_a(args.a)
    root = checked_root(args.extension)
    roles, files = verify(root)
    print('Verified A, ordered f0 split', {k: len(v) for k, v in roles.items()},
          'input fingerprint', digest(encoded(files)))
    if args.pack:
        target = apart(args.pack, root, args.a)
        require(not target.exists(), 'Refusing to replace an existing file')
        buf = io.BytesIO()
        with ZipFile(buf, 'w', compression=ZIP_DEFLATED) as z:
            for name in sorted(files):
                z.writestr(name, (root / name).read_bytes())
        print('Private ZIP:', len(files), 'files, SHA-256', publish(target, buf.getvalue()))


if __name__ == '__main__':
    main()
