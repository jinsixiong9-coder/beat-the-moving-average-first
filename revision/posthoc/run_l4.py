"""Colab L4 only: durable per-model fitting, then sealed 1 ns scoring."""

import argparse
from contextlib import contextmanager
import fcntl
import io
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from posthoc_common import (
    HERE, PLAN_COMMIT, PLAN_SHA256, BASE_COMMIT, DRIVE, V2_DEFAULT, ORIGINAL_SEEDS,
    apart, checked_root, digest, encoded, plan_gate, publish, read, require, sha,
)
from inputs import EXT, SOURCES, stage, verify_a

SETTINGS = dict(CUBLAS_WORKSPACE_CONFIG=':4096:8', OPENBLAS_NUM_THREADS='1',
                OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
FTOL = (1e-14, 1e-15, 1e-16)
OUTPUTS = ('fits.csv', 'by_chain.csv', 'ranges.csv', 'deletions.csv', 'outside.csv',
           'paper_differences.csv')


def hardware():
    import importlib.util
    require(sys.platform == 'linux' and importlib.util.find_spec('google.colab') is not None,
            'Stop: use a Google Colab hosted L4 runtime')
    require(os.path.ismount(DRIVE.parent), 'Stop: Drive is not already mounted; no remount attempted')
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version',
                         '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout
    lines = gpu.strip().splitlines()
    require(len(lines) == 1 and lines[0].split(',')[0].strip() == 'NVIDIA L4',
            f'Stop: exactly one NVIDIA L4 required, observed {gpu.strip()!r}')
    return lines[0].split(',', 1)[1].strip()


def environment(e, driver):
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and torch.cuda.get_device_name() == 'NVIDIA L4', 'PyTorch does not see one NVIDIA L4')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env = e.env()
    del env['utc']
    env.update(cudnn=torch.backends.cudnn.version(), driver=driver,
               capability=list(torch.cuda.get_device_capability()),
               torch_threads=torch.get_num_threads(),
               deterministic=torch.are_deterministic_algorithms_enabled(),
               matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
               cudnn_tf32=torch.backends.cudnn.allow_tf32, env=SETTINGS)
    return env


@contextmanager
def writer(out, recover):
    """Use one live runtime. A persistent guard also fails closed after runtime loss."""
    with Path('/content/.btma-posthoc-writer.lock').open('a+b') as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another post hoc writer is alive in this runtime; do not restart it') from exc
        out.mkdir(exist_ok=True)
        guard = out / 'WRITER'
        if guard.exists():
            owner = read(guard / 'owner.json')
            require(recover == owner['token'],
                    f'Stale or active Drive writer: {owner}. Do not clear while it can still write.')
            # Caller must verify the prior runtime is stopped. Exact token prevents a blind unlock.
            (guard / 'owner.json').unlink()
            guard.rmdir()
        else:
            require(recover is None, 'No stale writer matching the supplied token')
        try:
            guard.mkdir()
        except FileExistsError as exc:
            raise RuntimeError('Drive writer was started concurrently') from exc
        pub = dict(host=socket.gethostname(), pid=os.getpid(), token=uuid4().hex)
        publish(guard / 'owner.json', encoded(pub))
        try:
            yield
        finally:
            require(read(guard / 'owner.json') == pub, 'Drive writer ownership changed')
            (guard / 'owner.json').unlink()
            guard.rmdir()


def certified(e, w, y, model, event):
    """Retry ONLY the original solver's certificate failure, same objective and gate."""
    base = e.minimize
    for tol in FTOL:
        def exact(*args, **kwargs):
            kwargs['options'] = dict(kwargs['options'], ftol=tol)
            return base(*args, **kwargs)

        e.minimize = exact
        try:
            b, rec = e.simplex(w, y, model == 'W1')
        except AssertionError as exc:
            event(dict(utc=e.stamp(), ftol=tol, error=str(exc)))
        else:
            return b, dict(**rec, ftol=tol)
        finally:
            e.minimize = base
    raise RuntimeError(f'{model}: no certified simplex solution; stop without test scoring')


def filename(job, model):
    return f"{job['key']}_{model}.npz"


def checkpoint_bytes(np, binding, b, fit):
    rec = dict(binding=binding, fit=fit, arrays={k: digest(a.tobytes()) for k, a in b.items()})
    buf = io.BytesIO()
    np.savez_compressed(buf, _record=np.frombuffer(encoded(rec), dtype=np.uint8), **b)
    return buf.getvalue()


def open_fit(np, raw, binding):
    import json
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        b = dict(z)
    rec = json.loads(b.pop('_record').tobytes())
    require(rec['binding'] == binding and rec['arrays'] == {k: digest(a.tobytes()) for k, a in b.items()},
            'Unverified checkpoint binding/array digest')
    job, model = binding['job'], binding['model']
    dim = 1 if job['obs'] == 'Q' else 3
    if model == 'MLP':
        sizes = {'mu': (dim,), 'sd': (dim,), 'MLP0.weight': (3, 46, 12 * dim),
                 'MLP0.bias': (3, 46), 'MLP2.weight': (3, 65, 46), 'MLP2.bias': (3, 65),
                 'MLP4.weight': (3, 3 * dim, 65), 'MLP4.bias': (3, 3 * dim)}
        g = rec['fit']['grid']
        require([(r['lr'], r['epoch']) for r in g] ==
                [(lr, ep) for lr in (0.001, 0.003) for ep in (3, 6, 12)]
                and all(np.isfinite(r['mae']) and r['mae'] >= 0 for r in g)
                and rec['fit']['best'] == min(g, key=lambda r: r['mae']),
                'Validation grid or selection mismatch')
    else:
        sizes = {model: (9,)}
        w = b[model]
        require(abs(w.sum() - 1) < 1e-10 and w.min() >= 0
                and rec['fit']['ftol'] in FTOL
                and -1e-12 <= rec['fit']['bound'] < (3e-6 if model == 'W1' else 5e-6),
                'Uncertified simplex checkpoint')
    require(set(b) == set(sizes) and all(a.shape == sizes[k] and np.isfinite(a).all()
                                          and a.dtype == (np.float32 if k.startswith('MLP') else np.float64)
                                          for k, a in b.items())
            and ('sd' not in b or np.all(b['sd'] > 0)), 'Checkpoint arrays invalid')
    return b, rec['fit']


def fit_and_score(out, e, roles, run):
    import numpy as np
    import report_l4 as r
    if not (out / 'run.json').exists():
        require({p.name for p in out.iterdir()} == {'WRITER'}, 'Use a fresh Drive output directory')
    elif read(out / 'run.json') != run:
        before = read(out / 'run.json')
        diffs = {key: [before.get(key), run.get(key)] for key in ('environment', 'input_fingerprint',
                 'sources', 'a_receipt_sha256', 'plan_sha256') if before.get(key) != run.get(key)}
        raise RuntimeError(f'Resume mismatch; no new fits: {diffs}')
    run_sha = publish(out / 'run.json', encoded(run))
    jobs = run['jobs']
    fitdir = out / 'checkpoints'
    fitdir.mkdir(exist_ok=True)
    expected = [(filename(j, m), dict(job=j, model=m, run_sha256=run_sha))
                for j in jobs for m in r.MODELS]
    allowed = {name for name, _ in expected}
    unknown = [p.name for p in fitdir.iterdir() if p.name not in allowed
               and not (p.name.startswith('.') and p.name.endswith('.pending'))]
    require(not unknown, f'Unrecognized checkpoint files: {unknown}')
    done = {}
    missing = False
    for name, binding in expected:
        p = fitdir / name
        if p.is_file():
            require(not missing, f'Out-of-order completed checkpoint: {name}')
            raw = p.read_bytes()
            open_fit(np, raw, binding)
            done[name] = digest(raw)
        else:
            missing = True
    print(f'VERIFIED RESUME: {len(done)}/{len(expected)} model checkpoints', flush=True)
    freeze_path = out / 'fit_freeze.json'
    require((not freeze_path.exists() and not (out / 'complete.json').exists()
             and not any((out / name).exists() for name in OUTPUTS))
            or len(done) == len(expected), 'Partial model set has a score/freeze file')
    vals = {}
    for job in jobs:
        todo = [m for m in r.MODELS if filename(job, m) not in done]
        if not todo:
            continue
        obs = job['obs']
        w, y = e.features(e.load(job['train'], obs))
        for model in todo:
            name = filename(job, model)
            binding = dict(job=job, model=model, run_sha256=run_sha)
            print('FITTING', name, job['arm'], job['removed'] or '-', job['seeds'], flush=True)
            if model == 'MLP':
                if obs not in vals:
                    vals[obs] = e.features(e.load(roles['val'], obs))
                v, t = vals[obs]
                z = e.dev(w)
                mu, sd = z.mean((0, 1)), z.std((0, 1))
                require(sd.min() > 0, f'{name}: degenerate training normalization')
                e.Z = tuple(job['seeds'])
                weights, meta = e.neural(w, y, v, t, mu, sd, False)
                b = dict(mu=mu, sd=sd, **{'MLP' + k: a for k, a in weights.items()})
            else:
                def event(rec):
                    print('CERTIFICATE RETRY', name, rec, flush=True)
                    log = out / 'solver_events'
                    log.mkdir(exist_ok=True)
                    publish(log / f'{name}.{uuid4().hex}.json', encoded(dict(binding=binding, **rec)))

                weights, meta = certified(e, w, y[:, 1], model, event)
                b = {model: weights}
            raw = checkpoint_bytes(np, binding, b, dict(**meta, fitted_utc=e.stamp()))
            open_fit(np, raw, binding)
            done[name] = publish(fitdir / name, raw)
            print(f'SAVED {len(done):03}/{len(expected)}', name, done[name][:12], flush=True)
    require(len(done) == len(expected) == 270, 'Incomplete model set')
    freeze_sha = publish(freeze_path, encoded(dict(run_sha256=run_sha, checkpoint_sha256=done)))
    complete_path = out / 'complete.json'
    if complete_path.exists():
        rec = read(complete_path)
        require(rec['fit_freeze_sha256'] == freeze_sha
                and rec['files_sha256'] == {k: sha(out / k) for k in OUTPUTS}, 'Invalid completed results')
        print('ALREADY COMPLETE', out, flush=True)
        return
    print('ALL FITS FROZEN', freeze_sha, 'starting independent 1 ns scoring', flush=True)
    rows, chains, discrepancy = [], [], 0.0
    for job in jobs:
        test_b = {}
        for m in r.MODELS:  # MLP last: its selection is needed by evaluate.
            name = filename(job, m)
            raw = (fitdir / name).read_bytes()
            require(digest(raw) == done[name], f'Frozen file changed: {name}')
            b, meta = open_fit(np, raw, dict(job=job, model=m, run_sha256=run_sha))
            test_b.update(b)
        a, c, diff = r.evaluate(e, job, roles['test'], test_b, meta['best'])
        rows += a
        chains += c
        discrepancy = max(discrepancy, diff)
    files = r.tables(rows, chains, roles['train'])
    rec = dict(status='complete_posthoc_l4', utc=e.stamp(), environment=run['environment'],
               fit_freeze_sha256=freeze_sha, validated_maes=len(chains) * 3,
               max_absolute_mae_discrepancy=discrepancy,
               files_sha256={name: publish(out / name, files[name]) for name in OUTPUTS})
    publish(complete_path, encoded(rec))
    for name in ('paper_differences.csv', 'ranges.csv', 'outside.csv'):
        print(name, files[name].decode(), sep='\n', flush=True)
    print('COMPLETE', out, 'verified MAEs:', rec['validated_maes'], 'max discrepancy:', discrepancy, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='Private extension dir or validated input ZIP')
    parser.add_argument('--a', type=Path, required=True, help='Verified CPU results directory')
    parser.add_argument('--out', type=Path, required=True, help='Dedicated Drive output directory')
    parser.add_argument('--preflight', action='store_true', help='Verify paths, hashes and L4 environment; no Drive write')
    parser.add_argument('--recover-lock', help='Exact owner token; ONLY after confirming prior runtime is stopped')
    args = parser.parse_args()
    require(__debug__, 'Do not disable extension safety assertions')
    v2 = checked_root(V2_DEFAULT)  # First: do not mount anything or write if absent.
    plan_gate()
    driver = hardware()
    sys.dont_write_bytecode = True
    os.environ.update(SETTINGS)
    a = checked_root(args.a)
    receipt = verify_a(a, v2)
    archive = args.archive.resolve(strict=True)
    out = apart(args.out, v2, archive, *(a / k for k in ('summary.csv', 'receipt.json', 'per_chain.csv')))
    require(out.is_relative_to(DRIVE.resolve(strict=True)) and out.parent.is_dir(),
            'Output must be a new subdirectory of the already mounted Drive')
    with TemporaryDirectory(prefix='btma-l4-') as temp:
        scratch = Path(temp).resolve()
        root, roles, finger = stage(archive, scratch)
        old_cwd = Path.cwd()
        try:
            os.chdir(scratch)
            sys.path.insert(0, str(EXT))
            import experiment as e
            import report_l4 as r
            e.R = root / 'obs96'
            e.S = e.R / 'signals'
            require(tuple(e.Z) == ORIGINAL_SEEDS and tuple(e.H) == (1, 10, 50), 'Extension setup mismatch')
            run = dict(analysis='posthoc_l4', environment=environment(e, driver), roles=roles,
                       jobs=r.design(roles['train']), base_commit=BASE_COMMIT,
                       plan_commit=PLAN_COMMIT, plan_sha256=PLAN_SHA256, input_fingerprint=finger,
                       a_receipt_sha256=receipt, horizon_ps=1000, stride=1, sources={
                           **{f'extension/{n}': sha(EXT / n) for n in SOURCES},
                           **{f'posthoc/{n}': sha(HERE / n) for n in ('run_l4.py', 'inputs.py',
                               'report_l4.py', 'posthoc_common.py', 'score_locked.py')},
                       })
            print('L4 PREFLIGHT OK', run['environment'], 'input fingerprint', finger, flush=True)
            if not args.preflight:
                with writer(out, args.recover_lock):
                    fit_and_score(out, e, roles, run)
        finally:
            os.chdir(old_cwd)


if __name__ == '__main__':
    main()
