"""Small, synthetic control-flow tests only; no forecasts, training, or model inference."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import report_l4 as r
import run_l4 as run
from posthoc_common import primary_gate, PRIMARY, publish


class Checks(unittest.TestCase):
    def setUp(self):
        self.ids = [f'chain{i}' for i in range(19)]
        self.jobs = r.design(self.ids)

    def test_gate(self):
        primary_gate(PRIMARY)
        for change in [dict(wins=26), dict(ties=1), dict(mae_A=float('nan')),
                       dict(mean_gain_pct=PRIMARY['mean_gain_pct'] + 1e-9)]:
            with self.assertRaises(RuntimeError):
                primary_gate({**PRIMARY, **change})

    def test_design(self):
        self.assertEqual(len(self.jobs), 90)
        self.assertEqual([j['removed'] for j in self.jobs[3:60:3]], self.ids)
        for j in self.jobs:
            self.assertEqual(j['train'], [i for i in self.ids if i != j['removed']])
        self.assertEqual([j['seeds'] for j in self.jobs[60::3]],
                         [[i * 100 + k for k in (1, 2, 3)] for i in range(1, 11)])

    def test_closed_ranges_no_rounding(self):
        rows = []
        for j in self.jobs:
            for ref in r.REFS:
                g = 0.0 if j['arm'] == 'original' else 1.0
                if ref == 'W2' and j['obs'] == 'C':
                    g = {'chain0': -1e-12, 'chain1': 1 + 1e-12,
                         'chain2': 0.0, 'chain3': 1.0}.get(j['removed'], g)
                rows.append(dict(**{k: j[k] for k in ('arm', 'removed', 'obs', 'key')},
                                 ref=ref, gain_pct=g, n_train=len(j['train']),
                                 seeds='/'.join(map(str, j['seeds']))))
        ranges, checks = r.compare(rows, self.ids)
        self.assertEqual((len(ranges), len(checks)), (6, 114))
        self.assertEqual([d['result'] for d in checks if d['result'] != 'inside'], ['below', 'above'])
        self.assertEqual([d['inside'] for d in ranges], [19, 17, 19, 19, 19, 19])
        with self.assertRaises(RuntimeError):
            r.compare(rows[:-1] + [rows[0]], self.ids)
        with self.assertRaises(RuntimeError):
            r.compare(rows[:-1], self.ids)

    def test_resume(self):
        b = {'W1': np.ones(9) / 9}
        binding = dict(job=self.jobs[0], model='W1', run_sha256='test-environment')
        rec = dict(ftol=1e-14, bound=1e-6)
        raw = run.checkpoint_bytes(np, binding, b, rec)
        self.assertEqual(run.open_fit(np, raw, binding)[1], rec)
        with self.assertRaises(RuntimeError):
            run.open_fit(np, raw, {**binding, 'run_sha256': 'different-environment'})
        with self.assertRaises(RuntimeError):
            bad = run.checkpoint_bytes(np, binding, b, {**rec, 'bound': 3e-6})
            run.open_fit(np, bad, binding)
        with TemporaryDirectory() as d:
            p = Path(d) / 'output'
            self.assertEqual(publish(p, raw), publish(p, raw))
            with self.assertRaises(RuntimeError):
                publish(p, raw + b'changed')

    def test_no_fallback(self):
        with patch('importlib.util.find_spec', return_value=object()), patch('sys.platform', 'linux'), \
                patch('os.path.ismount', return_value=True), patch('subprocess.run') as command:
            command.return_value.stdout = 'NVIDIA A100, 1.0\n'
            with self.assertRaises(RuntimeError):
                run.hardware()
            command.return_value.stdout = 'NVIDIA L4, 1.0\n'
            self.assertEqual(run.hardware(), '1.0')


if __name__ == '__main__':
    unittest.main()
