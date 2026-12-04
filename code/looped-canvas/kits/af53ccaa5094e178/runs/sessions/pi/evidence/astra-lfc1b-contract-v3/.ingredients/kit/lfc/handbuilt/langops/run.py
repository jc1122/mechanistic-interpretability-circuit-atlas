"""CPU G1 runner. From SOFT/train: python -m lfc.handbuilt.langops.run --out DIR.
For remote_run, supply the v3 JSON via --bars and the package's .py dependencies after --deps.
"""
import argparse
from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import sys

import torch

if not __package__:  # remote_run executes a copy of this entry point from the repo root
    sys.path.insert(0, '.')
    sys.path.insert(0, 'runs/handbuilt/math/unroll/RLL/SOFT/train')
from lfc import checkpoint as ck, gate, tasks
from lfc.handbuilt.single.core import BARS, g1_args
from lfc.handbuilt.single.run import bypassed, round_trip


def score(task, rows, batch, seed, out, bars):
    model = importlib.import_module(f'lfc.handbuilt.langops.{task}').build()
    path = out / f'{task}.safetensors'
    ck.save(path, model)
    if not round_trip(model, path):
        raise AssertionError('checkpoint did not preserve the architecture and every tensor')
    flags = ['--checkpoint', str(path), '--tasks', task, '--g1-skills', '--g1-bars', str(bars),
             '--rows-per-bin', str(rows), '--max-len', '256', '--batch-size', str(batch), '--seed', str(seed),
             '--depth-margin', '4', '--device', 'cpu']
    with redirect_stdout(io.StringIO()):
        normal = gate.main(flags)  # includes the stock checkpoint loader, vocab check & verdict
    skip = gate.g1_skills(bypassed(ck.load(path)), g1_args(flags))
    (out / f'{task}-curves.json').write_text(json.dumps(dict(normal=normal, bypass=skip)) + '\n')
    bins = {}
    for key, row in normal['tasks'][task]['by_bin'].items():
        need = tasks.pass_need(task, key)
        rates = row['exact_by_pass']
        disabled = skip['tasks'][task]['by_bin'][key]['exact_by_pass']
        assert (len(rates), row['room']['exact_pass'], row['exact_pass'], len(disabled)) == (4*need, 2*need, 4*need, 4*need)
        bins[key] = dict(need=need, exact=[rates[m*need-1] for m in (1, 2, 4)], held_min=min(rates[need-1:]),
                         exact_from=1+next((i+1 for i in reversed(range(len(rates))) if rates[i] != 1), 0)
                         if rates[-1] == 1 else None, bypass_max=max(disabled))
    assert set(bins) == {f'{s}/{b}' for s in ('val', 'ood') for b in tasks.bin_lengths(task, split=s)}
    result = dict(task=task, usage=model.usage, config=model.config.fields(), round_trip=True, rows_per_bin=rows,
                  seed=seed, batch_size=batch, depth_margin=4, bars=bars.name,
                  parsing=normal['checks']['parsing']['metrics'][task]['status'], bins=bins)
    print(task, 'usage', model.usage, 'parsing', result['parsing'], flush=True)
    for k, v in bins.items():
        print(k, v, flush=True)
    (out / f'{task}-summary.json').write_text(json.dumps(result, indent=1) + '\n')
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tasks', nargs='+', choices=tasks.LANG_TASKS, default=tasks.LANG_TASKS)
    p.add_argument('--rows', type=int, default=256)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', type=Path, default=os.environ.get('PROBE_OUT'))
    p.add_argument('--bars', type=Path)
    p.add_argument('--tests', action='store_true')
    p.add_argument('--deps', nargs='*', help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    if a.tests:
        import unittest
        suite = unittest.defaultTestLoader.loadTestsFromName('lfc.handbuilt.langops.test_langops')
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
        return
    if not a.out:
        p.error('supply --out or PROBE_OUT')
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.bars:
        a.bars = next(root/BARS for root in Path(__file__).resolve().parents if (root/BARS).is_file())
    outs = [score(t, a.rows, a.batch, a.seed, a.out, a.bars) for t in a.tasks]
    if not all(r['parsing'] == 'PASS' and all(b['held_min'] == 1 and b['bypass_max'] == 0 for b in r['bins'].values()) for r in outs):
        raise SystemExit('not exact and held in every bin with zero bypass')


if __name__ == '__main__':
    main()
