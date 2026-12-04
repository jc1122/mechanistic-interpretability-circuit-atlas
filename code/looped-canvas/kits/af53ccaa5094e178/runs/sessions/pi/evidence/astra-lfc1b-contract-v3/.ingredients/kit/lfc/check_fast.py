"""Qualification only: paired tiny fits, not a stage run. python -m lfc.check_fast --help"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import checkpoint as ck, tasks, vocab as v
from .fast import TrainStep, fast_args
from .model import Config, LFC
from .trainer import linear, tensors


def data(task, n, rng, c):
    length = 17  # shortest shipped P3 bin (8 factors, TREE scratch, root answer)
    if task == 'P3':
        b = tasks.make_batch('s5', n, rng=rng, max_len=length)
    else:
        # Local P0 two-symbol copy fixture; no extension to the task registry.
        digits = rng.integers(v.DIGITS.start, v.DIGITS.stop, size=(n, 2))
        tokens = np.full((n, length), v.PAD, np.int64)
        kind = np.zeros_like(tokens, dtype=np.int8)
        target = np.full_like(tokens, -100)
        tokens[:, 0], tokens[:, 1:3], tokens[:, 3], tokens[:, 4:6] = v.BOS, digits, v.EQ, v.MASK
        kind[:, :4], kind[:, 4:6], target[:, 4:6] = 1, 3, digits
        b = dict(tokens=tokens, kind=kind, target=target)
    return tensors(b, c, 'cpu')


@torch.no_grad()
def held(restored, task, seed, device, amp):
    rng = np.random.default_rng(seed)
    routes = torch.Generator().manual_seed(seed)
    hits = torch.zeros((), device=device, dtype=torch.long)
    for _ in range(16):
        x, k, y = (t.to(device) for t in data(task, 32, rng, restored.config))
        with torch.autocast(device.type, torch.bfloat16, enabled=amp):
            s = restored(x, k, generator=routes, epsilon=0., temperature=1.)[-1]
        hits += ((s.logp.argmax(-1) == y) | (k != 3)).all(-1).sum()
    return int(hits) / 512


def fit(a, task, device, mode, amp, path):
    torch.manual_seed(a.seed)  # construct the same fp32 master weights on CPU first
    c = Config('language', v.size(), ck.vocab_digest(v.VOCAB), v.PAD, v.MASK, 16, 2, 2, 4, 1)
    run = TrainStep(LFC(c).to(device), mode, seed=a.seed, lr=.002, consistency_weight=.1, cache_dir=a.cache_dir, amp=amp)
    rng = np.random.default_rng(a.seed)
    window = min(50, a.steps)
    for step in range(a.steps):
        if step == a.steps - window and step:
            run.metrics()
        batch = data(task, 8, rng, c)
        run.step(batch, temperature=linear(2., 1., step, a.steps))
    loss = run.metrics()['loss']
    ck.save(path, run.model)
    restored = ck.load(path, device=device)
    result = dict(device=str(device), fast=mode, precision='bf16' if amp else 'fp32', task=task, steps=a.steps,
                  window=window, loss=loss, held_exact=held(restored, task, a.seed+10001, device, amp),
                  checkpoint_reopened=True, **run.graph_counts())
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def compare(actual, ref):
    delta = abs(actual['loss'] - ref['loss'])
    pp = (actual['held_exact'] - ref['held_exact']) * 100
    tol = max(.02, .05 * abs(ref['loss']))
    return dict(loss_delta=delta, loss_tolerance=tol, held_delta_pp=pp, passed=delta <= tol and abs(pp) <= 2.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', required=True, help='cuda (including ROCm), xpu or cpu')
    fast_args(p, 'compile')
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--seed', type=int, default=20901)
    a = p.parse_args()
    if a.steps < 1 or a.fast == 'off':
        p.error('use a fast mode and positive step count; both eager controls are automatic')
    torch.set_num_threads(1)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'tiny.safetensors'
        for task in ('P0', 'P3'):
            cpu = fit(a, task, torch.device('cpu'), 'off', False, path)
            eager = fit(a, task, torch.device(a.device), 'off', True, path)
            fast = fit(a, task, torch.device(a.device), a.fast, True, path)
            pairs = dict(fast_vs_eager=compare(fast, eager), fast_vs_cpu=compare(fast, cpu), eager_vs_cpu=compare(eager, cpu))
            print(json.dumps(dict(task=task, comparisons=pairs)), flush=True)
            results.extend(p['passed'] for p in pairs.values())
    ok = all(results)
    print(json.dumps(dict(check_fast='PASS' if ok else 'FAIL')), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
