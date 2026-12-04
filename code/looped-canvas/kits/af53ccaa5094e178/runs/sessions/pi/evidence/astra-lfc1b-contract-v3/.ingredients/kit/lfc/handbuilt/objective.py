"""How much R1 answer-CE weight falls on passes that cannot hold the answer yet (measured at hand-built nets).

R1 samples one horizon H ~ U{1..16} per batch. With --bptt-last 4, CE is averaged over passes
max(1, H-3)..H, and every one of those passes is scored against the final answer. The hand-built
nets give, for each answer slot, the first pass p from which it is correct and stays correct; for
tables and chase that is the algorithm's pass count. This module reports the share of R1 CE weight
on passes t < p (`infeasible_share`) and the share of horizons with H < p (`horizon_infeasible`),
averaged over supervised slots of the built val bins. Both depend only on p and the R1 sampling,
not on the hand-set gains. No weights change.
"""
import argparse
import importlib
import json

import numpy as np
import torch

from .. import tasks
from ..trainer import tensors

BUILDS = {'s5_table': 'tables', 'z60_table': 'tables', 'add_table': 'tables', 'copy': 'copy_reverse',
          'reverse': 'copy_reverse', 'chase': 'chase'}
SKIP = {'chase': ('m21/',)}  # bins this module does not build


def r1_weights(depth=16, k=4):
    """W[h-1, t-1] = CE weight of pass t when the horizon is h (uniform h, suffix mean)."""
    w = np.zeros((depth, depth))
    for h in range(1, depth + 1):
        lo = max(1, h - k + 1)
        w[h - 1, lo - 1:h] = 1 / (h - lo + 1)
    return w / depth


@torch.inference_mode()
def first_pass(model, task, rows, depth=16, seed=1):
    """First pass from which each supervised answer slot stays correct, over the built val bins."""
    out = []
    for name, length in tasks.bin_lengths(task, split='val').items():
        if name.startswith(SKIP.get(task, ())):
            continue
        b = tasks.make_batch(task, rows, rng=np.random.default_rng(seed), max_len=length, split='val',
                             bin_weights={name: 1})
        tokens, kind, target = tensors(b, model.config, 'cpu')
        trace = model(tokens, kind, passes=depth, epsilon=0., eta=0., temperature=1.)
        ok = torch.stack([s.logp.argmax(-1) == target for s in trace]).numpy()  # [pass, row, col]
        sup = ((kind == 3) & (target != -100)).numpy()
        stays = np.flip(np.cumprod(np.flip(ok, 0), 0), 0).astype(bool)        # correct from t to the end
        p = np.where(stays.any(0), stays.argmax(0) + 1, depth + 1)
        out.append(p[sup])
    return np.concatenate(out)


def shares(p, depth=16, k=4):
    w = r1_weights(depth, k)
    t = np.arange(1, depth + 1)
    infeasible = np.array([w[:, t < q].sum() for q in p])
    horizon = np.array([np.mean(np.arange(1, depth + 1) < q) for q in p])
    return float(infeasible.mean()), float(horizon.mean())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--tasks', default='s5_table,z60_table,add_table,copy,reverse,chase')
    p.add_argument('--rows', type=int, default=32, help='rows per val bin')
    p.add_argument('--smoke', action='store_true', help='CPU smoke: 8 rows per bin, s5_table and copy')
    a = p.parse_args(argv)
    names = ['s5_table', 'copy'] if a.smoke else a.tasks.split(',')
    rows = 8 if a.smoke else a.rows
    out = {}
    for task in names:
        mod = importlib.import_module(f'.{BUILDS[task]}', __package__)
        p_slot = first_pass(mod.build() if task == 'chase' else mod.build(task), task, rows)
        inf, hor = shares(p_slot)
        out[task] = dict(first_pass=sorted({int(x) for x in p_slot}), infeasible_share=round(inf, 3),
                         horizon_infeasible=round(hor, 3))
    if a.smoke:
        assert out['copy']['first_pass'] == [1] and out['copy']['infeasible_share'] == 0.
        assert out['s5_table']['first_pass'] == [3] and abs(out['s5_table']['infeasible_share'] - 0.2135) < 1e-3
    print(json.dumps(out))
    return out


if __name__ == '__main__':
    main()
