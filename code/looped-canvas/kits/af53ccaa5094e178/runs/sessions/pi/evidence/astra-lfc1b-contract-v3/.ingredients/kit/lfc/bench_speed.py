"""Time one stage and mode per process (isolated allocator peaks). No checkpoint or stage fit."""
import argparse
import json
import resource
from time import perf_counter

import numpy as np
import torch

from . import tasks, vocab as v
from .checkpoint import vocab_digest
from .fast import TrainStep, fast_args
from .model import Config, LFC
from .trainer import linear, tensors


STAGES = ('language', 'specialist', 'interchange')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    fast_args(p)
    p.add_argument('--device', required=True, help='cuda (including ROCm), xpu or cpu')
    p.add_argument('--stage', type=int, choices=[1, 2, 3], required=True)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-len', type=int, default=128)
    p.add_argument('--light-slots', type=int, default=1, help='stage 2 scaffold slots per token')
    p.add_argument('--steps', type=int, default=32, help='timed optimizer updates')
    p.add_argument('--warmup', type=int, default=3, help='untimed updates including one full-depth step')
    p.add_argument('--stage-steps', type=int, help='projection dose (defaults: 20k/10k/5k)')
    p.add_argument('--seed', type=int, default=20901)
    a = p.parse_args()
    dose = (20000, 10000, 5000)[a.stage-1] if a.stage_steps is None else a.stage_steps
    if min(a.steps, a.warmup, a.max_len, a.batch_size, dose) < 1:
        p.error('sizes and update counts must be positive')
    dev = torch.device(a.device)
    dm = None if dev.type == 'cpu' else getattr(torch, dev.type)
    if dm:
        dm.set_device(dev.index or 0)
        dm.reset_peak_memory_stats()
    torch.manual_seed(a.seed)
    stage = STAGES[a.stage-1]
    cfg = Config(stage, v.size(), vocab_digest(v.VOCAB), v.PAD, v.MASK, 256, 4, 16 if a.stage == 1 else 4,
                 (128, 1, 2)[a.stage-1], 1 if a.stage == 1 else 8, light_bank=128 if a.stage == 2 else 0,
                 light_mult=int(a.stage == 2), light_slots=a.light_slots if a.stage == 2 else 0)
    rng = np.random.default_rng(a.seed)
    start = perf_counter()
    run = TrainStep(LFC(cfg).to(dev), a.fast, seed=a.seed, lr=3e-4, consistency_weight=.1, cache_dir=a.cache_dir)

    panel = tasks.DEFAULT_TASKS + tasks.TABLE_TASKS  # keep the v8 speed workload fixed

    def update(i, steps, full=False):
        task = panel[int(rng.integers(len(panel)))]
        batch = tasks.make_batch(task, a.batch_size, max_len=a.max_len, rng=rng)
        return run.step(tensors(batch, cfg, 'cpu'), passes=cfg.depth if full else None,
                        light_p=linear(1., 0., i, steps) if a.stage == 2 else 0.,
                        temperature=linear(2., 1., i, steps) if a.stage == 1 else 1.)

    for i in range(a.warmup):
        update(i, a.warmup, full=i == 0)
    if dm:
        dm.synchronize()
    warm = perf_counter() - start
    run.metrics()
    start = perf_counter()
    passes = sum(update(i, a.steps) for i in range(a.steps))
    if dm:
        dm.synchronize()
    elapsed = perf_counter() - start
    rate = a.steps / elapsed
    memory = (dict(peak_allocated_mib=dm.max_memory_allocated()/2**20, peak_reserved_mib=dm.max_memory_reserved()/2**20)
              if dm else dict(process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    backend = 'rocm' if dev.type == 'cuda' and torch.version.hip else dev.type
    print(json.dumps(dict(stage=a.stage, mode=stage, fast=a.fast, device=str(dev), backend=backend, torch=torch.__version__,
                          precision='bf16' if run.amp else 'fp32',
                          width=cfg.width, depth=cfg.depth, bank_size=cfg.bank_size, mlp_mult=cfg.mlp_mult,
                          light_slots=cfg.light_slots, batch=a.batch_size, length=a.max_len, steps=a.steps,
                          mean_passes=passes/a.steps, warmup_s=warm, steps_s=rate, stage_steps=dose,
                          projected_stage_h=dose/rate/3600, projected_h_incl_startup=(dose/rate+warm)/3600,
                          **memory, **run.metrics(), **run.graph_counts()), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
