"""Trace warm, end-to-end dense R1 updates (the B256 speed-matrix recipe).

From SOFT/train: python -m lfc.profile_step --device xpu --data auto
Or give --data DIR for a matching pregen recording. No online fallback, model
export, validation or checkpoint. ROCm uses torch.cuda, including for Kineto.
"""
import argparse
from collections import Counter
from contextlib import closing, nullcontext
import gzip
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import profiler
from torch._dynamo.utils import counters

# remote_run copies the entry point to probes/<rid>/script.py. Import from
# the explicitly shipped pin, not a worker's (possibly newer) live checkout.
_boot = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_boot.add_argument('--package-init', type=Path, help='named, staged lfc/__init__.py (standalone script)')
if not __package__:
    entry = _boot.parse_known_args()[0].package_init or Path(__file__)
    sys.path.insert(0, str(entry.resolve().parent.parent))
    __package__ = 'lfc'

from . import dense, fast, mixture, pregen, trainer  # noqa: E402 (resolve staged pin first)

WINDOW = 'lfc/profile_window'
# Reference dense BF16/FP32-accumulate TFLOP/s and decimal DRAM GB/s.
# Derivations and spec links: astra-lfc-sol-audit-v1.out.md.
# RDNA3: gpuopen.com/learn/wmma_on_rdna3/ (512 BF16 FLOP/clock/CU);
# RX 7600 XT reference boost 2.755 GHz, 32 CUs, 128-bit × 18 Gb/s GDDR6.
PEAKS = {'5060 ti': (759 / 16, 448.), 'pro b60': (98.304, 456.),
         'rx 7600 xt': (512 * 32 * 2.755 / 1000, 288.)}


def r1(batch, steps):
    """Use the trainer's own parser/builders, including recipe hashing and LR defaults."""
    half = steps // 2
    return trainer.parser().parse_args(('train --out unused.safetensors --mode language --bank-size 1 '
        '--passes-sample 1:16 --bptt-last 4 --dense-loop on --rope on --max-len 256 --seed 1 '
        '--tasks isa,copy,reverse,chase,s5_table,z60_table,add_table --isa-mix .6 --isa-registers 6 '
        '--isa-length 16 --isa-steps 1:16 --isa-mode trace '
        '--curriculum copy,reverse,chase,s5_table,z60_table,add_table:linear '
        f'--isa-answer-after {half} --isa-ramp-updates {half} --lr-warmup {steps // 8} '
        f'--batch-size {batch} --steps {steps}').split())


def work(n, length, passes, planes, *, width, vocab, params, amp, mode, remat):
    """One R1 update. GEMM estimates (FMA=2), not profiler FLOP/DRAM counters.

    Streaming floor *conditional on* separate off-chip passes and two vocab
    GEMMs. Ignore all other intermediates, caches, SDPA scratch and replay clones.
    The compulsory case instead keeps all tile temporaries on chip.
    """
    tokens, suffix = n * length, min(passes, 4)
    checkpointed = remat == 'on' or (remat == 'auto' and suffix > 1 and suffix * tokens * width >= 2**23)
    replay = suffix if mode == 'graphs' or checkpointed else 0  # eager checkpoint may early-stop
    f = tokens * (12 * width**2 + 4 * length * width + 4 * width * vocab)
    x, v = 4 * tokens * width, (2 if amp else 4) * tokens * vocab
    u = 4 * (x + v)  # R+W x,h and logits,probs (or their adjoints in backward)
    inputs = (2 + 1 + 2 * planes) * tokens  # packed token, kind, int16 labels
    return dict(useful_flops=f * (passes + 2 * suffix), path_flops=f * (passes + replay + 2 * suffix),
                compulsory_bytes=24 * params + inputs,  # cold read/write p,m,v; ideal fused gradient
                stream_bytes=36 * params + inputs + u * (passes + replay + suffix))


def timeline(events, device_index):
    """Busy = UNION of on-device intervals / synchronized CPU window, not summed op time."""
    window, = (e for e in events if e.get('ph') == 'X' and e.get('cat') == 'user_annotation'
               and e.get('name') == WINDOW)
    start, wall = window['ts'], window['dur']  # Chrome trace uses microseconds
    right = start + wall
    intervals, totals, counts = [], Counter(), Counter()
    for e in events:
        cat = e.get('cat')
        if e.get('ph') != 'X' or cat not in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            continue
        if device_index is None or int(e.get('args', {}).get('device', e['pid'])) != device_index:
            continue
        lo, hi = max(start, e['ts']), min(right, e['ts'] + e['dur'])
        if hi > lo:
            intervals.append((lo, hi))
            if cat == 'kernel':
                totals[e['name']] += hi - lo
                counts[e['name']] += 1
    busy, end = 0., start
    for lo, hi in sorted(intervals):
        busy += max(0., hi - max(end, lo))
        end = max(end, hi)
    ranked = [(name, counts[name], us) for name, us in totals.most_common(20)]
    return wall / 1e6, busy / wall if ranked else None, ranked


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, parents=[_boot])
    p.add_argument('--data', required=True, help='R1 pregen DIR, or auto for the trainer\'s verified cache')
    p.add_argument('--device', required=True, choices=['cuda', 'rocm', 'xpu', 'cpu'])
    p.add_argument('--fast', choices=['graphs', 'compile', 'off'], help='default graphs on NVIDIA/Intel, else eager')
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--updates', type=int, default=16, help='number of optimizer updates in the trace')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--recipe-steps', type=int, default=1000, help='full R1 data/schedule horizon, not trace length')
    p.add_argument('--trace', type=Path, help='new .json[.gz] (default $PROBE_OUT/lfc-DEVICE.json)')
    p.add_argument('--cache-dir', type=Path, default=Path('~/.cache/lfc-profile'))
    p.add_argument('--remat', choices=fast.REMAT_MODES, default='auto')
    p.add_argument('--attn-kernel', choices=fast.ATTN_KERNELS, default='default')
    p.add_argument('--peak-tflops', type=float, help='override dense BF16 peak, e.g. for other cards')
    p.add_argument('--peak-gbs', type=float, help='override decimal DRAM GB/s (supply both peaks)')
    a = p.parse_args(argv)
    if a.package_init is not None and Path(dense.__file__).with_name('__init__.py').resolve() != a.package_init.resolve():
        p.error('--package-init does not match the loaded lfc package')
    if (min(a.batch_size, a.updates, a.warmup) < 1 or a.recipe_steps < 4
            or a.warmup + a.updates > a.recipe_steps or a.data == 'online'):
        p.error('need positive batch/warmup/updates, pregen data and room in the full recipe for the trace')
    peaks = (a.peak_tflops, a.peak_gbs)
    if peaks != (None, None) and not all(x is not None and math.isfinite(x) and x > 0 for x in peaks):
        p.error('supply both positive finite peak rates')
    dev = torch.device('cuda' if a.device == 'rocm' else a.device)
    hip = dev.type == 'cuda' and bool(torch.version.hip)
    if a.device == 'rocm' and not hip:
        p.error('--device rocm requires a ROCm build')
    dm = None if dev.type == 'cpu' else getattr(torch, dev.type)
    mode = a.fast or ('off' if dm is None or hip else 'graphs')
    if mode == 'graphs' and (dm is None or a.remat != 'auto'):
        p.error('graphs need an accelerator and always replay the forward')
    if dm and not dm.is_available():
        p.error(f'{dev} is not available')
    activities = [profiler.ProfilerActivity.CPU]
    if dm:
        activity = getattr(profiler.ProfilerActivity, dev.type.upper())
        if activity not in profiler.supported_activities():
            p.error(f'no {activity} profiling support in this runtime')
        activities.append(activity)
    name = dm.get_device_name(dm.current_device()) if dm else 'CPU'
    if peaks == (None, None):
        peaks = next((v for k, v in PEAKS.items() if k in name.lower()), peaks)
    path = a.trace or Path(os.environ.get('PROBE_OUT', '.')) / f'lfc-{a.device}.json'
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path}')
    path.parent.mkdir(parents=True, exist_ok=True)

    fit = r1(a.batch_size, a.recipe_steps)
    v, tasks = trainer.data_modules()
    spec = trainer.data_spec(fit, mixture.task_names(fit, tasks))
    source = mixture.Source(v, tasks, fit.sudoku_cache, 'train')
    torch.manual_seed(fit.seed)
    model = trainer.build(fit, v).to(dev)
    run = dense.DenseTrainStep(model, mode, seed=fit.seed, lr=fit.lr, consistency_weight=fit.consistency_weight,
        cache_dir=a.cache_dir / a.attn_kernel, max_len=spec['max_len'], buckets=spec['buckets'],
        bptt_last=fit.bptt_last, passes_sample=fit.passes_sample, remat=a.remat, attn_kernel=a.attn_kernel)
    cost_args = dict(width=model.config.width, vocab=v.size(), params=sum(p.numel() for p in model.parameters()),
                     amp=run.amp, mode=mode, remat=a.remat)
    schedule = trainer.lr_schedule(fit)
    draws = Counter()
    with pregen.data_route(a.data, spec, source, fit.shard_updates, fit.data_timeout) as (stored, route):
        if stored is None:
            raise RuntimeError('refusing online fallback in --data profile')
        print(f'{name}, torch {torch.__version__}, {mode}, data: {route}; warming {a.warmup} updates', flush=True)
        with closing(stored.batches(run.device, rng=np.random.default_rng(fit.seed), start=0, step_module=dense)) as stream:
            def update(i, tracing):
                with profiler.record_function('lfc/stored_batch') if tracing else nullcontext():
                    meta, trace, batch = next(stream)
                with profiler.record_function('lfc/dense_update') if tracing else nullcontext():
                    passes = run.step(batch, temperature=trainer.linear(2., 1., i, fit.steps),
                                      lr=trainer.learning_rate(i, **schedule), final_only=meta['task'] == 'isa' and not trace)
                    if (i + 1) % fit.log_every == 0 or i + 1 == fit.steps:
                        print(json.dumps(dict(step=i+1, **run.metrics())), flush=True)
                if tracing:
                    draws[batch[0].size(1), passes, len(batch[2]) if trace else 1] += 1

            for i in range(a.warmup):
                update(i, False)
            if dm:
                dm.synchronize()
            pairs, compiled = run.graph_counts()['graph_pairs'], counters['stats']['unique_graphs']
            with profiler.profile(activities=activities) as prof:
                with profiler.record_function(WINDOW):
                    for i in range(a.warmup, a.warmup + a.updates):
                        update(i, True)
                    if dm:
                        dm.synchronize()  # include the tail; never fence between passes/updates
    prof.export_chrome_trace(str(path))
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt') as f:
        wall, busy, top = timeline(json.load(f)['traceEvents'], dm.current_device() if dm else None)
    print('Top 20 device kernels by summed time (ms, calls, name):')
    for kernel, count, us in top:
        print(f'{us/1000:10.3f} {count:7d}  {kernel}')
    if dm and not top:
        raise RuntimeError(f'no on-device kernel records in {path}; check CUPTI/rocprofiler/PTI (not 0% busy)')
    if not dm:
        print('N/A on CPU')
    costs, floors = Counter(), Counter()
    tf, gb = peaks
    for (length, passes, planes), count in draws.items():
        one = work(a.batch_size, length, passes, planes, **cost_args)
        costs.update({k: val * count for k, val in one.items()})
        if tf is not None:  # an update may hit a different roof than its neighbor
            floors['stream'] += count * max(one['path_flops']/(tf*1e12), one['stream_bytes']/(gb*1e9))
            floors['ideal'] += count * max(one['useful_flops']/(tf*1e12), one['compulsory_bytes']/(gb*1e9))
    result = dict(device=name, backend='rocm' if hip else dev.type, fast=mode, remat=a.remat, attn_kernel=a.attn_kernel,
                  precision='bf16' if run.amp else 'fp32', data_route=route, trace=str(path),
                  updates=a.updates, batch=a.batch_size, warmup=a.warmup, profiled_wall_s=wall,
                  device_busy_fraction=busy, examples_s=a.batch_size*a.updates/wall,
                  new_graph_pairs_in_trace=run.graph_counts()['graph_pairs']-pairs,
                  new_compiles_in_trace=counters['stats']['unique_graphs']-compiled,
                  length_passes_label_planes_counts=[[*key, count] for key, count in sorted(draws.items())],
                  est_path_TFLOP_s=costs['path_flops']/1e12/wall, est_useful_TFLOP_s=costs['useful_flops']/1e12/wall,
                  modeled_stream_GB_s=costs['stream_bytes']/1e9/wall, peak_TFLOP_s=tf, peak_GB_s=gb)
    if tf is not None:
        result.update(est_tensor_peak_fraction=result['est_path_TFLOP_s']/tf,
                      modeled_bw_peak_fraction=result['modeled_stream_GB_s']/gb)
        for label, tmin in floors.items():
            result[label + '_SOL_examples_s'] = a.batch_size * a.updates / tmin
            result[label + '_SOL_fraction'] = tmin / wall
    elif dm:
        print('No board-specific peak known; supply --peak-tflops and --peak-gbs for SOL fractions.')
    if result['new_graph_pairs_in_trace'] or result['new_compiles_in_trace']:
        print('WARNING: compile/capture inside the trace; increase --warmup before comparing rates.')
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


if __name__ == '__main__':
    main()
