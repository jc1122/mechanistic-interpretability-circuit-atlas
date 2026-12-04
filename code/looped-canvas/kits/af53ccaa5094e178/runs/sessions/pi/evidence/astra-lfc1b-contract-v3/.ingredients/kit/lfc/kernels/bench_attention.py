"""Time of the attention pair against PyTorch's, per window shape: python -m lfc.kernels.bench_attention.

Variants: pytorch (SDPA of the window rows over the canvas's keys) and wN (split_attention() at N warps: the
same keys plus the window's own rows as a second key set). On CUDA a variant runs --reps times inside one CUDA
graph and the graph is replayed, so host launches are not in the number (the last line's graph_replay says so;
a replay that did not rerun the pair falls back). Elsewhere (ROCm, XPU, the CPU interpreter) it is a
synchronized eager loop, launches included. One JSON line per shape and variant, then the mean over the R1 mix
of execution lengths. A per-call time: attention.WARPS is set from the time of a whole update.
"""
import argparse
import json
from statistics import median
from time import perf_counter

import torch

from .. import buckets, mixture, profile_step, trainer
from . import attention

ROUND4 = ((94, 24), (67, 32), (40, 32), (118, 15))  # (execution length, window) of round 4 v3, ISA first


def r1_shapes():
    """{(length, window): share of updates} of the R1 recipe with --buckets auto --write-window on."""
    fit = profile_step.r1(256, 1000)
    fit.buckets = buckets.parse_buckets('auto')
    _, tasks = trainer.data_modules()
    spec = trainer.data_spec(fit, mixture.task_names(fit, tasks))
    windows, share = buckets.write_windows(spec), {}
    for length, count in buckets.length_histogram(spec).items():
        canvas = buckets.canvas_length(length, spec['max_len'], spec['buckets'])
        share[canvas, windows[canvas]] = share.get((canvas, windows[canvas]), 0) + count / spec['steps']
    return share


def replay_runs_the_pair(device):
    """Whether a replayed CUDA graph reruns both kernels: a capture that missed a launch would time nothing."""
    g = torch.Generator().manual_seed(0)
    q, k, v, kw, vw = (torch.randn(2, n, 4, 16, generator=g).to(device, torch.bfloat16).requires_grad_()
                       for n in (5, 23, 23, 5, 5))
    keep, live = (torch.ones(2, n, dtype=torch.bool, device=device) for n in (23, 5))

    def both():
        out = attention.split_attention(q, k, v, keep, kw, vw, live)
        return out, *torch.autograd.grad(out, (q, k, v, kw, vw), torch.ones_like(out))

    both()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = both()
    with torch.no_grad():
        q.mul_(-.5)
    graph.replay()
    return all(torch.equal(x, y) for x, y in zip(captured, both()))


def call_us(call, device, replay, reps, replays):
    sync = getattr(getattr(torch, device, None), 'synchronize', lambda: None)
    for _ in range(3):  # compile and warm up outside the capture
        call()
    sync()
    if replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(reps):
                call()
        run = graph.replay
    else:
        def run():
            for _ in range(reps):
                call()
    times = []
    for _ in range(4):  # the first round is a warm-up
        sync()
        start = perf_counter()
        for _ in range(replays):
            run()
        sync()
        times.append((perf_counter() - start) / (reps * replays) * 1e6)
    return median(times[1:])


def measure(variant, device, replay, batch, length, window, width, heads, reps, replays):
    g = torch.Generator().manual_seed(length)
    q, k, v, grad = (torch.randn(batch, n, heads, width // heads, generator=g).to(device, torch.bfloat16)
                     for n in (window, length, length, window))
    keep = (torch.rand(batch, length, generator=g) > .1).to(device)
    keep[:, 0] = True
    leaves = [t.requires_grad_() for t in (q, k, v)]
    if variant == 'pytorch':
        def op():
            return attention._reference(q, k, v, keep)
    else:
        attention.WARPS = int(variant[1:])
        own = [torch.randn(batch, window, heads, width // heads, generator=g).to(device, torch.bfloat16).requires_grad_()
               for _ in range(2)]
        live = torch.ones(batch, window, dtype=torch.bool, device=device)
        leaves += own

        def op():
            return attention.split_attention(q, k, v, keep, *own, live)

    def forward():
        with torch.no_grad():
            return op()

    def both():
        return torch.autograd.grad(op(), leaves, grad)

    return dict(forward_us=call_us(forward, device, replay, reps, replays),
                forward_backward_us=call_us(both, device, replay, reps, replays))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cuda', 'xpu', 'cpu'), default='cuda', help='cuda also for ROCm')
    p.add_argument('--variants', default='pytorch,w1,w2,w4', help='pytorch, wN (the kernel pair at N warps)')
    p.add_argument('--reps', type=int, default=20)
    p.add_argument('--replays', type=int, default=50)
    a = p.parse_args()
    variants = a.variants.split(',')
    if any(v != 'pytorch' and not (v[:1] == 'w' and v[1:].isdigit()) for v in variants):
        p.error('--variants takes pytorch and wN')
    default = attention.WARPS
    replay = a.device == 'cuda' and not torch.version.hip and replay_runs_the_pair(a.device)
    cells = [('r1', 256, 64, shape, share) for shape, share in sorted(r1_shapes().items())]
    cells += [('round4', 64, width, shape, None) for width in (128, 256) for shape in ROUND4]
    mix = {v: dict(forward_us=0., forward_backward_us=0.) for v in variants}
    for name, batch, width, (length, window), share in cells:
        for variant in variants:
            row = dict(recipe=name, batch=batch, width=width, length=length, window=window, share=share, variant=variant)
            try:
                row.update(measure(variant, a.device, replay, batch, length, window, width, 4, a.reps, a.replays))
                if share is not None and mix[variant] is not None:
                    for key in mix[variant]:
                        mix[variant][key] += share * row[key]
            except Exception as e:  # a variant that does not compile or fit must not hide the others
                row['error'] = f'{type(e).__name__}: {e}'[:400]
                if share is not None:
                    mix[variant] = None
            finally:
                attention.WARPS = default
            print(json.dumps(row), flush=True)
    print(json.dumps(dict(r1_mix_per_call=mix, graph_replay=replay,
                          card=torch.cuda.get_device_name() if a.device == 'cuda' else a.device,
                          torch=torch.__version__, triton=attention.triton.__version__)), flush=True)


if __name__ == '__main__':
    main()
