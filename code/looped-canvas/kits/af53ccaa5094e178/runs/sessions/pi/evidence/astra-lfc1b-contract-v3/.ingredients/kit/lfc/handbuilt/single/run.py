"""Build a single-block net, save it as safetensors (round-trip checked) and score it with the real G1 skill gate
on CPU, with the skip control (the same net, gate path, bins, seeds and reads, every pass bypassed). Optionally
check every writable slot at every pass against the micro-trace.

Run from SOFT/train (4 threads):
  python -m lfc.handbuilt.single.run --net block --tasks isa,copy,reverse --rows 16 --summary S.json
  python -m lfc.handbuilt.single.run --net block --tasks - --trace 1:16,8:16,16:16,32:32,64:64 --summary T.json
Add --net general for the full v3 panel and the legacy OOD supplement (see GENERAL.md).
Weights and the full gate JSON go to /tmp/lfc_handbuilt_v2/ or, for general, /tmp/lfc_handbuilt_general/.
"""
import argparse
import copy
import importlib
import hashlib
import json
import time

import torch

from pathlib import Path

from ... import checkpoint as ck, tasks as T
from . import core, isa_single as S

CLOCK = '--isa-clock 4 --depth-margin 4 --isa-extra-passes 2'  # ISA read at 2x and 4x of 4 passes/step (+2)


def bypassed(model):
    """The skip control: the same LFC (shared weights) with its loop bank bypassed on every pass (prelude + coda
    only). A shallow copy, so the gate still sees an LFC; its forward forces bypass whatever the caller passes."""
    m = copy.copy(model)
    fwd = model.forward

    def forward(*args, **kw):
        kw['bypass'] = True
        return fwd(*args, **kw)
    m.forward = forward
    return m


def round_trip(model, path):
    back = ck.load(path)
    a, b = model.state_dict(), back.state_dict()
    return (back.config == model.config and back.train_streams == model.train_streams
            and back.temperature == model.temperature and set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a))


def _row(b, need):
    ebp = b['exact_by_pass']
    first = next((i + 1 for i in range(len(ebp)) if min(ebp[i:]) == 1.0), None)
    out = dict(n=b['n'], need=need, at_need=ebp[need - 1] if need <= len(ebp) else None,
               room_pass=b.get('room', {}).get('exact_pass'), room=b.get('room', {}).get('exact'),
               hold_pass=b.get('exact_pass', len(ebp)), hold=b['exact'], exact_from=first)
    if 'bypass' in b:
        out['bypass_max'] = max(b['bypass']['exact_by_pass'])
    return out


def summary(rep, skip=None):
    """Per bin: exact at 1x need, at the room read (2x) and the hold read (4x), the first pass from which every
    later pass is exact, and the best bypassed exact rate over all passes."""
    out = {}
    isa = rep['tasks'].get('isa')
    if isa:
        for tag, base in (('v1', isa), ('v2', isa.get('v2', {}))):
            for split in ('val', 'ood'):
                for s, b in base.get(split, {}).get('by_steps', {}).items():
                    out[f'isa/{tag}/{split}/s{s}'] = _row(b, 4 * int(s) + 2)
        for k, b in isa.get('recast', {}).items():
            out[f'recast/{k}'] = _row(b, (b['room']['exact_pass'] - 2) // 2 + 2 if 'room' in b else 1)
    for task, res in rep['tasks'].items():
        if task == 'isa':
            continue
        for name, b in res['by_bin'].items():
            row = _row(b, T.pass_need(task, name))
            if skip is not None:
                row['bypass_max'] = max(skip['tasks'][task]['by_bin'][name]['exact_by_pass'])
            out[f'{task}/{name}'] = row
    return out


def trace_check(model, tk, bins, rows, mults):
    """Every writable slot at every pass against isa_single.micro_trace (not only the answer), v1 and v2."""
    out = {}
    for mult in mults:
        for ops in ('v1', 'v2'):
            for steps, length in bins:
                batch = S.isa_batch(rows, steps, length, ops, seed=100 + steps)
                res = S.check(model, tk, batch, mult * (4 * steps + 2))
                out[f'{ops}/s{steps}/L{length}/x{mult}'] = res
                print('trace', ops, steps, length, f'x{mult}', res, flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--net', choices=('block', 'isa_single', 'general'), default='block')
    p.add_argument('--tasks', help="gate tasks ('-' skips the gate; general defaults to the full v3 panel)")
    p.add_argument('--positions', choices=('learned', 'formula'), default='learned')
    p.add_argument('--rows', type=int, default=16)
    p.add_argument('--clock', default=CLOCK, help="extra gate flags ('-' for the default reads)")
    p.add_argument('--trace', default='', help="micro-trace check bins steps:length,... (e.g. 1:16,16:16,64:64)")
    p.add_argument('--trace-mult', default='1,4', help='passes = mult * (4 steps + 2)')
    p.add_argument('--parser-trace', action='store_true', help='general: check all parser slot states, val/ood to 4x')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--tag', default=None)
    p.add_argument('--summary', default=None, help='write the compact summary JSON here')
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    tag = a.tag or a.net
    net = importlib.import_module(f'{__package__}.{a.net}')
    tasks = a.tasks or (','.join(net.TASKS) if a.net == 'general' else 'isa,copy,reverse')
    names = [] if tasks == '-' else tasks.split(',')
    extra = () if a.clock == '-' else tuple(a.clock.split())
    if a.positions != 'learned':
        p.error('these ISA-based nets require the learned segment position table')
    model, tk = net.build()
    out_dir = net.OUT if a.net == 'general' else core.OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'{tag}.safetensors'
    ck.save(path, model)
    rt = round_trip(model, path)
    if not rt:
        raise ValueError('architecture/weight round trip failed')
    usage = model.usage
    model = ck.load(path).eval()  # score the export, not just the pre-serialization instance
    model.usage = usage
    print('saved', path, 'round_trip', rt, flush=True)
    t0 = time.time()
    cfg = model.config
    out = dict(net=a.net, config=dict(width=cfg.width, heads=cfg.heads, bank_size=cfg.bank_size, mlp_mult=cfg.mlp_mult,
                                      positions=cfg.positions),
               round_trip=rt, usage=model.usage)
    if a.net == 'general':
        out['weights_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    if names:
        gate_kw = dict(rows=a.rows, extra=extra, repo='.' if Path(core.BARS).is_file() else None)
        rep = core.gate(model, names, **gate_kw)
        parsing = [t for t in names if t != 'isa']
        skip = core.gate(bypassed(model), parsing, **gate_kw) if parsing else None
        rep['usage'], rep['round_trip'] = model.usage, rt
        (out_dir / f'gate_{tag}.json').write_text(json.dumps(dict(gate=rep, skip=skip), indent=1, default=str))
        metrics = rep['checks'].get('parsing', {}).get('metrics', {})
        out.update(gate_argv=dict(tasks=names, rows=a.rows, clock=list(extra)), status=rep['status'],
                   checks={k: v['status'] for k, v in rep['checks'].items()},
                   parsing_status={k: v['status'] for k, v in metrics.items()}, bins=summary(rep, skip))
        if 'chase' in parsing and extra:
            out['chase_hops'] = {}
            for h, curve in rep['tasks']['chase']['by_hop'].items():
                out['chase_hops'][h] = _row(curve, T.PASS_NEED['chase'](int(h)))
                out['chase_hops'][h]['bypass_max'] = max(skip['tasks']['chase']['by_hop'][h]['exact_by_pass'])
        for k, v in out['bins'].items():
            print(k, v)
        print('status', out['status'], out['checks'], flush=True)
    if names and a.net == 'general':
        from . import general_ood
        out['supplemental_ood'] = general_ood.score(model, names, a.rows)
    if a.trace:
        bins = [tuple(map(int, b.split(':'))) for b in a.trace.split(',')]
        out['trace'] = trace_check(model, tk, bins, a.rows, [int(m) for m in a.trace_mult.split(',')])
    if a.parser_trace:
        if a.net != 'general':
            p.error('--parser-trace needs --net general')
        from . import general_parse_trace
        out['parser_trace'] = general_parse_trace.check(model, names or net.TASKS, a.rows)
    out['seconds'] = round(time.time() - t0)
    if a.summary:
        with open(a.summary, 'w') as f:
            json.dump(out, f, indent=1, default=str)
    print('time', out['seconds'], 's')


if __name__ == '__main__':
    main()
