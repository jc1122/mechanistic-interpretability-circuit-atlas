"""G2: two unhalted reads of a paired trajectory, then a fixed stock G1 regression subset.

From SOFT/train: python -m lfc.stage2.gate2 --checkpoint NET --tasks chase --out-dir OUT
Run the identical command with the bare base and a fresh OUT for the transfer control.
"""
import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .. import bench, gate, isa, isa_eval, mixture, skills, tasks, vocab
from ..handbuilt.single.run import bypassed
from . import specialist


# Byte-identical copies of these two small files can be staged outside the repo.
BARS_SHA = 'a8f5f2996cf2640b75f6e606c027d7681cc73c361cc0e47d19bba8bdcea63ae7'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def default_bars():
    rel = Path('runs/analysis/reads/lfc_stage2/g2_bars_v1.json')
    return next((d / rel for d in Path(__file__).resolve().parents if (d / rel).is_file()), Path(rel.name))


def pinned_json(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f'wrong bars SHA256: {path}')
    return json.loads(data)


def task_module(name):
    return import_module(f'.task_{name}', __package__)


def new_cases(a, bars, read_type):
    """Use each module's public geometry, never its training sampler or trace clock."""
    for name in a.tasks:
        mod = task_module(name)
        task = getattr(mod, 'TASK', name)
        wanted = bars['new_bins'][name]
        if a.bin and a.bin not in {f'{s}/{b}' for s, bins in wanted.items() for b in bins}:
            raise ValueError(f'unknown --bin {a.bin} for {name}; use a declared split/bin')
        for split, names in wanted.items():
            lengths = mod.bin_lengths(task, split=split)
            if not names or set(names) - lengths.keys():
                raise ValueError(f'missing declared bins for {name}/{split}: {set(names) - lengths.keys()}')
            for b in names:
                if a.bin and a.bin != f'{split}/{b}':
                    continue
                key = f'{name}/{split}/{b}'
                # Separate new-task screen and deciding streams, identical draws for every net/route.
                seed = bench.split_seed(f'g2/{read_type}/{name}/{b}', split)
                length = lengths[b]
                batch = mod.make_batch(task, a.rows_per_bin, split=split, rng=np.random.default_rng(seed),
                                       max_len=length, bin_weights={b: 1})
                meta = batch['meta']
                if (meta['bin'] != b or meta['task'] != task or
                        any(batch[k].shape != (a.rows_per_bin, length) for k in ('tokens', 'kind', 'target'))):
                    raise ValueError(f'{key}: expected the requested bin, rows and full canvas')
                need = mod.pass_need(task, b) if hasattr(mod, 'pass_need') else meta['need']
                if (isinstance(need, bool) or not isinstance(need, (int, np.integer)) or need < 1 or
                        meta.get('need', need) != need or need != names[b]):
                    raise ValueError(f'{key}: expected public need={names[b]}, got {need}')
                yield key, batch, int(need), seed


def score_new(model, a, key, batch, need, data_seed, seed, policy, misses):
    reads = policy.reads(need)
    n = a.rows_per_bin
    row = dict(n=n, need=need, passes=list(reads), data_seed=data_seed, length=batch['kind'].shape[1],
               batch_key=int(batch['meta']['seed']))
    for skip in (False, True):
        # gate.SkillReadout is also the C5-DONE kit's boundary: attach STATUS once, strip it from IDs.
        probe = gate.SkillReadout(model, a, passes=reads[-1], compact=True, bypass=skip)
        errors = [0, 0]
        for i in range(0, n, a.batch_size):
            part = {k: batch[k][i:i+a.batch_size] for k in ('tokens', 'kind', 'target')}
            pred = probe.predictions(gate.tensors(part, model.config, a.device), seed + i)
            if pred.shape != (reads[-1], *part['kind'].shape):
                raise ValueError(f'{key}: short trajectory or wrong public canvas')
            for j, p in enumerate(reads):
                ids, y, kind = pred[p-1], part['target'], part['kind']
                wrong = np.flatnonzero(~skills.whole_answers(ids == y, kind))
                errors[j] += len(wrong)
                if len(wrong):  # stream every miss, not just the first K or the cells below floor
                    packet = dict(bin=key, seed=seed, route_seed=seed+i, arm='bypass' if skip else 'normal',
                                  read=p, rows=(wrong+i).tolist(), gold=[y[r, kind[r] == 3].tolist() for r in wrong],
                                  pred=[ids[r, kind[r] == 3].tolist() for r in wrong])
                    misses.write(json.dumps(packet, separators=(',', ':'), allow_nan=False) + '\n')
        prefix = 'skip_' if skip else ''
        row[prefix+'errors'] = errors
        row[prefix+'exact_count'] = [n-e for e in errors]
        row[prefix+'exact'] = [(n-e)/n for e in errors]
    return row


@dataclass(frozen=True)
class _ValSteps(isa.Config):
    """Restrict the *iterator*, not the ROM width, instruction law or per-bin task seed."""
    keep: tuple = ()

    def sizes(self, split):
        return [(s, w) for s, w in super().sizes(split) if split == 'val' and s in self.keep]


def stock_counts(row, skip, reads, n):
    def errors(r):
        if (r['n'] != n or [r['room']['exact_pass'], r['exact_pass']] != list(reads) or
                len(r['exact_by_pass']) != reads[-1]):
            raise ValueError('incomplete stock G1 row count or clock')
        return [n - round(r['room']['exact']*n), n - r['exact_count']]
    return dict(n=n, passes=list(reads), errors=errors(row), skip_errors=errors(skip))


def regression(model, a, spec, v4, seed, policy):
    """Delegate the parsers (including per-question chase clocks), ISA execution and verdict to G1."""
    n, parsers = a.rows_per_bin, list(spec['parsing'])
    opts = SimpleNamespace(**(vars(a) | dict(seed=seed, tasks=parsers, g1_bars=None, skip_eval=[], merged=None,
                           isa_extra_passes=0, isa_clock=policy.isa_clock, depth_margin=policy.margin, max_len=256)))
    scores, skip = [gate.g1_skills(net, opts)['tasks'] for net in (model, bypassed(model))]
    bins, hops = {}, {}
    for t, names in spec['parsing'].items():
        if set(names) != scores[t]['by_bin'].keys():
            raise ValueError(f'incomplete or changed G1 panel for {t}')
        for b in names:
            key = f'{t}/{b}' if b.startswith(('val/', 'ood/')) else f'{t}/val/{b}'
            bins[key] = stock_counts(scores[t]['by_bin'][b], skip[t]['by_bin'][b], policy.reads(tasks.pass_need(t, b)), n)
    # G1 judges destinations by actual hop, NOT four answers at the bin's max-hop clock.
    for h, times in spec['chase_hop_multiplicities'].items():
        hops[h] = stock_counts(scores['chase']['by_hop'][h], skip['chase']['by_hop'][h],
                               policy.reads(tasks.PASS_NEED['chase'](int(h))), n*times)

    machine = scores['isa'] = {}
    for ops in ('v1', 'v2'):
        cfg = _ValSteps(**spec['isa_config'], isa_ops=ops, keep=tuple(spec['isa_val_steps']))
        val = isa_eval._execution(model, opts, cfg, 0, policy)['val']
        panel = machine if ops == 'v1' else machine.setdefault('v2', {})
        panel['val'] = val
        for s in cfg.keep:
            r = val['by_steps'][str(s)]
            bins[f'isa/{ops}/val/s{s}'] = stock_counts(r, r['bypass'], policy.reads(s*policy.isa_clock), n)
    recast = machine['recast'] = {}
    cfg = isa.Config(**spec['isa_config'])  # recasts use the original v1 wire
    for t in spec['recast']:
        steps, regs = isa_eval.RECAST[t]
        reads = policy.reads(steps*policy.isa_clock)
        batch = isa_eval.recast_batch(t, n, cfg, opts.max_len)
        r = recast[t] = isa_eval.score(model, opts, batch, reads[-1], queries=len(regs), reads=reads)
        bins[f'recast/{t}'] = stock_counts(r, r['bypass'], reads, n)

    cuts = dict(parsing=parsers, recast=spec['recast'], isa_exact=['val_overall'],
                isa_v2_exact=['val_overall'], pass_gain_pp=['isa_val'])
    bars = {item: {key: v4[item][key] for key in names} for item, names in cuts.items()}
    return dict(**gate.g1_verdict(scores, bars, clock=policy.fields()), bins=bins, chase_hops=hops)


@torch.inference_mode()
def evaluate(model, a, bars, v4, misses):
    model.eval()
    gate.check_vocab(model.config, vocab)
    if not model.config.loop_bank or model.config.unshuffled:
        raise ValueError('G2 v1 requires a reusable loop bank')
    if (a.route_ensemble, a.eval_temperature) != (1, 1.):
        raise ValueError('G2 v1 requires independent seed reads at temperature 1')
    if not a.tasks or len(set(a.tasks)) != len(a.tasks) or set(a.tasks) - bars['new_bins'].keys():
        raise ValueError(f'select distinct stage2 tasks from {list(bars["new_bins"])}')
    if min(a.rows_per_bin, a.batch_size) < 1:
        raise ValueError('require positive --rows-per-bin and --batch-size')
    deciding = a.rows_per_bin >= bars['deciding_rows_per_bin'] and not a.bin
    if a.deciding and not deciding:
        raise ValueError('--deciding requires the full declared panel and >=1024 rows/bin')
    if a.bin and len(a.tasks) != 1:
        raise ValueError('--bin is a one-task diagnostic only')
    mode = ('deciding' if deciding else 'screen' if not a.bin and a.rows_per_bin >= bars['screen_rows_per_bin']
            else 'diagnostic')
    policy = gate.ReadClock(tasks.ISA_PASSES, bars['multipliers'][1], True)
    if list(policy.reads(1)) != bars['multipliers']:
        raise ValueError('G2/stock read clock mismatch')
    floor = Fraction(str(bars['exact_floor']))
    seeds = bars['route_seeds']
    panels = {str(s): dict(bins={}) for s in seeds}
    for key, batch, need, data_seed in new_cases(a, bars, 'deciding' if deciding else 'screen'):
        for s in seeds:
            panels[str(s)]['bins'][key] = score_new(model, a, key, batch, need, data_seed, s, policy, misses)
    expected = {f'{t}/{split}/{b}' for t in a.tasks for split, names in bars['new_bins'][t].items() for b in names
                if not a.bin or a.bin == f'{split}/{b}'}
    for s in seeds:
        p = panels[str(s)]
        if not expected or expected != p['bins'].keys():
            raise ValueError(f'incomplete new-task panel, seed {s}')
        p['regression'] = regression(model, a, bars['regression'], v4, s, policy)
        p['stock_status'] = p['regression']['status']
        bins = p['bins'].values()  # totals are descriptive only, never the bar
        p['judged_rows'] = sum(r['n'] for r in bins)
        p['normal_errors'] = [sum(r['errors'][j] for r in bins) for j in (0, 1)]
        p['skip_exact_counts'] = [sum(r['skip_exact_count'][j] for r in bins) for j in (0, 1)]
        p['below_100'], p['below_floor'], p['skip_at_floor'] = [], [], []
        for key, r in p['bins'].items():
            r['depth_supported'] = []
            for j, tick in enumerate(r['passes']):
                cell = f'{key}@{tick}'
                passed = floor.denominator*r['exact_count'][j] >= floor.numerator*r['n']
                skip_passed = floor.denominator*r['skip_exact_count'][j] >= floor.numerator*r['n']
                r['depth_supported'].append(passed and not skip_passed)
                if r['errors'][j]:
                    p['below_100'].append(cell)
                if not passed:
                    p['below_floor'].append(cell)
                if skip_passed:
                    p['skip_at_floor'].append(cell)
        p['task_status'] = {t: 'PASS' if p['stock_status'] == 'PASS' and
                            not any(k.startswith(t+'/') for k in p['below_floor']) else 'FAIL' for t in a.tasks}
    passed = all(v == 'PASS' for p in panels.values() for v in p['task_status'].values())
    status = ('INCOMPLETE' if mode == 'diagnostic' else 'PASS') if passed else 'FAIL'
    return dict(gate=bars['gate'], status=status, read_type=mode, report_only=not deciding,
                tasks=a.tasks, selected_bin=a.bin, rows_per_bin=a.rows_per_bin, batch_size=a.batch_size,
                route_ensemble=1, eval_temperature=1., seed=panels, misses='misses.jsonl',
                checkpoint=str(a.checkpoint), net_mode=model.config.mode, device=a.device,
                done_slot=getattr(model.config, 'done_slot', False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--tasks', '--task', type=mixture.csv, required=True, help='comma-separated stage2 module IDs')
    p.add_argument('--out-dir', type=Path, required=True, help='fresh directory: summary.json and misses.jsonl')
    p.add_argument('--bars', type=Path, default=default_bars())
    p.add_argument('--g1-bars', type=Path, help='staged copy of G1 bars v4 (SHA checked)')
    p.add_argument('--rows-per-bin', type=int, help='default 256; >=1024 for a deciding read')
    p.add_argument('--deciding', action='store_true', help='default to 1024 and reject a short/partial read')
    p.add_argument('--bin', help='diagnostic only: one declared split/bin for one task; still runs regression')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', default='cpu')
    a = p.parse_args(argv)
    bars = pinned_json(a.bars, BARS_SHA)
    g1 = bars['regression']
    v4 = pinned_json(a.g1_bars or a.bars.parent / g1['bars'], g1['sha256'])
    if a.rows_per_bin is None:
        a.rows_per_bin = bars['deciding_rows_per_bin' if a.deciding else 'screen_rows_per_bin']
    a.eval_temperature, a.route_ensemble = 1., 1
    sha = digest(a.checkpoint)
    model = specialist.load(a.checkpoint, device=a.device)
    a.out_dir.mkdir(parents=True, exist_ok=False)
    with (a.out_dir / 'misses.jsonl').open('x') as misses:
        report = evaluate(model, a, bars, v4, misses)
    report['receipt'] = dict(checkpoint_sha256=sha, bars_sha256=BARS_SHA, g1_bars_sha256=g1['sha256'],
                             generator_sha256={t: digest(Path(task_module(t).__file__)) for t in a.tasks})
    path = a.out_dir / 'summary.json'
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(report, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)
    print(f'{report["read_type"]} {report["status"]}: {path}')
    return report


if __name__ == '__main__':
    raise SystemExit(0 if main()['status'] == 'PASS' else 2)
