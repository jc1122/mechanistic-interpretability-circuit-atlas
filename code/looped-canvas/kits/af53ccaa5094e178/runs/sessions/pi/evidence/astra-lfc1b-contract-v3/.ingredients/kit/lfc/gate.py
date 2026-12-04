"""§7 gates: paired, full-budget validation, equal weight per bin, tasks judged separately."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from . import bench, checkpoint as ck, isa_eval, mixture, skills, sudoku, tasks, vocab
from .clock import ReadClock
from .model import LFC
from .measure import RouteProbe, eval_args, exact_spread, swap_routes
from .row_exit import SkillReadout
from .trainer import check_vocab, tensors

DEPTH_TASKS = {'s5', 'chase', 'sudoku'}  # Z60 is the cyclic control for S5.
SCOPE = 'nonempty-answer'
LEGACY_PARSING = ('copy', 'reverse', 'chase', *tasks.TABLE_TASKS)
G1_BAR_NAMES = {
    'isa_exact': {f'{split}_{cut}' for split in ('val', 'ood') for cut in ('overall', 'steps', 'opcode')},
    'pass_gain_pp': ('isa_val', 'isa_ood', 'chase'),
    'isa_v2_exact': ('val_overall', 'ood_overall'),
    'parsing': (*LEGACY_PARSING, *tasks.LANG_TASKS),
    'recast': isa_eval.RECAST.keys(),
}


def val_bins(source, task, cap, rows, *, small_groups=False):
    """Yield one bin at a time. Trim PAD only; no omitted long generated bins."""
    split = 'ood' if source.split == 'ood' else 'val'
    rng = np.random.default_rng(bench.split_seed(task, split))
    if task != 'sudoku':
        lengths = tasks.bin_lengths(task, split=split)
        selected = {b for b in lengths if not small_groups or b.startswith(('n2/', 'n4/'))}
        need = max(lengths[b] for b in selected)
        if need > cap:
            raise ValueError(f'{task} needs --max-len >= {need} to gate every selected {split} bin')
        for name, length in lengths.items():
            if name not in selected:
                rng.integers(1 << 63, dtype=np.uint64)  # one batch key: retain the original val rows
                continue
            yield name, source.batch(task, rows, rng=rng, max_len=length, bin_weights={name: 1}), {}
        return
    if cap < sudoku.BOARD_CELLS:
        raise ValueError(f'sudoku needs --max-len >= {sudoku.BOARD_CELLS}')
    # Materialize only the small held-out view. No replacement to pad sparse bins.
    q, ans = source.puzzles.questions, source.puzzles.answers
    bins = np.array([sudoku.givens_bin(n) for n in (q > 0).sum(1)])
    for name in sorted({sudoku.givens_bin(n) for n in range(sudoku.BOARD_CELLS)}):
        pool = np.flatnonzero(bins == name)
        if not len(pool):
            yield name, None, {'available': 0, 'distinct_rows': 0}
            continue
        idx = rng.permutation(pool)[:rows]
        yield name, sudoku.encode_puzzles(q[idx], ans[idx], vocab=vocab, split='val'), {
            'available': len(pool), 'distinct_rows': len(np.unique(idx))}


def fit_majority(source, model, task, cap, rows, batch_size):
    """Absolute canvas slot within task/bin, on non-EMPTY supervised symbols only."""
    counts, fit_rows = {}, {}
    length = max([cap, *(s['max_len'] for s in model.train_streams)])

    def observe(batch):
        target = batch['target']
        bins = np.asarray(bench._row_bins(batch))
        for name in np.unique(bins):
            y = target[bins == name]
            r, col = np.nonzero((y != -100) & (y != vocab.EMPTY))
            if name not in counts:
                counts[name] = np.zeros((length, vocab.size()), np.int64)
            np.add.at(counts[name], (col, y[r, col]), 1)
            fit_rows[name] = fit_rows.get(name, 0) + len(y)

    for batch in mixture.fit_batches(source, model, task):
        observe(batch)
    stream = 'checkpoint train stream'
    if not counts:  # also supports v1 checkpoints predating mixed-stream metadata
        stream = 'reference train stream (seed 1)'
        rng = np.random.default_rng(1)
        if task == 'sudoku':
            for _ in range(0, 4 * rows, batch_size):
                observe(source.batch(task, batch_size, rng=rng, max_len=sudoku.BOARD_CELLS))
        else:
            for name, size in tasks.bin_lengths(task).items():
                if size <= cap:
                    observe(source.batch(task, rows, rng=rng, max_len=size, bin_weights={name: 1}))
    if not counts:
        raise ValueError(f'no fitting train bins for majority predictor on {task}')
    # Ties go to the lowest ID; unseen slots back off to the bin majority.
    # Entirely unseen bins get the task prior AND are marked unfitted in G1.
    task_prior = sum(c.sum(0) for c in counts.values()).argmax()
    predictors = {b: np.where(c.any(1), c.argmax(1), c.sum(0).argmax()) for b, c in counts.items()}
    return predictors, task_prior, fit_rows, stream


def read_skip_evals(paths, names):
    """bench eval writes one task per file. Never substitute pooled exact for a bin."""
    evals = {}
    for path in paths:
        record = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(record, dict) or (record.get('model'), record.get('split')) != ('B1', 'val'):
            raise ValueError(f'--skip-eval {path}: expected a B1 bench eval on val')
        task, bins = record.get('task'), record.get('by_bin')
        if task not in names or task in evals:
            raise ValueError(f'--skip-eval {path}: unexpected or duplicate task {task!r}')
        if not isinstance(bins, dict):
            raise ValueError(f'--skip-eval {path}: expected by_bin measurements')
        for name, row in bins.items():
            if (not isinstance(row, dict) or type(row.get('n')) is not int or row['n'] < 1 or
                    type(row.get('exact_match')) not in (int, float) or not 0 <= row['exact_match'] <= 1):
                raise ValueError(f'--skip-eval {path}: invalid n or exact_match for bin {name!r}')
        evals[task] = str(path), bins
    return evals


def variants(model, merged):
    c = model.config
    if c.mode == 'language':
        return {'normal': (model, {}), 'bypass': (model, {'bypass': True})}
    if c.mode == 'specialist':
        probes = {'off': (model, {})}
        if c.light_slots:
            probes['on'] = (model, {'light_p': 1.})
        return probes
    pins = swap_routes(c)
    probes = {k: (model, {'pinned': v}) for k, v in pins.items() if k == 'pinned' or k.startswith('within/')}
    probes.update(normal=(model, {}), reverse=(model, {'pinned': pins['pinned'][::-1]}), merged=(merged, {}))
    return probes


def score_bin(model, probes, batch, batch_size, seed, device, *, route_ensemble=1, eval_temperature=1.):
    language = model.config.mode == 'language'
    scores = {k: RouteProbe(net, vocab.EMPTY, SCOPE, route_ensemble, eval_temperature,
                            per_pass=language and k == 'normal', cpu_routes=True, **kw) for k, (net, kw) in probes.items()}
    for i in range(0, len(batch['kind']), batch_size):
        part = {k: batch[k][i:i+batch_size] for k in ('tokens', 'kind', 'target')}
        data = tensors(part, model.config, device)
        for probe in scores.values():
            probe.add(*data, seed + i, 0., 0.)  # identical rows, full depth, no settling
    curves = scores['normal'].curves if language else []
    return {k: v.report() for k, v in scores.items()}, [p.report() for p in curves]


def task_gate(model, probes, train, val, task, a, skip_eval=None):
    c = model.config
    by_bin, missing = {}, []
    if c.mode == 'language':
        skip_path, b1_bins = skip_eval or (None, {})
        predictors, prior, fit_rows, stream = fit_majority(train, model, task, a.max_len, a.rows_per_bin, a.batch_size)
    for i, (name, batch, info) in enumerate(val_bins(val, task, a.max_len, a.rows_per_bin)):
        if batch is None:
            missing.append(name)
            continue
        scores, curve = score_bin(model, probes, batch, a.batch_size, a.seed + i*a.rows_per_bin, a.device,
                                  route_ensemble=a.route_ensemble, eval_temperature=a.eval_temperature)
        deployed = 'off' if c.mode == 'specialist' else 'normal'
        row = by_bin[name] = dict(rows=len(batch['kind']), route_spread=scores[deployed]['route_spread'], **info)
        if c.mode == 'language':
            y = batch['target']
            readable = (y != -100) & (y != vocab.EMPTY)
            pred = predictors[name][:y.shape[1]] if name in predictors else prior
            b1 = b1_bins.get(name, {})
            row.update(majority_top1=float(((pred == y) & readable).sum() / readable.sum()),
                       fit_rows=fit_rows.get(name, 0), skip_exact=b1.get('exact_match'), skip_rows=b1.get('n', 0),
                       bypass_exact_lower_bound=scores['bypass']['answer_exact'],
                       per_pass=[dict(readout_top1=s['nonempty_readout_accuracy'], effective_rank=s['effective_rank'],
                                      exact=s['answer_exact']) for s in curve])
        else:
            row['loss'] = {k: v['loss'] for k, v in scores.items()}
            row['exact'] = {k: v['answer_exact'] for k, v in scores.items()}
    if not by_bin:
        raise ValueError(f'no validation examples for {task}')
    # Macro-average exact across bins *for each seed* before measuring route variance.
    rates = zip(*(r['route_spread']['by_seed'] for r in by_bin.values()), strict=True)
    out = dict(by_bin=by_bin, missing_val_bins=missing, depth_task=task in DEPTH_TASKS,
               route_spread=exact_spread([fmean(bins) for bins in rates]))
    checks = dict(val_bins_complete=not missing and all(r['rows'] == a.rows_per_bin for r in by_bin.values()))
    if c.mode == 'language':
        majority = fmean(r['majority_top1'] for r in by_bin.values())
        curve = [{k: fmean(r['per_pass'][t][k] for r in by_bin.values()) for k in ('readout_top1', 'effective_rank', 'exact')}
                 for t in range(c.depth)]
        for t, s in enumerate(curve, 1):
            s['pass'] = t
            s['advantage_pp'] = 100 * (s['readout_top1'] - majority)
        skip = [r['skip_exact'] for r in by_bin.values()]
        complete = not missing and None not in skip
        out.update(majority_top1=majority, majority_source=stream, per_pass=curve, skip_eval=skip_path,
                   full_minus_skip_pp=100 * (curve[-1]['exact'] - fmean(skip)) if complete else None)
        checks.update(fit_all_bins=all(r['fit_rows'] > 0 for r in by_bin.values()),
                      readout=all(s['advantage_pp'] >= 5 for s in curve), rank=all(s['effective_rank'] >= 8 for s in curve))
        if out['depth_task']:
            checks['skip'] = complete and max(skip) <= .10
    else:
        loss = {key: fmean(r['loss'][key] for r in by_bin.values()) for key in probes}
        exact = {key: fmean(r['exact'][key] for r in by_bin.values()) for key in probes}
        if c.mode == 'specialist':
            gap = abs(loss['off'] - loss['on']) if 'on' in loss else None
            out.update(zero_light_exact=exact['off'], loss_off=loss['off'], loss_on=loss.get('on'), abs_light_gap=gap)
            if gap is not None:
                checks['light_gap'] = gap <= .05
            if out['depth_task']:
                checks['zero_light_exact'] = exact['off'] >= .80
        else:
            siblings = {k: abs(v - loss['pinned']) for k, v in loss.items() if k.startswith('within/')}
            reversal, merge = loss['reverse'] - loss['pinned'], abs(loss['merged'] - loss['normal'])
            out.update(sibling_abs_delta_loss=siblings, reversal_delta_loss=reversal, merge_abs_delta_loss=merge,
                       unmerged_exact=exact['normal'], merged_exact=exact['merged'])
            checks.update(siblings=max(siblings.values()) <= .02, reversal=reversal >= .20,
                          merge=merge <= .05, merged_exact=exact['merged'] >= .80)
    out.update(checks=checks, status='PASS' if all(checks.values()) else 'FAIL')
    return out


def g1_verdict(scores, bars, *, fixed_depth=False, clock=None):
    """Apply named floors to the existing G1 curves, without another model readout."""
    if not isinstance(bars, dict):
        raise ValueError('--g1-bars: expected a JSON object')
    for item, floors in bars.items():
        if item == '_comment':
            continue
        if item not in G1_BAR_NAMES:
            raise ValueError(f'--g1-bars: unknown item {item!r}')
        if not isinstance(floors, dict):
            raise ValueError(f'--g1-bars: {item} must be an object of named floors')
        for name, bar in floors.items():
            if name not in G1_BAR_NAMES[item]:
                raise ValueError(f'--g1-bars: unknown bar {item}.{name}')
            if not (type(bar) is int or (type(bar) is float and np.isfinite(bar))):
                raise ValueError(f'--g1-bars: {item}.{name} must be a finite number')

    cuts = {}

    def floor(item, name, values):
        bar = bars.get(item, {}).get(name)
        status = 'NOT_APPLIED'
        if bar is not None and fixed_depth and item == 'pass_gain_pp':
            status = 'N/A'
        elif bar is not None:
            ok = values and all(v is not None and v >= bar for v in values.values())
            status = 'PASS' if ok else 'FAIL'
        cuts.setdefault(item, {})[name] = dict(status=status, bar=bar, observed=values)

    # Keep a floor's old aggregation (e.g. macro across ISA step bins), but
    # apply it independently at BOTH recorded endpoints, never their mean/max.
    def observed(rows, field='exact', *, macro=False):
        dual = (clock or {}).get('depth_margin', 0) > 0 or any('room' in r for r in rows.values())
        out = {}
        for mark in (('room', 'hold') if dual else ('',)):
            vals = {b: (r.get('room', {}) if mark == 'room' else r).get(field) for b, r in rows.items()}
            if macro:
                vals = {'exact': fmean(vals.values()) if vals and None not in vals.values() else None}
            out.update({f'{b}@{mark}' if mark else b: v for b, v in vals.items()})
        return out

    isa = scores.get('isa', {})
    for split in ('val', 'ood'):
        panel = isa.get(split, {})
        steps = panel.get('by_steps', {})
        floor('isa_exact', f'{split}_overall', observed(steps, macro=True))
        floor('isa_exact', f'{split}_steps', observed(steps))
        def op_exact(r):
            return (r['n'] - r['errors']) / r['n'] if r['n'] else None
        ops = {op: dict(exact=op_exact(r)) for op, r in panel.get('by_instruction', {}).items()}
        for op, r in panel.get('by_instruction_room', {}).items():
            ops[op]['room'] = dict(exact=op_exact(r))
        floor('isa_exact', f'{split}_opcode', observed(ops))
        floor('pass_gain_pp', f'isa_{split}', observed({s: r for s, r in steps.items() if int(s) > 1}, 'gain_pp'))

        if 'v2' in isa or 'isa_v2_exact' in bars:
            v2 = isa.get('v2', {}).get(split, {})
            rates = observed(v2.get('by_steps', {}), macro=True)
            # A too-short step range (or tiny sample) cannot certify unexecuted extensions.
            covered = all(v2.get('by_instruction', {}).get(op, {}).get('n', 0) for op in ('STI', 'CALL', 'RET'))
            floor('isa_v2_exact', f'{split}_overall', rates if covered else dict.fromkeys(rates))

    for task in G1_BAR_NAMES['parsing']:
        rows = scores.get(task, {}).get('by_hop' if task == 'chase' else 'by_bin', {})
        if task in tasks.LANG_TASKS:
            if task not in scores and task not in bars.get('parsing', {}):
                continue  # preserve legacy verdict schema
            bins = (f'{s}/{b}' for s in ('val', 'ood') for b in tasks.bin_lengths(task, split=s))
            rows = {b: rows.get(b, {}) for b in bins}
        floor('parsing', task, observed(rows))
        if task == 'chase':
            floor('pass_gain_pp', task, observed({h: r for h, r in rows.items() if int(h) > 1}, 'gain_pp'))
    for task in isa_eval.RECAST:
        row = isa.get('recast', {}).get(task, {})
        floor('recast', task, observed({'exact': row}))

    def verdict(checks):
        states = {r['status'] for r in checks.values()}
        return next((s for s in ('FAIL', 'PASS', 'N/A') if s in states), 'NOT_APPLIED')

    checks = {item: dict(status=verdict(v), metrics=v) for item, v in cuts.items()}
    return dict(checks=checks, status='PASS' if verdict(checks) == 'PASS' else 'FAIL')


def g1_skills(model, a):
    if a.skip_eval or a.merged:
        raise ValueError('--g1-skills does not take v7 gate inputs')
    bars = json.loads(a.g1_bars.read_text(encoding='utf-8')) if a.g1_bars is not None else None
    panel = (*LEGACY_PARSING, 's5', 'z60')
    # Old fits/bars retain the exact v8 panel. A v3 bar can also request the
    # new panel on an older checkpoint (including for baseline comparisons).
    limits = bars if isinstance(bars, dict) else {}
    selected = {t for s in model.train_streams for t in s.get('names', ())}
    if isinstance(limits.get('parsing'), dict):
        selected.update(limits['parsing'])
    default = [*panel, *(t for t in tasks.LANG_TASKS if t in selected)]
    if any('isa' in s for s in model.train_streams) or 'isa_v2_exact' in limits:
        default.append('isa')
    names = mixture.task_names(a, tasks, default)
    allowed = (*panel, *tasks.LANG_TASKS, 'isa')
    if set(names) - set(allowed):
        raise ValueError(f'G1 skills tasks must be from {allowed}')
    val, ood = (mixture.Source(vocab, tasks, None, s) for s in ('val', 'ood'))
    policy = ReadClock.resolve(a, model.train_streams)
    if policy.enabled and not isinstance(model, LFC):
        raise ValueError('the learned-clock probe requires a reusable LFC (no fixed/configured baseline budget)')
    default_probe = SkillReadout(model, a)
    def hop_passes(h):
        return policy.reads(tasks.PASS_NEED['chase'](h))
    scores = {}
    for task in names:
        if task == 'isa':
            scores[task] = isa_eval.report(model, a, fixed_depth=default_probe.fixed_depth,
                                           include_v2='isa_v2_exact' in limits, policy=policy)
            continue
        by_bin = {}
        hops = skills.HopCounts((lambda h: hop_passes(h)[-1]) if policy.feasible else None) if task == 'chase' else None
        small = task in ('s5', 'z60')
        extended = task in tasks.LANG_TASKS
        bins = ((f'{source.split}/{name}' if extended else name, batch)
                for source in ((val, ood) if extended else (val,))
                for name, batch, _ in val_bins(source, task, a.max_len, a.rows_per_bin, small_groups=small))
        for b, (name, batch) in enumerate(bins):
            reads = policy.parsing(task, name, default_probe.passes)
            probe = SkillReadout(model, a, passes=reads[-1], compact=True) if policy.enabled else default_probe
            hits = np.zeros(probe.passes, np.int64)
            for i in range(0, a.rows_per_bin, a.batch_size):
                part = {k: batch[k][i:i+a.batch_size] for k in ('tokens', 'kind', 'target')}
                pred = probe.predictions(tensors(part, model.config, a.device), a.seed + b*a.rows_per_bin + i)
                ok = pred == part['target']
                hits += skills.whole_answers(ok, part['kind']).sum(-1)
                if hops is not None:
                    hops.add(part['tokens'], part['kind'], ok)
            curve = skills.exact_curve(hits, a.rows_per_bin, pass_gain=not probe.fixed_depth)
            by_bin[name] = skills.mark_reads(curve, reads) if policy.enabled else curve
        scores[task] = dict(by_bin=by_bin)
        if hops is not None:
            curves = hops.report(pass_gain=not probe.fixed_depth)
            if policy.feasible:
                for h, curve in curves.items():
                    skills.mark_reads(curve, hop_passes(int(h)))
            scores[task]['by_hop'] = curves
    with_ood = set(scores).intersection((*tasks.LANG_TASKS, 'isa'))
    out = dict(gate='G1-skills', report_only=a.g1_bars is None, split='val+ood' if with_ood else 'val',
               checkpoint=str(a.checkpoint), tasks=scores,
               rows_per_bin=a.rows_per_bin, passes=default_probe.passes, seed=a.seed, batch_size=a.batch_size,
               eval_temperature=a.eval_temperature, route_ensemble=a.route_ensemble)
    if policy.enabled:
        out['clock'] = policy.fields()  # passes above is the nominal depth; exact_pass is the actual read
        if model.train_streams and 'max_passes' in model.train_streams[-1]:
            out['clock']['training_max_passes'] = model.train_streams[-1]['max_passes']  # provenance, NOT an eval cap
    if a.g1_bars is not None:
        out.update(g1_verdict(scores, bars, fixed_depth=default_probe.fixed_depth, clock=out.get('clock')))
    return out


@torch.inference_mode()
def evaluate(a):
    if min(a.rows_per_bin, a.max_len, a.batch_size) < 1:
        raise ValueError('row count, canvas cap and batch size must be positive')
    if a.g1_bars is not None and not a.g1_skills:
        raise ValueError('--g1-bars requires --g1-skills')
    if a.isa_extra_passes is not None and (a.isa_extra_passes < 0 or (a.isa_extra_passes and not a.g1_skills)):
        raise ValueError('--isa-extra-passes needs --g1-skills and a nonnegative pass count')
    if (getattr(a, 'eval_stable_k', 0) or getattr(a, 'eval_use_done', False)) and not a.g1_skills:
        raise ValueError('row exit requires --g1-skills')
    if not a.g1_skills and any(getattr(a, k, None) is not None for k in ('answer_from', 'isa_clock', 'depth_margin')):
        raise ValueError('gate clock flags require --g1-skills')
    if a.g1_skills:
        model, info = bench.load_any_checkpoint(a.checkpoint, device=a.device)
        c = model.config
        if info['format'] == ck.FORMAT and c.mode == 'language':
            check_vocab(c, vocab)
        elif info['model'] in ('B2', 'B3'):
            digest = ck.vocab_digest(vocab.VOCAB)
            if ((c.vocab_size, c.pad, c.mask) != (vocab.size(), vocab.PAD, vocab.MASK) or
                    info['extra'].get('vocab_sha256', digest) != digest):
                raise ValueError('baseline checkpoint/task vocabulary mismatch')
        else:
            raise ValueError('--g1-skills needs a language export or a B2/B3 checkpoint')
        return g1_skills(model, a)
    model = ck.load(a.checkpoint, device=a.device)
    c = model.config
    check_vocab(c, vocab)
    if c.adapted or c.mode == 'merged':
        raise ValueError('v7 scaffold/interchange gates do not apply to v8 specialists; use measure or bench')
    merged = None
    if c.mode == 'interchange':
        if c.bank_size < 2 or c.depth < 2:
            raise ValueError('G3 needs the unmerged interchange checkpoint, with siblings and at least two levels')
        merged = ck.load(a.merged, device=a.device) if a.merged else ck.merge(model)
        if (merged.config != replace(c, bank_size=1) or merged.ends_sha256 != model.ends_sha256 or
                merged.temperature != model.temperature):
            raise ValueError('incompatible merged model')
    elif a.merged:
        raise ValueError('--merged only applies to G3')
    names = mixture.task_names(a, tasks, model.train_streams[-1]['names'] if model.train_streams else None)
    if 'isa' in names:
        raise ValueError('use --g1-skills for ISA execution and transfer, not a v7 gate')
    if a.skip_eval and c.mode != 'language':
        raise ValueError('--skip-eval only applies to G1')
    skip_evals = read_skip_evals(a.skip_eval, names)
    train = mixture.Source(vocab, tasks, a.sudoku_cache, 'train')
    # Old checkpoints can't vouch for extra withheld Sudoku rows: canonical val only.
    reserved = any('sudoku' in s['names'] for s in model.train_streams)
    val = mixture.Source(vocab, tasks, a.sudoku_cache, 'gate' if reserved else 'val')
    probes = variants(model, merged)
    scores = {t: task_gate(model, probes, train, val, t, a, skip_evals.get(t)) for t in names}
    gate = {'language': 'G1', 'specialist': 'G2', 'interchange': 'G3'}[c.mode]
    checks = dict(all_tasks=all(r['status'] == 'PASS' for r in scores.values()))
    if gate == 'G2':
        checks = dict(val_bins_complete=all(r['checks']['val_bins_complete'] for r in scores.values()),
                      exact_on_a_depth_task=any(r['checks'].get('zero_light_exact', False) for r in scores.values()))
        if not c.cold:
            checks['light_gap_all_tasks'] = all(r['checks'].get('light_gap', False) for r in scores.values())
    status = 'PASS' if all(checks.values()) else 'FAIL'
    return dict(gate=gate, status=status, cold=c.cold, report_only=c.cold, checks=checks, tasks=scores,
                checkpoint=str(a.checkpoint), merged=str(a.merged) if a.merged else None, split='val', seed=a.seed,
                rows_per_bin=a.rows_per_bin, batch_size=a.batch_size, loss_scope=SCOPE, light_slots=c.light_slots,
                eval_temperature=a.eval_temperature, route_ensemble=a.route_ensemble)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--g1-skills', action='store_true', help='v8 full-depth skill curves, report only unless bars supplied')
    p.add_argument('--g1-bars', type=Path, metavar='FILE', help='judge --g1-skills with the §16 floors in this JSON file')
    p.add_argument('--eval-use-done', action='store_true', help='stop only when the status slot emits HL')
    p.add_argument('--eval-stable-k', type=int, default=0, metavar='K',
                   help='bank-1 G1: stop a row after K unchanged writable argmax transitions (0: off)')
    p.add_argument('--isa-clock', type=int, help='read K passes per executed instruction (default: fit rule, legacy 1)')
    p.add_argument('--depth-margin', type=int, help='read at both 2*need and M*need (default: fit margin, legacy 0)')
    p.add_argument('--answer-from', choices=('all', 'feasible'), help='feasible chase read by actual hop (default: fit rule)')
    p.add_argument('--isa-extra-passes', type=int, metavar='K',
                   help='G1 skills: override ISA val/OOD readout to steps + K (default: trained settle, otherwise 0; recast unchanged)')
    p.add_argument('--merged', type=Path, help='G3: evaluate this saved merge (default: merge the source in memory)')
    p.add_argument('--skip-eval', type=Path, action='append', default=[], metavar='PATH',
                   help='G1: B1 bench eval JSON on val; repeat per task. Unmeasured depth bins fail the skip check.')
    mixture.task_args(p)
    eval_args(p)
    p.add_argument('--rows-per-bin', type=int, default=mixture.GATE_ROWS)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--max-len', type=int, default=256)
    p.add_argument('--seed', type=int, default=1, help='paired route seed; validation rows use fixed per-task split seeds')
    p.add_argument('--device', default='cpu', help='model and scoring device, e.g. cpu (default), cuda or xpu')
    report = evaluate(p.parse_args(argv))
    print(json.dumps(report, allow_nan=False))
    return report


if __name__ == '__main__':
    main()
