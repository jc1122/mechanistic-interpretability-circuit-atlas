"""CLI: python -m lfc {train,pregen,measure,merge,merge-specialists} ... (from SOFT/train)."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, ExitStack
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import buckets, checkpoint as ck, clock, dense, fast, isa, mixture, pregen
from .measure import compare_merge, eval_args, measure
from .fast import TrainStep, fast_args
from .mixture import pass_range
from .model import Config, LFC
from .resume import CheckpointTimer, TrainingImage, resume_args


def data_modules():
    # Owned by the task build. No synthetic fallback in the trainer.
    from . import tasks, vocab
    return vocab, tasks


def tensors(batch, c, device, *, trace=False):
    # Validate the public CPU batch before staging; these reductions never
    # materialize a device scalar or require a round trip from an accelerator.
    tokens = np.asarray(batch['tokens'], dtype=np.int64)
    kind = np.asarray(batch['kind'], dtype=np.int8)
    target = np.asarray(batch['target'], dtype=np.int64)
    if tokens.ndim != 2 or kind.shape != tokens.shape or target.shape != tokens.shape:
        raise ValueError('expected matching [N,L] tokens, kind, target')
    if ((kind < 0) | (kind > 3)).any() or (tokens[kind >= 2] != c.mask).any() or ((tokens == c.pad) != (kind == 0)).any():
        raise ValueError('bad canvas kind, MASK or PAD')
    if ((target != -100) & ((kind < 2) | (target < 0) | (target >= c.vocab_size))).any():
        raise ValueError('invalid supervised slot or target id')
    if not (kind == 3).any(-1).all() or (target[kind == 3] == -100).any():
        raise ValueError('every example needs supervised answer slots')
    if trace:
        target = np.asarray(batch['trace_target'], dtype=np.int64)
        if (target.ndim != 3 or not len(target) or target.shape[1:] != kind.shape or
                (target[:, kind < 2] != -100).any() or
                ((target[:, kind >= 2] < 0) | (target[:, kind >= 2] >= c.vocab_size)).any()):
            raise ValueError('invalid per-pass ISA targets')
    return tuple(torch.from_numpy(a).to(device) for a in (tokens, kind, target))


def training_batches(source, spec, c, device, *, rng, start=0, prefetch=0):
    """Yield (metadata, trace mode, host tensors); only consumed draws advance the checkpoint RNG."""
    if prefetch < 0:
        raise ValueError('--prefetch must be nonnegative')
    producer_rng = deepcopy(rng) if prefetch else rng
    pin = prefetch > 0 and torch.device(device).type == 'cuda'

    def prepared():
        for b in mixture.batches(source, spec, rng=producer_rng, start=start):
            trace = 'trace_target' in b
            data = tensors(b, c, 'cpu', trace=trace)
            if pin:
                data = tuple(t.pin_memory() for t in data)
            yield b['meta'], trace, data

    batches = prepared()
    if not prefetch:
        yield from batches
        return

    def produce():
        batch = next(batches)
        return batch, producer_rng.bit_generator.state  # after this batch, not the tail of the queue

    remaining = spec['steps'] - start
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='lfc-data')
    try:
        pending = deque(pool.submit(produce) for _ in range(min(prefetch, remaining)))
        for i in range(remaining):
            batch, state = pending.popleft().result()
            rng.bit_generator.state = state  # TrainingImage saves this RNG only at completed updates
            if i + prefetch < remaining:
                pending.append(pool.submit(produce))
            yield batch
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def linear(start, end, step, steps):
    if steps == 1 or step == 0:
        return start
    if step == steps - 1:
        return end
    return start + (end - start) * step / (steps - 1)


def check_vocab(c, v):
    if (c.vocab_size, c.pad, c.mask, c.vocab_sha256) != (v.size(), v.PAD, v.MASK, ck.vocab_digest(v.VOCAB)):
        raise ValueError('checkpoint/task vocabulary mismatch')


def default(value, fallback):
    return fallback if value is None else value


def lr_schedule(a):
    warmup = default(a.lr_warmup, min(1000, a.steps // 20))
    if not 0 <= warmup <= a.steps:
        raise ValueError('--lr-warmup must be between 0 and --steps')
    if not 0 <= a.lr_min_ratio <= 1:
        raise ValueError('--lr-min-ratio must be in [0, 1]')
    return dict(name=a.lr_schedule, peak=a.lr, warmup=warmup, min_ratio=a.lr_min_ratio, steps=a.steps)


def learning_rate(step, *, name, peak, warmup, min_ratio, steps):
    """LR used by zero-based optimizer step `step` (not a per-pass or window index)."""
    if name == 'constant':
        return peak
    update, peak_update = step + 1, max(1, warmup)
    if update <= peak_update:
        return peak * (update / peak_update)
    progress = (update - peak_update) / (steps - peak_update)
    return peak * (min_ratio + (1 - min_ratio) * .5 * (1 + math.cos(math.pi * progress)))


def reject(a, names):
    for name in names.split():
        if getattr(a, name) is not None:
            raise ValueError(f'--{name.replace("_", "-")} does not apply to {a.mode}')


def file_sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def build(a, v):
    if min(a.mlp_extra, a.delta_rank) < 0 or (a.delta_mlp and not a.delta_rank):
        raise ValueError('expected nonnegative --mlp-extra/--delta-rank; --delta-mlp needs positive rank')
    adapted = bool(a.mlp_extra or a.delta_rank)
    if adapted:
        if a.mode != 'specialist' or a.cold:
            raise ValueError('v8 specialist parameters require --mode specialist --init LANGUAGE')
        reject(a, 'mlp_mult light_slots p_start p_end')
    if a.unshuffled and a.mode != 'language':
        raise ValueError('--unshuffled applies only to language')
    if a.cold and a.mode != 'specialist':
        raise ValueError('--cold applies only to specialist')
    if a.mode != 'specialist':
        reject(a, 'light_slots p_start p_end')
    if a.mode != 'language':
        reject(a, 'bank_init bank_init_from')
    if a.bank_init_from and a.bank_init != 'copy':
        raise ValueError('--bank-init-from requires --bank-init copy')
    if a.mode == 'language' or a.cold:
        reject(a, 'init')
        if a.cold:
            reject(a, 'bank_size')
            if any((a.light_slots, a.p_start, a.p_end)):
                raise ValueError('--cold has no lights or keep schedule')
        budget = a.passes_sample[1] if a.passes_sample else (2 if a.cold else 8)
        c = Config(a.mode, v.size(), ck.vocab_digest(v.VOCAB), v.PAD, v.MASK,
                   width=default(a.width, 64), heads=default(a.heads, 4), depth=default(a.depth, budget),
                   bank_size=default(a.bank_size, 1 if a.cold else 64), mlp_mult=default(a.mlp_mult, 4 if a.cold else 1),
                   tied=bool(a.tied), cold=a.cold, unshuffled=a.unshuffled,
                   pos_max_index=default(a.pos_max_index, Config.pos_max_index), rope=default(a.rope, Config.rope),
                   positions=default(a.positions, Config.positions), bank_init=default(a.bank_init, Config.bank_init),
                   bank_init_from=file_sha256(a.bank_init_from) if a.bank_init_from else None)
        if not a.bank_init_from:
            return LFC(c)
        with torch.random.fork_rng(devices=[]):  # loading the donor must not perturb the seed for the new ends
            src = ck.load(a.bank_init_from)
        s = src.config
        check_vocab(s, v)
        if (s.mode, s.bank_size, s.width, s.heads, s.mlp_mult) != ('language', 1, c.width, c.heads, c.mlp_mult):
            raise ValueError('--bank-init-from requires a bank-1 language checkpoint with matching width, heads and MLP')
        model = LFC(c, block0=src.blocks[0])
        model.train_streams = list(src.train_streams)  # evaluation must exclude data seen by these weights
        return model
    if not a.init:
        raise ValueError(f'{a.mode} requires --init (previous stage checkpoint)')
    reject(a, 'width heads tied pos_max_index')
    src = ck.load(a.init)
    check_vocab(src.config, v)
    if a.positions is not None and a.positions != src.config.positions:
        raise ValueError('--positions must match the inherited ends')
    if a.rope is not None and a.rope != src.config.rope:
        raise ValueError('--rope must match the inherited ends')
    if a.mode == 'specialist':
        reject(a, 'bank_size')
        if adapted:
            return ck.loop_specialist(src, mlp_extra=a.mlp_extra, delta_rank=a.delta_rank,
                                      delta_mlp=a.delta_mlp, depth=a.depth)
        k = default(a.depth, 2)
        return ck.specialist(src, levels=k, mlp_mult=default(a.mlp_mult, 4), light_slots=default(a.light_slots, k + 1))
    reject(a, 'depth mlp_mult')
    return ck.interchange(src, members=default(a.bank_size, 2))


@contextmanager
def fp32_reference(model):
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('--amp off requires fp32 checkpoint masters')
    # Autocast alone doesn't rule out TF32 matmuls. Cover kernel compilation,
    # the eager work between kernels, and backward; restore the caller's policy.
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('highest')
        # Math SDPA puts the eager attention products under that matmul policy too.
        with torch.autocast(model.ends.embed.weight.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.set_float32_matmul_precision(precision)


def data_spec(a, names):
    spec = mixture.recipe(a, names)
    if a.isa_settle < 0 or (a.isa_settle and 'isa' not in names):
        raise ValueError('--isa-settle needs a nonnegative count and an ISA task for extra passes')
    if a.buckets == 'auto':
        spec['buckets'] = buckets.auto_buckets(spec)
    elif a.buckets is not None:
        # Keep max_len as a bucket so a long bin unlocked late by the curriculum always fits.
        spec['buckets'] = buckets.length_buckets(a.max_len, sorted(set(a.buckets) | {a.max_len}))
    return spec


def generate(a, v, tasks, names):
    spec = data_spec(a, names)
    source = mixture.Source(v, tasks, a.sudoku_cache, 'train')
    return pregen.write(a.out, spec, pregen.recipe(spec, v, a.sudoku_cache), source, a.shard_updates, a.workers)


def train(a, v, tasks, names):
    with CheckpointTimer(a.checkpoint_every_sec) as timer:
        return _train(a, v, tasks, names, timer)


def _train(a, v, tasks, names, timer):
    if a.cpu_threads is not None:
        if a.cpu_threads < 1:
            raise ValueError('--cpu-threads must be positive')
        torch.set_num_threads(a.cpu_threads)
    spec = data_spec(a, names)
    model = build(a, v).to(a.device).train()
    if a.dense_loop == 'on':
        dense.check_supported(model)
    c = model.config
    t0 = default(a.temp_start, 2. if c.mode == 'language' else model.temperature)
    t1 = default(a.temp_end, min(t0, model.temperature))  # fresh language/cold ends start at T=1
    p0, p1 = default(a.p_start, 0. if c.cold or c.adapted else 1.), default(a.p_end, 0.)
    if not 0 < t1 <= t0 or not 0 <= p1 <= p0 <= 1:
        raise ValueError('expected positive soft->hard temperature and decreasing scaffold probability in [0,1]')
    if a.steps < 1 or not 0 < a.lr < math.inf or a.consistency_weight < 0:
        raise ValueError('invalid step count, learning rate or consistency weight')
    schedule = lr_schedule(a)
    rng = np.random.default_rng(a.seed)
    parent_sha = file_sha256(a.init) if a.init else None
    recipe = dict(trainer='lfc', data=spec, parent_sha256=parent_sha, lr_schedule=schedule,
                  temperature=[t0, t1], light_p=[p0, p1], consistency_weight=a.consistency_weight,
                  fast=a.fast, amp=a.amp, log_every=a.log_every,
                  sudoku_cache=str(Path(a.sudoku_cache).expanduser().resolve()) if 'sudoku' in names else None)
    optim = {}  # omit legacy defaults so existing exports and resume images still match
    if a.weight_decay != fast.DEFAULT_WEIGHT_DECAY:
        optim['weight_decay'] = a.weight_decay
    if a.optim == 'muon':
        optim.update(optim=a.optim, muon_lr=default(a.muon_lr, fast.DEFAULT_MUON_LR))
    elif a.muon_lr is not None:
        raise ValueError('--muon-lr requires --optim muon')
    recipe.update(optim)
    pass_args = {k: getattr(a, k) for k in ('passes_sample', 'bptt_last') if getattr(a, k) is not None}
    if a.onchip_prefix == 'on':
        if a.dense_loop != 'on' or a.bptt_last is None:
            raise ValueError('--onchip-prefix on requires --dense-loop on and --bptt-last K')
        pass_args['onchip_prefix'] = 'on'
    if a.graph_tape == 'on':
        pass_args['graph_tape'] = 'on'
    if a.fused_feedback == 'on':
        if a.dense_loop != 'on':
            raise ValueError('--fused-feedback on requires --dense-loop on')
        pass_args['fused_feedback'] = 'on'
    if a.fused_attention != 'off':
        if a.write_window != 'on':
            raise ValueError('--fused-attention requires --write-window on')
        pass_args['fused_attention'] = a.fused_attention
    loop = dict(pass_args)
    if a.consistency_scope == 'writable':
        if a.dense_loop == 'off' and a.fast != 'off':
            raise ValueError('--consistency-scope writable needs --dense-loop on or routed --fast off')
        model.writable_consistency = True
        loop['consistency_scope'] = 'writable'
    policy = clock.Policy.training(a, spec, c)
    if a.isa_clock != 1:
        loop['isa_clock'] = a.isa_clock  # gate read rule only, not the duration of a training step
    if policy:
        if policy.feasible:
            loop['answer_from'] = 'feasible'
        if policy.margin:
            loop.update(depth_margin=policy.margin, max_passes=policy.cap)
        if policy.answer_horizon != 'all':
            loop['answer_horizon'] = policy.answer_horizon
        if policy.intermediate:
            loop['intermediate_targets'] = 'on'
        if policy.cfg and spec['isa_mode'] == 'trace':
            loop['isa_targets'] = 'window'
    windows = {}
    if a.write_window == 'on':
        if a.dense_loop != 'on':
            raise ValueError('--write-window on requires --dense-loop on')
        loop['write_window'] = 'on'
        windows = dict(write_window=buckets.write_windows(spec))
    if a.isa_settle:
        c.check_passes(spec['isa']['max_steps'] + a.isa_settle, reuse=True)
        loop['isa_settle'] = a.isa_settle  # training/resume/export only; the pregen bytes are identical
    if a.dense_loop == 'on':
        recipe['dense_loop'] = 'on'
    if a.remat != 'auto':
        if a.fast == 'graphs':
            raise ValueError('--remat applies to --fast off/compile; use --graph-tape on to store graph activations')
        recipe['remat'] = a.remat
    if a.attn_kernel != 'default':
        recipe['attn_kernel'] = a.attn_kernel
    if a.cpu_threads is not None:
        recipe['cpu_threads'] = a.cpu_threads
    recipe.update(loop)
    force_fp32 = a.amp == 'off'
    with ExitStack() as stack:
        if force_fp32:
            stack.enter_context(fp32_reference(model))
        step_cls = dense.DenseTrainStep if a.dense_loop == 'on' else TrainStep
        run = step_cls(model, a.fast, seed=a.seed, lr=a.lr, consistency_weight=a.consistency_weight,
                       # Inductor's cache key omits the SDPA backend: keep kernels apart on disk.
                       cache_dir=a.cache_dir if a.attn_kernel == 'default' else Path(a.cache_dir) / a.attn_kernel, amp=False if force_fp32 else None, max_len=spec['max_len'],
                       remat=a.remat, buckets=spec['buckets'], attn_kernel=a.attn_kernel, **pass_args, **optim,
                       **windows)
        source = mixture.Source(v, tasks, a.sudoku_cache, 'train')
        stored, route = stack.enter_context(pregen.data_route(a.data, spec, source, a.shard_updates, a.data_timeout))
        print(f'data: {route}', file=sys.stderr, flush=True)
        if stored is not None:
            recipe['data'] = spec = {**spec, **stored.identity}  # hash/layout only, never cache disposition or path
        image = TrainingImage(a.out.parent, recipe, model, run.opt, rng, route_rng=run.gen)
        start, state = image.restore(a.resume)
        if state:
            run.total.copy_(state['total'])
            run.count, model.temperature = state['count'], state['temperature']
            if run.muon is not None:
                # TrainingImage restores extra's tensors, but JSON object keys are strings.
                muon = state.pop('muon')
                run.muon.load_state_dict({**muon, 'state': {int(i): v for i, v in muon['state'].items()}})
                del muon  # don't hold a CPU copy of the momentum buffers after accelerator restore

        def save(step):
            extra = dict(total=run.total, count=run.count, temperature=model.temperature)
            if run.muon is not None:
                extra['muon'] = run.muon.state_dict()
            if a.data == 'auto':  # record this attempt even if it never reaches the final JSON summary
                extra['data_route'] = route
            image.save(step, extra)

        completed = stack.enter_context(timer.updates(start, save))
        if stored is None:
            stream = training_batches(source, spec, c, a.device, rng=rng, start=start, prefetch=a.prefetch)
        else:
            def check_stop(position):
                if timer.stopping:
                    completed(position)
            stream = stored.batches(run.device, rng=rng, start=start, step_module=dense if a.dense_loop == 'on' else fast,
                                    host_layout=a.dense_loop == 'off' and a.fast != 'off', on_wait=check_stop)
        step = start
        for meta, trace, data in stack.enter_context(closing(stream)):
            task = meta['task']
            p = linear(p0, p1, step, a.steps) if c.mode == 'specialist' else 0.
            lr = learning_rate(step, **schedule)
            # ISA bins are homogeneous s<executed steps>, including HALT, in
            # trace AND final-answer mode. No device read or padded trace needed.
            settled = int(meta['bin'].removeprefix('s')) + a.isa_settle if task == 'isa' and a.isa_settle else None
            sampled = None
            final_only = task == 'isa' and not trace
            if policy:
                name = meta['bin']
                lo, hi = policy.bounds(task, name, trace=trace) if policy.margin else run.pass_range
                sampled = int(torch.randint(lo, hi+1, (), device='cpu', generator=run.gen))
                if policy.margin:
                    settled = sampled  # permit a reusable bank beyond its nominal depth
                data = policy.prepare(task, name, data, settled or sampled)
                final_only = final_only and not policy.feasible
            passes = run.step(data, temperature=linear(t0, t1, step, a.steps), light_p=p, passes=sampled,
                              settled_passes=settled, lr=lr if a.lr_schedule != 'constant' else None, final_only=final_only)
            del data  # release the last batch view before the next shard is allocated
            if step + 1 == a.steps or (a.log_every > 0 and (step + 1) % a.log_every == 0):
                detail = dict(isa_mode='trace' if trace else 'answer', isa_bin=meta['bin']) if task == 'isa' else {}
                if run.muon is not None:
                    detail['muon_lr'] = run.muon.param_groups[0]['lr']
                print(json.dumps(dict(step=step+1, task=task, passes=passes, temperature=model.temperature,
                                      light_p=p, lr=lr, window=run.count, **detail, **run.metrics()), allow_nan=False), flush=True)
            step += 1
            completed(step)
        model.train_streams.append({**spec, 'lr_schedule': schedule, **loop, **optim})
        ck.save(a.out, model)
    dtype = model.ends.embed.weight.dtype
    precision = ('bf16' if run.amp else 'fp32') if dtype == torch.float32 else str(dtype)
    return dict(checkpoint=str(a.out), mode=c.mode, cold=c.cold, unshuffled=c.unshuffled, pos_max_index=c.pos_max_index,
                rope=c.rope, bank_init=c.bank_init, bank_init_from=c.bank_init_from,
                **(dict(positions=c.positions) if c.positions != 'learned' else {}),
                data=spec, data_route=route, fast=a.fast, amp=a.amp, precision=precision, ends_sha256=model.ends_sha256,
                steps=a.steps, lr_schedule=schedule, **loop, **optim,
                **(dict(dense_loop='on') if a.dense_loop == 'on' else {}),
                **(dict(remat=a.remat) if a.remat != 'auto' else {}),
                **(dict(attn_kernel=a.attn_kernel) if a.attn_kernel != 'default' else {}),
                **(dict(cpu_threads=a.cpu_threads) if a.cpu_threads is not None else {}),
                **(dict(mlp_extra=c.mlp_extra, delta_rank=c.delta_rank, delta_mlp=c.delta_mlp) if c.adapted else {}),
                **run.graph_counts())


def evaluate(a, v, tasks, names):
    model = ck.load(a.checkpoint, device=a.device)
    check_vocab(model.config, v)
    dst = ck.merge(model) if a.cmd == 'merge' else None
    report = {}
    source = mixture.Source(v, tasks, a.sudoku_cache, 'val')
    for task in names:
        rng = np.random.default_rng(a.seed)
        options = dict(isa_config=isa.trained_config(model.train_streams)) if task == 'isa' else {}
        batches = (tensors(source.batch(task, a.batch_size, rng=rng, max_len=a.max_len, **options), model.config, a.device)
                   for _ in range(a.batches))
        kw = dict(seed=a.seed, epsilon=a.epsilon, eta=a.eta, empty_id=v.EMPTY, loss_scope=a.loss_scope,
                  eval_temperature=a.eval_temperature, route_ensemble=a.route_ensemble)
        report[task] = (measure(model, batches, light_p=a.light_p, **kw) if dst is None else
                        compare_merge(model, dst, batches, **kw))
    if dst is not None:
        ck.save(a.out, dst)
    return dict(tasks=report, checkpoint=str(a.checkpoint), out=str(a.out) if dst is not None else None,
                seed=a.seed, batches=a.batches, batch_size=a.batch_size, max_len=a.max_len, loss_scope=a.loss_scope,
                light_p=getattr(a, 'light_p', None), temperature=a.eval_temperature, epsilon=a.epsilon, eta=a.eta,
                eval_temperature=a.eval_temperature, checkpoint_temperature=model.temperature, route_ensemble=a.route_ensemble,
                ends_sha256=model.ends_sha256)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    tr = argparse.ArgumentParser(add_help=False)  # shared train/pregen flags (including harmless model options)
    me = sub.add_parser('measure')
    mg = sub.add_parser('merge')
    ms = sub.add_parser('merge-specialists', help='v8: concatenate memory; fold scaled sum of deltas')
    ms.add_argument('specialists', type=Path, nargs='+', metavar='SPECIALIST')
    ms.add_argument('--scale', type=float, default=1., help='lambda on the sum of deltas (not memory)')
    ms.add_argument('--out', type=Path, required=True)
    for cmd in (tr, me, mg):
        mixture.task_args(cmd)
        cmd.add_argument('--batch-size', type=int, default=8)
        cmd.add_argument('--max-len', type=int, default=128,
                         help='sampling cap; train pads each bin to a 64/128/256 bucket clipped to this cap')
        cmd.add_argument('--device', default='cpu')
        cmd.add_argument('--seed', type=int, default=0 if cmd is tr else 10001)
    for cmd in (me, mg):
        eval_args(cmd)
        cmd.add_argument('--checkpoint', type=Path, required=True)
        cmd.add_argument('--batches', type=int, default=4, help='batches per task')
        cmd.add_argument('--loss-scope', choices=['target', 'nonempty-answer'], default='target',
                         help='CE denominator for all paired eval losses/gaps; exact always includes EMPTY')
        cmd.add_argument('--epsilon', type=float, default=1e-3, help='KL settle threshold (0 disables settling)')
        cmd.add_argument('--eta', type=float, default=.5, help='entropy settle threshold, nats')
    me.add_argument('--light-p', type=float, default=1., help='presence probability in present-light probe')
    tr.add_argument('--init', type=Path, help='previous stage .safetensors, except for --cold')
    tr.add_argument('--unshuffled', action='store_true', help='A1 language: choose one depth-D stack per token')
    tr.add_argument('--cold', action='store_true', help='specialist from scratch, trainable ends and no lights')
    mixture.train_args(tr)
    tr.add_argument('--prefetch', type=int, metavar='N', default=0,
                    help='online sampling only: prepare up to N host batches ahead (CUDA: pinned; default 0/off)')
    tr.add_argument('--isa-mode', choices=('trace', 'answer'), help='post-state each pass (default) or only last-pass answer')
    tr.add_argument('--isa-answer-after', type=int, metavar='N', help='switch trace to answer after N optimizer updates')
    tr.add_argument('--answer-from', choices=('all', 'feasible'), default='all',
                    help='feasible: grade final answers only with 2x room, without back-labeling earlier suffix passes')
    tr.add_argument('--answer-horizon', choices=('all', 'room'), default='all',
                    help='with --depth-margin: room starts answer-only batches at 2*need; trace/intermediate batches still start at need')
    tr.add_argument('--isa-targets', choices=('window',), help='opt into min-CE state windows alone (also on with feasible/room/intermediates)')
    tr.add_argument('--isa-clock', type=int, default=1, help='ISA G1 read budget per instruction; never an input or training stride')
    tr.add_argument('--depth-margin', type=int, default=0, metavar='M', help='M>=2: sample [need, M*need] per bin; 0 keeps legacy horizons')
    tr.add_argument('--max-passes', type=int, help='cap margin training horizons (default: model depth); not an OOD gate cap')
    tr.add_argument('--intermediate-targets', choices=('off', 'on'), default='off', help='weak chase node windows and table pointer witnesses')
    tr.add_argument('--isa-settle', type=int, default=0, metavar='K',
                    help='positive K: train/read ISA at executed steps + K passes (0: keep legacy sampled training horizons)')
    fast_args(tr)
    tr.add_argument('--graph-tape', choices=('off', 'on'), default='off',
                    help='--fast graphs: store one activation tape per differentiable call/bucket instead of rematerializing')
    tr.add_argument('--onchip-prefix', choices=('off', 'on'), default='off', help='prototype fused no-grad dense prefix')
    tr.add_argument('--write-window', choices=('off', 'on'), default='off',
                    help='--dense-loop on: run query, MLP and readout only on writable slots (same loss and gradients)')
    tr.add_argument('--fused-attention', choices=('off', 'on'), default='off',
                    help='--write-window on: loop over the writable rows only, with the other slots\' keys taken '
                         'once per update and a window-shaped attention kernel pair in place of SDPA (same math)')
    tr.add_argument('--dense-loop', choices=('off', 'on'), default='off',
                    help='dense batched path for a bank-1 looped block (default off)')
    tr.add_argument('--remat', choices=fast.REMAT_MODES, default='auto',
                    help='activation rematerialization: auto (threshold), off (never), on (always)')
    tr.add_argument('--buckets', type=buckets.parse_buckets, metavar='auto|LIST',
                    help='auto: minimize recipe padding with <=8 shapes; or comma-separated lengths (default 64,128,256 capped at --max-len)')
    tr.add_argument('--attn-kernel', choices=fast.ATTN_KERNELS, default='default',
                    help='SDPA backend for training forward/backward (default: PyTorch dispatch)')
    tr.add_argument('--cpu-threads', type=int, metavar='N',
                    help='cap PyTorch intra-op CPU threads via torch.set_num_threads(N) (default: unset)')
    resume_args(tr)
    tr.add_argument('--amp', choices=('on', 'off'), default='on',
                    help='on: bf16 autocast on accelerators (CPU stays fp32); off: fp32 reference in every mode')
    tr.add_argument('--steps', type=int, required=True)
    tr.add_argument('--optim', choices=('adamw', 'muon'), default='adamw',
                    help='adamw (default), or Muon on block matrices and AdamW elsewhere')
    tr.add_argument('--weight-decay', type=float, default=fast.DEFAULT_WEIGHT_DECAY, metavar='W',
                    help='decoupled weight decay for both optimizers (default %(default)s)')
    tr.add_argument('--lr', type=float, default=3e-4, help='peak AdamW learning rate (default 3e-4)')
    tr.add_argument('--muon-lr', type=float, help=f'peak matrix LR for --optim muon (default {fast.DEFAULT_MUON_LR})')
    tr.add_argument('--lr-schedule', choices=('cosine', 'constant'), default='cosine',
                    help='linear warmup then cosine decay (default), or the original fixed LR')
    tr.add_argument('--lr-warmup', type=int, help='cosine warmup updates (default min(1000, steps//20))')
    tr.add_argument('--lr-min-ratio', type=float, default=.1, help='cosine floor / peak LR (default 0.1)')
    tr.add_argument('--log-every', type=int, default=100)
    tr.add_argument('--width', type=int, help='stage-1 residual width')
    tr.add_argument('--heads', type=int, help='stage-1 attention heads')
    tr.add_argument('--positions', choices=('learned', 'formula'), help='fresh ends: learned (default) or fixed segment sinusoids + kind')
    tr.add_argument('--pos-max-index', type=int, help='inclusive segment position cap on new ends (default 256; 0 disables)')
    tr.add_argument('--tied', action=argparse.BooleanOptionalAction, help='use E as readout, stage 1')
    tr.add_argument('--depth', type=int, help='language budget D or specialist level count K')
    tr.add_argument('--passes-sample', type=pass_range, metavar='LO:HI',
                    help='uniform inclusive horizons, default 1:depth; HI sets a fresh budget if --depth omitted')
    tr.add_argument('--bptt-last', type=int, metavar='K', help='train on the last min(K,passes) passes only')
    tr.add_argument('--bank-size', type=int, help='language B or interchange members per level M')
    tr.add_argument('--mlp-extra', type=int, default=0, metavar='K', help='v8: K extra GELU units per frozen base block')
    tr.add_argument('--delta-rank', type=int, default=0, metavar='R', help='v8: rank-R delta on each base Q/K/V/out')
    tr.add_argument('--delta-mlp', action='store_true', help='also apply --delta-rank to both base MLP matrices')
    tr.add_argument('--rope', choices=('on', 'off'), help='on (default on fresh ends) or off with absorbed K/V; inherited on handoff')
    tr.add_argument('--bank-init', choices=('random', 'copy'), help='language bank: independent random (default) or copy block 0')
    tr.add_argument('--bank-init-from', type=Path, metavar='CKPT', help='seed --bank-init copy with the block of a bank-1 language model')
    tr.add_argument('--mlp-mult', type=int, help='MLP width / residual width (light: 1, compressed: 4)')
    tr.add_argument('--light-slots', type=int, help='candidate lights per token in specialist; default K+1')
    tr.add_argument('--p-start', type=float, help='specialist keep probability at first step (1)')
    tr.add_argument('--p-end', type=float, help='specialist keep probability at last step (0)')
    tr.add_argument('--temp-start', type=float, help='initial temperature (language: 2, otherwise inherited)')
    tr.add_argument('--temp-end', type=float, help='final temperature (language: 1.0, otherwise inherited)')
    tr.add_argument('--consistency-scope', choices=('all', 'writable'), default='all',
                    help='writable: omit never-written slots from the consistency sum; same non-PAD denominator')
    tr.add_argument('--consistency-weight', type=float, default=.1)
    tr.add_argument('--fused-feedback', choices=('off', 'on'), default='off', help='tile bank-1 dense vocabulary feedback on chip')
    train = sub.add_parser('train', parents=[tr])
    pg = sub.add_parser('pregen', parents=[tr], help='record the CPU training stream; no model needed')
    for cmd in (train, pg):
        cmd.add_argument('--mode', choices=['language', 'specialist', 'interchange'], required=cmd is train)
    for cmd in (train, mg):
        cmd.add_argument('--out', type=Path, required=True, help='output .safetensors')
    train.add_argument('--data', default='auto', metavar='auto|online|DIR',
                       help='auto (default): reuse or generate in $LFC_DATA_CACHE (default ~/.cache/lfc-data); '
                            'online: sample in-loop; DIR: replay an explicit pregen stream')
    train.add_argument('--data-timeout', type=float, default=pregen.DATA_TIMEOUT, metavar='SECONDS',
                       help='maximum wait for the --data manifest or each missing shard (default %(default)gs; 0: no wait)')
    pg.add_argument('--out', type=Path, required=True, metavar='DIR', help='new or empty stream directory')
    pg.add_argument('--workers', type=int, metavar='N',
                    help='opt into the per-shard RNG stream with N CPU workers (even for N=1); omit for exact online data')
    for cmd in (train, pg):
        cmd.add_argument('--shard-updates', '--shard-size', type=int, default=1000, metavar='K',
                         help='updates per generated shard (default 1000); reduce for less RAM/VRAM and earlier training')
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd != 'pregen' and hasattr(a, 'out') and a.out.suffix != '.safetensors':
        raise ValueError('--out must be a .safetensors file')
    if a.cmd == 'merge-specialists':
        if a.out.resolve() in (p.resolve() for p in a.specialists):
            raise ValueError('do not overwrite a source specialist')
        model = ck.merge_specialists([ck.load(p) for p in a.specialists], a.scale)
        ck.save(a.out, model)
        result = dict(out=str(a.out), specialists=list(map(str, a.specialists)), scale=a.scale,
                      mlp_extra=model.config.mlp_extra, ends_sha256=model.ends_sha256)
        print(json.dumps(result, allow_nan=False))
        return result
    if a.batch_size < 1 or a.max_len < 1 or getattr(a, 'batches', 1) < 1:
        raise ValueError('batch size, length and batch count must be positive')
    src = getattr(a, 'checkpoint', None) or getattr(a, 'init', None) or getattr(a, 'bank_init_from', None)
    if src and hasattr(a, 'out') and a.out.resolve() == src.resolve():
        raise ValueError('do not overwrite the parent checkpoint')
    if a.cmd == 'train':
        if a.prefetch < 0:
            raise ValueError('--prefetch must be nonnegative')
        image_path = (a.out.parent / 'resume.safetensors').resolve()
        if a.out.resolve() == image_path or (src and src.resolve() == image_path):
            raise ValueError('resume.safetensors in the output directory is reserved for training state')
    v, tasks = data_modules()
    names = mixture.task_names(a, tasks)
    if a.cmd == 'pregen':
        result = generate(a, v, tasks, names)
    else:
        torch.manual_seed(a.seed)
        result = train(a, v, tasks, names) if a.cmd == 'train' else evaluate(a, v, tasks, names)
    print(json.dumps(result, allow_nan=False))
    return result
