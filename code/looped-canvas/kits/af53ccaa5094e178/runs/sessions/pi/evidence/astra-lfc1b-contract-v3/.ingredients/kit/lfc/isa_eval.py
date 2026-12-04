"""ISA part of the G1 skills report. Recast programs are never training task names."""
from dataclasses import replace

import numpy as np
import torch

from . import bench, isa, skills, tasks, vocab as V
from .baselines import B3Looped
from .clock import ReadClock
from .isa import Ins, Program
from .row_exit import SkillReadout
from .trainer import tensors

# Number of EXECUTED instructions (including HALT) and output registers in display order.
RECAST = {'copy': (9, (0, 1, 2, 3)), 'reverse': (9, (0, 1, 2, 3)),
          'one_hop_chase': (2, (0,)), 'add_2digit': (12, (3, 1, 0))}


def recast(task, registers, rng):
    """A whole problem, not independent gold-conditioned digit prompts."""
    memory = rng.integers(10, size=10).tolist()
    regs = rng.integers(10, size=registers).tolist()
    if task in ('copy', 'reverse'):
        # The input is memory[0:4]; do not pre-reverse it in the renderer.
        code = [op for dst in range(4) for op in (Ins('LOAD', dst, dst if task == 'copy' else 3-dst),
                                                   Ins('LDI', dst, dst))]
    elif task == 'one_hop_chase':
        memory = rng.permutation(10).tolist()  # successor table; start node in R1
        code = [Ins('LDI', 0, 1)]
    elif task == 'add_2digit':
        # (10*R1+R0) + (10*R3+R2). Materialize carry before any ADD overwrites F.
        # Both paths through set_if_carry cost two ticks. The last carry can set,
        # but must not clear, an already-set hundreds digit (e.g. 90+90).
        code = []
        def set_if_carry(r):
            i = len(code)
            code.extend((Ins('JZ', i+2), Ins('JMP', i+3), Ins('LOAD', r, 1)))
        code.extend((Ins('ADD', 0, 2), Ins('LOAD', 2, 0)))
        set_if_carry(2)
        code.extend((Ins('ADD', 1, 3), Ins('LOAD', 3, 0)))
        set_if_carry(3)
        code.append(Ins('ADD', 1, 2))
        set_if_carry(3)
    else:
        raise ValueError(f'unknown ISA recast {task!r}')
    code.append(Ins('HALT'))
    return Program(tuple(code), tuple(memory), tuple(regs), 0)


def recast_batch(task, n, cfg, cap):
    if n < 1:
        raise ValueError('ISA recast needs at least one problem')
    steps, reads = RECAST[task]
    seed = bench.split_seed(f'isa/recast/{task}', 'val')
    rng = np.random.default_rng(seed)
    prompts = []
    for _ in range(n):
        p = recast(task, cfg.registers, rng)
        width = len(p.code)
        prompts.extend(isa.encode(p._replace(query=q), width) for q in reads)
    spec = tasks.isa_bin(steps, width, cfg.registers)
    if spec.length > cap:
        raise ValueError(f'ISA recast {task} needs --max-len >= {spec.length}')
    return tasks._pack('isa', spec, prompts, dict(task='isa', bin=task, seed=seed), spec.length, None)


class InstructionErrors:
    """Count a miss if ANY post-state field is wrong. Attribute it to the opcode at the PRE-step IP."""
    def __init__(self, ops=isa.V1_OPS):
        self.ops = ops
        self.op_index = np.full(V.size(), -1, dtype=np.intp)
        self.op_index[list(isa.OP_TAGS[:len(ops)])] = np.arange(len(ops))
        self.n = np.zeros(len(ops), dtype=np.int64)
        self.errors = np.zeros_like(self.n)

    def add(self, tokens, kind, gold, predictions):
        # Bin-homogeneous, no repeated absorbing states in gold. IP precedes flag and answer.
        hi, lo = np.flatnonzero(kind[0] == 2)[-3:-1]
        pc = np.zeros(len(tokens), np.int64)
        for t, state in enumerate(gold):
            op = self.op_index[tokens[np.arange(len(pc)), 1 + 3*pc]]
            wrong = ((state != -100) & (predictions[t] != state)).any(axis=-1)
            self.n += np.bincount(op, minlength=len(self.ops))
            self.errors += np.bincount(op[wrong], minlength=len(self.ops))
            if t + 1 < len(gold):
                pc = 10*(state[:, hi] - V.DIGITS.start) + state[:, lo] - V.DIGITS.start

    def report(self):
        return {op: dict(n=n, errors=e, error_rate=e/n if n else None)
                for op, n, e in zip(self.ops, self.n.tolist(), self.errors.tolist(), strict=True)}


@torch.inference_mode()
def score(model, a, batch, passes, *, queries=1, errors=None, room_errors=None, stride=1, room_stride=0,
          reads=None):
    """One bin, paired normal/bypass. Exact means ALL queried digits of one problem."""
    # Mixed B3 fits supervise ISA only at the final configured pass, even on short programs.
    if isinstance(model, B3Looped):
        passes = max(passes, model.config.passes)
    result = {}
    for bypass in (False, True):
        probe = SkillReadout(model, a, bypass=bypass, passes=passes, compact=reads is not None)
        correct = []
        for i in range(0, len(batch['kind']), a.batch_size):
            sl = slice(i, i+a.batch_size)
            part = {key: batch[key][sl] for key in ('tokens', 'kind', 'target')}
            data = tensors(part, model.config, a.device)
            pred = probe.predictions(data, a.seed + i)
            correct.append(skills.whole_answers(pred == part['target'], part['kind']))
            if not bypass and errors is not None:
                gold = batch['trace_target'][:, sl]
                # B2 has just one free-running readout: test it against each executed post-state.
                seq = np.broadcast_to(pred, gold.shape) if probe.fixed_depth else pred[stride-1::stride]
                errors.add(part['tokens'], part['kind'], gold, seq)
                if room_errors is not None:
                    room_errors.add(part['tokens'], part['kind'], gold, pred[room_stride-1::room_stride])
        hits = np.concatenate(correct, axis=1).reshape(probe.passes, -1, queries)
        curve = skills.exact_curve(hits.all(-1).sum(-1), hits.shape[1], pass_gain=not probe.fixed_depth)
        curve['exact_pass'] = probe.passes
        if reads is not None:
            skills.mark_reads(curve, reads)
        if bypass:
            result['bypass'] = curve
        else:
            result.update(curve)
    return dict(passes=probe.passes, queries_per_problem=queries, **result)


def report(model, a, *, fixed_depth=False, include_v2=False, policy=ReadClock()):
    trained = isa.trained_config(model.train_streams)
    cfg = replace(trained, isa_ops='v1')  # the original G1 panel always uses its original wire/stream
    # A parsing-only descendant keeps the most recent ISA policy; a new ISA fit
    # without the flag resets it. Baselines have their own fixed/configured budget.
    fit = next((s for s in reversed(model.train_streams) if 'isa' in s), {})
    settle = 0 if fixed_depth or isinstance(model, B3Looped) else fit.get('isa_settle', 0)
    if fixed_depth:
        budget = 'one fixed-depth readout for all executed instructions'
    elif isinstance(model, B3Looped):
        budget = f'max(executed instructions including HALT, {model.config.passes} configured passes)'
    else:
        budget = 'one per executed instruction, including HALT'
    out = {'config': cfg.fields(), 'config_source': 'checkpoint' if any('isa' in s for s in model.train_streams)
           else 'reference (no ISA fit)', 'pass_budget': budget}
    if settle:
        out.update(isa_settle=settle, pass_budget=f'{budget} + {settle} trained settle passes')
    extra = settle if a.isa_extra_passes is None else a.isa_extra_passes
    if a.isa_extra_passes is not None and (extra or settle) and not fixed_depth:
        out['isa_extra_passes'] = a.isa_extra_passes
        out['pass_budget'] += f'; val/OOD count executed instructions + {a.isa_extra_passes} (recast unchanged)'
    if policy.enabled:
        out.update(clock=policy.fields(), pass_budget='multiplier * isa_clock * executed instructions + settle',
                   read_settle=extra)
    out.update(_execution(model, a, cfg, extra, policy))
    out['recast'] = {}
    for task, (steps, regs) in RECAST.items():
        reads = policy.reads(steps*policy.isa_clock, extra if policy.enabled else settle)
        out['recast'][task] = score(model, a, recast_batch(task, a.rows_per_bin, cfg, a.max_len), reads[-1],
                                    queries=len(regs), reads=reads if policy.enabled else None)
    if include_v2 or trained.isa_ops == 'v2':
        cfg2 = replace(cfg, isa_ops='v2')
        out['v2'] = dict(config=cfg2.fields(), **_execution(model, a, cfg2, extra, policy))
    return out


def _execution(model, a, cfg, extra, policy):
    v2 = cfg.isa_ops == 'v2'
    out = {}
    for split in ('val', 'ood'):
        errors, by_steps = InstructionErrors(isa.OPS if v2 else isa.V1_OPS), {}
        room_errors = InstructionErrors(errors.ops) if policy.margin else None
        strides = policy.reads(policy.isa_clock)
        for steps, length in cfg.sizes(split):
            spec = tasks.isa_bin(steps, length, cfg.registers, cfg.isa_ops)
            if spec.length > a.max_len:
                raise ValueError(f'ISA {split} {steps} steps needs --max-len >= {spec.length}')
            seed = bench.split_seed(f'isa/v2/{steps}' if v2 else f'isa/{steps}', split)
            batch = tasks.make_batch('isa', a.rows_per_bin, rng=np.random.default_rng(seed), split=split,
                                     max_len=spec.length, bin_weights={spec.name: 1}, isa_config=cfg, isa_trace=True)
            # Extra reads are post-HALT; opcode errors still index only the executed trace.
            reads = policy.reads(steps*policy.isa_clock, extra)
            by_steps[str(steps)] = dict(program_cap=length, data_seed=seed,
                                        **score(model, a, batch, reads[-1], errors=errors, room_errors=room_errors,
                                                stride=strides[-1], room_stride=strides[0],
                                                reads=reads if policy.enabled else None))
        out[split] = dict(by_steps=by_steps, by_instruction=errors.report())
        if room_errors is not None:
            out[split]['by_instruction_room'] = room_errors.report()
    return out
