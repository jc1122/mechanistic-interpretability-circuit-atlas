"""Loss-side clocks for stage 1. Nothing here enters the block, its feedback, or the sampler's wire."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import isa, tasks, vocab as V


def pass_ce(lp, labels):
    if labels.ndim == 2:  # exactly the legacy reduction
        return F.nll_loss(lp.transpose(1, 2), labels, ignore_index=-100)
    # [row, slot, candidate]. One k for the WHOLE state of one example,
    # not independent minima for different registers, questions or digits.
    live = labels != -100
    nll = -lp.gather(-1, labels.clamp_min(0)).masked_fill(~live, 0.)
    best = nll.sum(1).min(-1).values
    # The slot mask is common to all candidates. Keep the row dimension until
    # after MIL (including the optional unclocked table-pointer event).
    return best, live[..., 0].sum(1)


def combine_stats(ce, consistency):
    if isinstance(ce, tuple):
        best, count = ce
        return torch.stack((best, count, consistency.expand_as(best)))
    return torch.stack((ce, consistency))


def pass_stats(lp, labels, consistency):
    return combine_stats(pass_ce(lp, labels), consistency)


@dataclass(eq=False)
class Supervision:
    labels: torch.Tensor       # [B,L,C], C fixed across the recipe's graph replays
    earliest: torch.Tensor     # [B,L] (or broadcastable), absolute 1-based pass
    pointer_event: bool = False

    def upload(self, device, transfer):
        def move(t):
            return t if t.device == device else transfer(t, device)
        return Supervision(move(self.labels), move(self.earliest), self.pointer_event)

    def at(self, level):
        return self.labels.masked_fill(self.earliest.unsqueeze(-1) > level + 1, -100)

    def reduce(self, per_pass, final_only):
        cost, count, cons = torch.stack(per_pass).unbind(1)  # each is [suffix, B]
        if final_only:
            cost, count = cost[-1:], count[-1:]
        if self.pointer_event:
            # Witness a record pointer at ANY eligible suffix read, independently
            # per example. Never force a particular tick or ask it to hold a pointer.
            used = count.amax(0)
            cost = cost.masked_fill(count == 0, torch.inf).amin(0).masked_fill(used == 0, 0.)
            ce = cost.sum() / used.sum().clamp_min(1)
        else:
            count = count.sum(1)
            ce = (cost.sum(1) / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)
        return ce, cons[:, 0].mean()


def _window(states, horizon, n, candidates, *, setup):
    """Return the state bag and the pass when a 2×-slow clock reaches its left edge.

    states[0] costs setup passes at base pace; states[-1] is absorbing.
    Repeating the right endpoint to fill a static candidate axis changes neither
    min nor its gradient. Clamping BOTH endpoints matters when HALT precedes lo.
    """
    last = len(states) - 1
    lo = min(last, max(0, (horizon - 2*setup) // (2*n)))
    hi = min(last, horizon)
    bag = states[lo:hi+1].movedim(0, -1)
    if bag.size(-1) > candidates:
        raise ValueError('state window exceeds recipe candidate capacity')
    padded = torch.cat((bag, bag[..., -1:].expand(*bag.shape[:-1], candidates-bag.size(-1))), dim=-1)
    return padded, 2*(setup + n*lo)


def isa_initial(tokens, kind, cfg):
    """k=0 in the same slot order as State.labels / StateV2.labels (also for HALT-only ROM)."""
    r = cfg.registers
    cut = (kind == 1).sum(1, keepdim=True)
    def read(offset, size):
        return tokens.gather(1, cut + offset + torch.arange(size, device=tokens.device))
    labels = [read(-r-3, r)]  # initial registers precede GET query EQ
    if cfg.isa_ops == 'v2':
        labels.extend((read(-r-4-isa.BASE, isa.BASE), tokens.new_full((len(tokens), 2*isa.STACK_DEPTH), V.EMPTY)))
    labels.extend((tokens.new_full((len(tokens), 3), V.DIGITS[0]), tokens.new_full((len(tokens), 1), V.EMPTY)))
    y = torch.cat(labels, dim=1)
    return torch.full_like(tokens, -100).scatter_(1, cut + torch.arange(y.size(1), device=tokens.device), y)


def chase_labels(tokens, name, intermediate):
    """Decode the public, shuffled (start,hops) pairs; hold EACH destination after its own last hop."""
    m, limit = map(int, name[1:].split('/k'))
    w = len(str(m-1))
    get = 1 + 2*m*w
    radix = 10 ** torch.arange(w-1, -1, -1, device=tokens.device)
    def pairs(start, size):
        digits = tokens[:, start:start+2*size*w].reshape(len(tokens), size, 2, w) - V.DIGITS.start
        return (digits * radix).sum(-1).unbind(2)
    node, hops = pairs(get+1, 4)
    slot_need = tasks.PASS_NEED['chase'](hops).repeat_interleave(w, dim=1)
    start = get + 1 + 8*w + 1 + limit-1  # GET questions EQ | scratch | destinations | PAD
    pad = (start, tokens.size(1)-start-4*w)
    if not intermediate:
        return F.pad(slot_need, pad), None
    keys, values = pairs(1, m)
    nxt = torch.empty_like(keys).scatter_(1, keys, values)
    path = torch.stack(list(tasks.chase_path(lambda x: nxt.gather(1, x), node, limit)), -1)
    k = torch.arange(limit+1, device=tokens.device).minimum(hops[..., None])
    dest = path.gather(-1, k).movedim(-1, 0)
    digits = (dest[..., None] // radix % 10 + V.DIGITS.start).flatten(2)
    return F.pad(slot_need, pad), F.pad(digits, pad, value=-100)


def table_pointer(tokens, kind, task, name):
    n, fields = int(name[1:]), 4 if task == 'add_table' else 3
    records = tokens[:, 1:1+n*fields].reshape(len(tokens), n, fields)
    query = tokens[:, 2+n*fields:4+n*fields]
    # Unique key pairs by construction. Same record index for both add digits.
    r = (records[..., :2] == query[:, None]).all(-1).long().argmax(1)
    return torch.where(kind == 3, V.THOUGHT.start + r[:, None], -100)


@dataclass(frozen=True)
class ReadClock:
    isa_clock: int = 1
    margin: int = 0
    feasible: bool = False

    @classmethod
    def resolve(cls, a, streams):
        last = streams[-1] if streams else {}
        fit = next((s for s in reversed(streams) if 'isa' in s), {})
        def option(key, recipe, default):
            override = getattr(a, key, None)
            return recipe.get(key, default) if override is None else override
        clock = option('isa_clock', fit, 1)
        margin = option('depth_margin', last, 0)
        if clock < 1 or (margin and margin < 2):
            raise ValueError('G1 needs --isa-clock >= 1 and --depth-margin 0 or >= 2')
        return cls(clock, margin, bool(margin) or option('answer_from', last, 'all') == 'feasible')

    @property
    def enabled(self):
        return self.isa_clock != 1 or self.feasible

    def reads(self, need, settle=0):
        return (2*need+settle, self.margin*need+settle) if self.margin else (need+settle,)

    def parsing(self, task, name, legacy):
        timed = self.margin or (self.feasible and task == 'chase')
        return self.reads(tasks.pass_need(task, name)) if timed else (legacy,)

    def fields(self):
        return dict(isa_clock=self.isa_clock, depth_margin=self.margin, answer_from='feasible' if self.feasible else 'all',
                    multipliers=[2, self.margin] if self.margin else [1])


@dataclass(frozen=True)
class Policy:
    feasible: bool
    margin: int
    cap: int
    intermediate: bool
    cfg: isa.Config | None
    candidates: int
    answer_horizon: str = 'all'

    @classmethod
    def training(cls, a, spec, c):
        margin = a.depth_margin
        if margin != 0 and margin < 2:
            raise ValueError('--depth-margin must be 0 (off) or >= 2 for the two slack reads')
        if a.answer_horizon == 'room' and not margin:
            raise ValueError('--answer-horizon room requires --depth-margin M >= 2')
        if a.max_passes is not None and (not margin or a.max_passes < 1):
            raise ValueError('--max-passes needs --depth-margin and a positive cap')
        if margin and (a.passes_sample or a.isa_settle):
            raise ValueError('--depth-margin replaces --passes-sample and --isa-settle')
        if a.isa_clock < 1 or (a.isa_clock != 1 and 'isa' not in spec):
            raise ValueError('--isa-clock needs a positive read multiplier and an ISA fit')
        if a.isa_targets == 'window' and 'isa' not in spec:
            raise ValueError('--isa-targets window needs an ISA fit')
        feasible = a.answer_from == 'feasible' or bool(margin)
        intermediate = a.intermediate_targets == 'on'
        if not (feasible or intermediate or a.isa_targets == 'window'):
            return None  # --isa-clock alone is a gate annotation, not a training stride
        if a.dense_loop == 'off' and a.fast != 'off':
            raise ValueError('window targets need --dense-loop on or routed --fast off')
        if a.fused_feedback == 'on':
            raise ValueError('window targets require --fused-feedback off (single-label kernel)')
        cfg = isa.Config(**spec['isa']) if 'isa' in spec else None
        # All batches in a graph key need the same target signature, even across
        # trace -> answer and across bins/tasks sharing the same length bucket.
        active = [t for t, w in zip(spec['names'], spec['weights'] or [1]*len(spec['names']), strict=True) if w]
        hi = cfg.max_steps if 'isa' in active and spec['isa_mode'] == 'trace' and spec['isa_answer_after'] != 0 else 0
        if intermediate and 'chase' in active:
            hi = max(hi, max(int(b.split('/k')[1]) for b in tasks.bin_lengths('chase')))
        cap = c.depth if a.max_passes is None else a.max_passes
        policy = cls(feasible, margin, cap, intermediate, cfg, hi+1, a.answer_horizon)
        if margin:
            c.check_passes(cap, reuse=True)
            for task in active:
                trace_only = (task == 'isa' and spec['isa_mode'] == 'trace' and
                              spec['isa_answer_after'] in (None, spec['steps']))
                sizes = ({'sudoku': 0} if task == 'sudoku' else
                         tasks.bin_lengths(task, isa_config=cfg if task == 'isa' else None))
                for name, length in sizes.items():
                    if length <= spec['max_len']:
                        lo, hi = policy.bounds(task, name, trace=trace_only)
                        if lo > hi:
                            raise ValueError(f'--max-passes {cap} below need for {task}/{name} (minimum {lo})')
        return policy

    def _uses_intermediates(self, task):
        return self.intermediate and (task == 'chase' or task in tasks.TABLE_TASKS)

    def bounds(self, task, name, *, trace=False):
        need = tasks.pass_need(task, name)
        answer_only = not (trace or self._uses_intermediates(task))
        lo = 2*need if self.answer_horizon == 'room' and answer_only else need
        return lo, min(self.margin*need, self.cap)

    def prepare(self, task, name, data, horizon):
        tokens, kind, y = data
        # Ordinary targets are shared by all instances; only a gather of class
        # IDs, never a [candidate,...,vocab] tensor or any oracle-conditioned run.
        need = tasks.pass_need(task, name)
        earliest = tokens.new_zeros(())
        states, pointer = None, False
        state_n = tasks.ISA_PASSES
        if task == 'isa' and y.ndim == 3:
            states = torch.cat((isa_initial(tokens, kind, self.cfg)[None], y))
        elif task == 'chase':
            need, states = chase_labels(tokens, name, self.intermediate)
            state_n = tasks.HOP_PASSES
        elif task in tasks.TABLE_TASKS and self.intermediate and 4 <= horizon < 2*need:
            # No pointer slot on this wire. With >=2x pointer room but no final
            # deadline yet, look for one witness, not a forced pass-2 pointer.
            y = table_pointer(tokens, kind, task, name)
            pointer = True
            earliest = tokens.new_tensor(2)
        if (self.feasible or self._uses_intermediates(task)) and not pointer:
            # Don't back-label a final answer onto pre-deadline ticks of a long suffix.
            earliest = torch.where(kind == 3, 2*torch.as_tensor(need, device=tokens.device), 0)
        if states is None:
            labels = y.unsqueeze(-1).expand(*y.shape, self.candidates)
        else:
            setup = tasks.PASS_NEED['chase'](0) if task == 'chase' else 0
            labels, floor = _window(states, horizon, state_n, self.candidates, setup=setup)
            if task == 'chase':
                # A query can witness the slow edge, or hold its final node from
                # its own (earlier) deadline. Both times include query setup.
                earliest = earliest.clamp_max(floor)
            else:
                earliest = torch.where(kind >= 2, earliest.clamp_min(floor), 0)
        return tokens, kind, Supervision(labels, earliest, pointer)
