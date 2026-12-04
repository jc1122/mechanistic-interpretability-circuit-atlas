"""Paired, halted evaluation on the same examples, budget, temperature and route seeds."""
import math
from statistics import fmean, pstdev

import torch
import torch.nn.functional as F

from .baselines import B2Transformer, B3Looped


def eval_args(p):
    p.add_argument('--eval-temperature', type=float, default=1., help='LFC readout/feedback T during evaluation')
    p.add_argument('--route-ensemble', type=int, default=1, metavar='K',
                   help='average readout probabilities over K routes on the same examples (G0: 16)')


class Score:
    def __init__(self, empty_id, loss_scope):
        if loss_scope not in ('target', 'nonempty-answer'):
            raise ValueError('unknown evaluation loss scope')
        self.empty_id, self.loss_scope = empty_id, loss_scope
        self.nll = self.ntarget = self.hits = self.nanswer = self.exact = self.rows = 0
        self.readable_hits = self.nreadable = 0

    def add(self, s, kind, target):
        self.add_logp(s.logp, kind, target)

    def add_logp(self, logp, kind, target):
        answer = kind == 3
        ok = logp.argmax(-1) == target
        readable = (target != -100) & (target != self.empty_id)  # includes checked scratch
        self.readable_hits += int((ok & readable).sum())
        self.nreadable += int(readable.sum())
        labels = target if self.loss_scope == 'target' else target.masked_fill(~(answer & readable), -100)
        self.nll += F.nll_loss(logp.transpose(1, 2), labels, ignore_index=-100, reduction='sum').item()
        self.ntarget += int((labels != -100).sum())
        self.hits += int((ok & answer).sum())
        self.nanswer += int(answer.sum())
        self.exact += int((ok | ~answer).all(-1).sum())
        self.rows += len(kind)

    def report(self):
        if not self.ntarget:
            raise ValueError(f'no evaluation targets in loss scope {self.loss_scope}')
        return dict(loss=self.nll / self.ntarget, answer_accuracy=self.hits / self.nanswer,
                    answer_exact=self.exact / self.rows,
                    nonempty_readout_accuracy=self.readable_hits / self.nreadable if self.nreadable else None)


class PassStats:
    def __init__(self, empty_id, loss_scope):
        self.score = Score(empty_id, loss_scope)
        self.entropy_sum = self.count = 0
        self.center = self.scatter = None

    def add(self, s, kind, target, *, logp=None):
        logp = s.logp if logp is None else logp
        self.score.add_logp(logp, kind, target)
        writable = kind >= 2
        lp = logp[writable]
        self.entropy_sum -= (lp.exp() * lp).sum().item()
        # Pool a centered Gram across batches, not a mean of minibatch ranks.
        x = s.h[writable].cpu().double()
        center = x.mean(0)
        z = x - center
        if self.count == 0:
            self.center, self.scatter = center, z.T @ z
        else:
            n = self.count + len(z)
            d = center - self.center
            self.scatter += z.T @ z + torch.outer(d, d) * (self.count * len(z) / n)
            self.center += d * (len(z) / n)
        self.count += len(z)

    def report(self):
        eig = torch.linalg.eigvalsh(self.scatter)
        sv = eig[eig > eig.max() * len(eig) * torch.finfo(eig.dtype).eps].sqrt()
        q = sv / sv.sum() if len(sv) else sv
        rank = float((-(q * q.log()).sum()).exp()) if len(q) else 0.
        return dict(**self.score.report(), entropy=self.entropy_sum / self.count, effective_rank=rank)


def run(model, tokens, kind, seed, epsilon, eta, *, temperature=1., cpu_routes=False, **kw):
    # Gate panels pair actual draws across backends, not just seed numbers
    # (native CUDA/XPU RNGs need not match CPU). Keep singleton IDs on-device.
    device = 'cpu' if cpu_routes and (model.config.bank_size > 1 or kw.get('light_p')) else tokens.device
    gen = torch.Generator(device=device).manual_seed(seed)
    return model(tokens, kind, generator=gen, epsilon=epsilon, eta=eta, temperature=temperature, **kw)


def exact_spread(rates):
    """One whole-panel answer-exact fraction per route seed, in seed order."""
    return dict(by_seed=rates, mean=fmean(rates), std=pstdev(rates), min=min(rates), max=max(rates))


class RouteProbe:
    """Paired evaluation of one layout. Mix probabilities, never recurrent states or votes."""
    def __init__(self, model, empty_id, loss_scope, route_ensemble, eval_temperature, *, per_pass=False, **layout):
        if route_ensemble < 1:
            raise ValueError('--route-ensemble must be positive')
        if not 0 < eval_temperature < math.inf:
            raise ValueError('--eval-temperature must be positive and finite')
        self.model, self.layout = model.eval(), layout
        self.k, self.temperature = route_ensemble, eval_temperature
        # A pin, bypass or singleton bank (without a sampled scaffold) has no route variance.
        random_blocks = model.config.bank_size > 1 and layout.get('pinned') is None and not layout.get('bypass')
        self.draws = self.k if random_blocks or layout.get('light_p', 0) > 0 else 1
        self.hits = [0] * self.draws
        self.passes = layout.get('passes', model.config.depth)
        self.curves = [PassStats(empty_id, loss_scope) for _ in range(self.passes)] if per_pass else []
        self.score = self.curves[-1].score if per_pass else Score(empty_id, loss_scope)

    @torch.inference_mode()
    def readouts(self, tokens, kind, target, seed, epsilon, eta, *, per_pass):
        """Paired predictions shared by §7 probes and the §15 skills panel."""
        for r in range(self.draws):
            trace = run(self.model, tokens, kind, seed + r, epsilon, eta, temperature=self.temperature, **self.layout)
            # Hold each independently halted draft out to the requested budget.
            lps = ([trace[min(t, len(trace) - 1)].logp for t in range(self.passes)]
                   if per_pass else [trace[-1].logp])
            if r == 0:
                first, sums = trace, lps
            else:
                sums = [torch.logaddexp(a, b) for a, b in zip(sums, lps, strict=True)]
            if self.draws > 1:
                self.hits[r] += int(((lps[-1].argmax(-1) == target) | (kind != 3)).all(-1).sum())
        # Log of the arithmetic mean of probabilities. K=1 uses the original logp exactly.
        if self.draws > 1:
            sums = [lp - math.log(self.draws) for lp in sums]
        return first, sums

    @torch.inference_mode()
    def add(self, tokens, kind, target, seed, epsilon, eta):
        first, sums = self.readouts(tokens, kind, target, seed, epsilon, eta, per_pass=bool(self.curves))
        if self.curves:
            for t, stats in enumerate(self.curves):
                stats.add(first[min(t, len(first) - 1)], kind, target, logp=sums[t])
        else:
            self.score.add_logp(sums[0], kind, target)
        return first  # a real route for rank/settle/flip diagnostics, not an ensemble latent

    def report(self):
        score = self.score.report()
        rates = ([n / self.score.rows for n in self.hits] if self.draws > 1 else [score['answer_exact']] * self.k)
        return dict(**score, route_spread=exact_spread(rates))


class SkillReadout:
    """Unhalted per-pass predictions for G1. Only LFC has routes and a configurable temperature."""
    def __init__(self, model, a, *, passes=None, bypass=False, compact=False):
        self.model, self.bypass, self.compact = model, bypass, compact
        self.fixed_depth = isinstance(model, B2Transformer)
        if isinstance(model, (B2Transformer, B3Looped)):
            if a.route_ensemble < 1 or not 0 < a.eval_temperature < math.inf:
                raise ValueError('expected positive route count and positive finite evaluation temperature')
            self.passes = 1 if self.fixed_depth else passes or model.config.passes
            self.route = None
        else:
            self.passes = passes or model.config.depth
            self.route = RouteProbe(model, None, 'nonempty-answer', a.route_ensemble, a.eval_temperature,
                                    passes=self.passes, bypass=bypass, extrapolate=self.passes > model.config.depth, cpu_routes=True)

    @torch.inference_mode()
    def predictions(self, data, seed):
        if self.route is not None and self.compact:
            # OOD s64 at 4x4 needs 1024 passes. Keep token IDs, not a thousand
            # [B,L,V] log-probabilities and residuals. Same paired draws/ensemble.
            r = self.route
            streams = [run(self.model, *data[:2], seed+i, 0., 0., stream=True, temperature=r.temperature, **r.layout)
                       for i in range(r.draws)]
            ids = []
            for states in zip(*streams, strict=True):
                mix = states[0].logp
                for s in states[1:]:
                    mix = torch.logaddexp(mix, s.logp)
                if r.draws > 1:
                    mix = mix - math.log(r.draws)  # same rounding as the regular probability ensemble
                ids.append(mix.argmax(-1))
            return torch.stack(ids).cpu().numpy()
        if self.route is not None:
            _, reads = self.route.readouts(*data, seed, 0., 0., per_pass=True)
        elif self.fixed_depth:
            reads = [self.model(*data[:2], bypass=self.bypass)]
        else:
            reads = self.model.forward_passes(*data[:2], passes=self.passes, bypass=self.bypass)
        return torch.stack([v.argmax(-1) for v in reads]).cpu().numpy()


def swap_routes(c):
    """Pinned probes. Relabeling a *uniform random* bank would hide bad swaps in expectation."""
    if c.loop_bank:
        return {}
    base = [k * c.bank_size for k in range(c.depth)]
    pins = {'pinned': base}
    for k in range(c.depth):
        for m in range(1, c.bank_size):
            perm = base.copy()
            perm[k] += m
            pins[f'within/{k}/0->{m}'] = perm
        if k + 1 < c.depth:
            perm = base.copy()
            perm[k], perm[k+1] = perm[k+1], perm[k]
            pins[f'cross/{k}<->{k+1}'] = perm
    return pins


@torch.inference_mode()
def measure(model, batches, *, seed, epsilon, eta, empty_id, loss_scope='target', light_p=1.,
            route_ensemble=1, eval_temperature=1.):
    c = model.config
    settings = (model, empty_id, loss_scope, route_ensemble, eval_temperature)
    normal = RouteProbe(*settings, per_pass=True)
    variants = {'skip': {'bypass': True}}
    if c.mode == 'specialist' and c.light_slots:
        if not 0 < light_p <= 1:
            raise ValueError('present-light probe needs 0 < light_p <= 1')
        variants['lights'] = {'light_p': light_p}
    variants.update({name: {'pinned': pin} for name, pin in swap_routes(c).items()})
    scores = {name: RouteProbe(*settings, **layout) for name, layout in variants.items()}
    flips = comparisons = settles = settle_sum = slots = wakes = 0
    for b, (tokens, kind, target) in enumerate(batches):
        args = (tokens, kind, target, seed + b, epsilon, eta)
        trace = normal.add(*args)
        time = torch.zeros_like(tokens)
        for t, s in enumerate(trace):
            time[s.awake & ~s.next_awake] = t + 1
            woke = ~s.awake & s.next_awake
            time[woke] = 0
            wakes += int(woke.sum())
            if t:
                flips += int(((trace[t-1].logp.argmax(-1) != s.logp.argmax(-1)) & s.awake).sum())
                comparisons += int(s.awake.sum())
        slots += int((kind >= 2).sum())
        settle_sum += int(time.sum())
        settles += int((time > 0).sum())
        for probe in scores.values():
            probe.add(*args)
    per_pass = [stats.report() for stats in normal.curves]
    probes = {name: score.report() for name, score in scores.items()}
    loss = per_pass[-1]['loss']  # deployed layout: no lights, normal draws
    swaps = {k: v['loss'] - probes['pinned']['loss'] for k, v in probes.items() if '/' in k}
    return dict(**normal.report(), route_ensemble=route_ensemble, eval_temperature=eval_temperature,
                per_pass=per_pass, skip=probes['skip'],
                light_present_loss=probes.get('lights', {}).get('loss'),
                light_gap=loss - probes['lights']['loss'] if 'lights' in probes else None,
                pinned_loss=probes.get('pinned', {}).get('loss'),
                within_level_gaps={k: v for k, v in swaps.items() if k.startswith('within')},
                cross_level_gaps={k: v for k, v in swaps.items() if k.startswith('cross')},
                settle_time=settle_sum / settles if settles else None, settled_fraction=settles / slots,
                flip_rate=flips / comparisons if comparisons else None, wakes=wakes)


@torch.inference_mode()
def compare_merge(before, after, batches, *, seed, epsilon, eta, empty_id, loss_scope='target',
                  route_ensemble=1, eval_temperature=1.):
    probes = [RouteProbe(m, empty_id, loss_scope, route_ensemble, eval_temperature) for m in (before, after)]
    for i, batch in enumerate(batches):
        for probe in probes:
            probe.add(*batch, seed + i, epsilon, eta)
    pre, post = (p.report() for p in probes)
    return dict(before=pre, after=post, loss_change=post['loss'] - pre['loss'])
