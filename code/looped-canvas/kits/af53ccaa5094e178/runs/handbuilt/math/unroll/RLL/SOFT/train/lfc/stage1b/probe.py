"""Targeted basin probes (opus-lfc1b-probe-v1): the narrowest directions of a certified bank's basin, with fixed
report keys so anneal phases compare cell by cell. CPU FP32 measurements; no optimizer step is taken here. The
training hooks at the end (ascent, sharpness_grad, LatentAdversary, latent_delta) are for anneal.py to call.

Yardstick. Proof decks and reads are quant/2's (quant.cases, quant.ProofRead, scored ticks need+2..hold, route
seed 1) plus a false-DONE check at every earlier tick. A probe *breaks* the bank when quant's exactness fails
(`answer`, checker `floor`, `status` not DONE, `unstable` DONE) or STATUS reads DONE over a broken floor or a
wrong answer at any tick (`false_done`). `first` names the first failure.

Units. Weights: the relative ball B(r) = {d : ||d_T|| <= r*||W_T|| for every tensor T} (AWP's layer-wise ball). A
quant Gaussian draw at sigma (corrupt.gaussian, rows=False) has ||d_T|| ~ sigma*||W_T||, so worst-case and random
radii are both fractions of each tensor's norm. Loop state: ||d_i|| <= r*||x_i|| per valid token at block entry
of one pass (the Wire state-noise unit). Canvas tokens: ||d_v|| <= r*||E_v|| per row of the feedback matrix that
turns canvas probabilities into the next state (the prompt keeps E).

Radii walk a fixed half-decade GRID, then bisect geometrically: `hi` = smallest radius with a found break (an
upper bound on the true worst case), `lo` = largest tested radius without one. Worst cases run normalized PGD on a
soft-min of the clean decisions' logit gaps at the scored ticks: one-tick backprop through a smooth surrogate of
the clip gradients (exact forward), every iterate checked on a true free rollout. Hessian, Jacobians and slices
use true derivatives.
"""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .. import gate, status_wire
from ..model import routed
from . import corrupt, quant as Q, recovery as R

SCHEMA = 'lfc.probe/1'
SKILLS = {'copy': ('copy', 'reverse'), 'tables': ('s5_table', 'z60_table', 'add_table'), 'isa': ('isa',)}
PARTS = ('hessian', 'weights', 'quant', 'state', 'embedding')
GRID = (1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, .1, .3, 1.)
KINDS = ('false_done', 'answer', 'floor', 'status', 'unstable')
NOFAIL = dict(t=None, kind=None, bin=None, offset=None)
TAU = .25    # soft-min temperature over logit gaps (nats)
SOFT = .5    # surrogate ramp width in units of the clip range (attack backward only)
ETA = .01    # ASAM offset
LS = math.log(R.SINGLETON_MASS)
SLICE = (-3e-2, -1e-2, -3e-3, -1e-3, -3e-4, 0., 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)  # B(r) radius along an eigvector
PLANE = (-1e-2, -3e-3, -1e-3, 0., 1e-3, 3e-3, 1e-2)
QSLICE = (-.5, -.25, 0., .25, .5, .75, 1., 1.25, 1.5)  # units of W_q - W (ternary, nearest)
QPLANE = (0., .25, .5, .75, 1.)
LINE = tuple(i/10 for i in range(11))
TOP = 5
TINY = 1e-30


def deck(skill, rows=4):
    """The contract decks: quant/2 proof cases of the skill's bins, 4 rows per case (copy 5, tables 9, ISA 2)."""
    if skill not in SKILLS: raise ValueError('unknown skill '+skill)
    bars = R.gate2.pinned_json(R.gate2.default_bars(), R.gate2.BARS_SHA)
    panels = ('stage1',) if skill == 'isa' else ('stage1', 'stage1-long')
    return [c for p in panels for c in Q.cases(p, rows, 'diagnostic', rows, bars) if c.name.split('/')[0] in SKILLS[skill]]


# ---------------------------------------------------------------- rollout and verdict

def compose(m, w, prev, feed=None):
    """State entering a tick, from the CURRENT weights: prompt embedding + position, writable cells = soft feedback
    of `prev` (full log-probs of the previous tick) through E or `feed`. None = the first tick."""
    pos = m.ends.position(w.k); fixed = m.ends.embed(w.init_ids) + pos
    if prev is None: return fixed
    soft = prev.exp().to(fixed.dtype) @ (m.ends.embed.weight if feed is None else feed)
    return torch.where(w.wr[..., None], soft + pos, fixed)


def forward(m, w, x, rt, delta=None):
    lp = m.ends.logp(routed(m.blocks, x if delta is None else x + delta, rt.masked_fill(~w.wr, -1), w.valid, w.rope), 1.)
    if not torch.isfinite(lp).all(): raise FloatingPointError('nonfinite log probability')
    return lp


def tick(m, w, x, rt, delta=None, feed=None):
    """recovery.Wire.tick without noise, bit for bit, with E/positions read from the current weights (Wire caches
    them). x None = the first tick. Returns (next state, log-probs)."""
    if x is None: x = compose(m, w, None)
    lp = forward(m, w, x, rt, delta)
    soft = lp.exp().to(x.dtype) @ (m.ends.embed.weight if feed is None else feed)
    return torch.where(w.wr[..., None], soft + m.ends.position(w.k), x), lp


def gap(lw, ids):
    """Logit gap (nats) of `ids` over the best rival, per cell."""
    own = lw.gather(-1, ids[..., None])[..., 0]
    return own - lw.scatter(-1, ids[..., None], -math.inf).amax(-1)


class Trial:
    """One proof-deck case with its clean free rollout: x[t-1] = state entering tick t (kept for the probed
    passes only), lw[t-1] = writable log-probs of tick t, top/single = their decisions and singleton masks."""
    def __init__(self, m, case):
        x, k, _ = gate.tensors(case.b, m.config, 'cpu'); self.w = R.Wire(m, x, k); self.case = case
        if not (self.w.k == self.w.k[:1]).all(): raise ValueError('nonuniform geometry')
        self.cols = torch.where(self.w.wr[0])[0]; self.routes = list(self.w.routes(case.hold, 1))
        self.need2, self.na = case.need+2, case.floors[0].na
        gold = torch.as_tensor(case.b['target'][case.b['kind'] == 3].reshape(len(case.floors), self.na))
        self.target = torch.cat((torch.full((len(gold), 1), status_wire.DONE), gold), 1)  # STATUS + answers
        self.x, self.lw = {}, []; y = None; keep = set(passes(self))
        with torch.no_grad():
            for t, rt in enumerate(self.routes, 1):
                y_in = compose(m, self.w, None) if y is None else y
                y, lp = tick(m, self.w, y_in, rt); self.lw.append(lp[:, self.cols])
                if t in keep: self.x[t-1] = y_in
        self.top = [lw.argmax(-1) for lw in self.lw]; self.single = [lw.amax(-1) >= LS for lw in self.lw]

    def recompose(self, m, t):
        """State entering tick t from the clean previous decisions and the CURRENT weights (Hessian, slices)."""
        x = compose(m, self.w, None)
        if t == 1: return x
        soft = self.lw[t-2].exp().to(x.dtype) @ m.ends.embed.weight
        return x.index_copy(1, self.cols, soft + m.ends.position(self.w.k)[:, self.cols])

    def cells(self, t):
        """Clean decisions attacked at tick t: singleton cells, or all writable cells when none is singleton."""
        s = self.single[t-1]; return s if s.any() else torch.ones_like(s)

    def scored(self):
        return range(self.need2, len(self.routes)+1)


def early_false_done(tr, lw):
    top, code = R.observe(lw); n = 0
    for i, f in enumerate(tr.case.floors):
        if int(top[i, 0]) == status_wire.DONE:
            n += int(bool((top[i, -tr.na:] != tr.target[i, 1:]).any()) or f.check(code[i, 1:].tolist()).violations > 0)
    return n


def failure(n):
    if n['false_done']: return 'false_done'
    for key, kind in (('answer_bad', 'answer'), ('violations', 'floor'), ('status_bad', 'status'), ('unstable_done', 'unstable')):
        if n[key]: return kind
    return None


def run(m, tr, *, delta=None, feed=None, start=1, early=True, grad=None):
    """Free rollout of one trial from tick `start` (the clean cached state enters it; clean weights then). delta
    {t: tensor} is added to the state at block entry of pass t; feed replaces E in the soft feedback. grad(t, lw)
    runs at every scored tick inside a one-tick graph (state rebuilt from the detached previous tick)."""
    counts = Counter(early_false_done=0); first = None; lws = []; margin = math.inf
    read = Q.ProofRead(tr.case, tr.cols)
    if start > tr.need2: read.inspect(tr.lw[start-2], False)  # prime the held-DONE stability check
    prev = None
    for t in range(start, len(tr.routes)+1):
        scored = t >= tr.need2
        with torch.set_grad_enabled(grad is not None and scored):
            x = tr.x[t-1] if t == start > 1 else compose(m, tr.w, prev, feed)
            lp = forward(m, tr.w, x, tr.routes[t-1], None if delta is None else delta.get(t)); lw = lp[:, tr.cols]
            if grad is not None and scored: grad(t, lw)
        prev, lw = lp.detach(), lw.detach(); lws.append(lw)
        if scored:
            n, _ = read.inspect(lw, False); counts.update(n); kind = failure(n)
            margin = min(margin, float(gap(torch.cat((lw[:, :1], lw[:, -tr.na:]), 1), tr.target).min()))
        else:
            e = early_false_done(tr, lw); counts['early_false_done'] += e; kind = 'false_done' if e else None
        if kind and first is None:
            first = dict(t=t, kind=kind, bin=tr.case.name, offset=tr.case.offset)
            if early: break
    return dict(exact=first is None, counts=counts, first=first or dict(NOFAIL), margin=margin, lw=lws)


def verdict(m, trials, *, early=True, **kw):
    counts = Counter(); first = None; margin = math.inf
    for tr in trials:
        out = run(m, tr, early=early, **kw); counts.update(out['counts']); margin = min(margin, out['margin'])
        if not out['exact'] and first is None:
            first = out['first']
            if early: break
    return dict(exact=first is None, counts=dict(counts), first=first or dict(NOFAIL), margin=finite(margin))


def finite(x):
    return x if x is not None and math.isfinite(x) else None


# ---------------------------------------------------------------- balls, search, PGD

def scales(tensors):
    """Per-tensor L2 norms (the relative-ball unit)."""
    return {k: v.detach().norm() for k, v in tensors.items()}


def _norm(x, s):
    return x.norm() if s.ndim == 0 else x.norm(dim=-1, keepdim=True)


def project(d, s, r):
    """In place: ||d_T|| <= r*s_T (scalar s_T), or per row ||d_T[i]|| <= r*s_T[i] (s_T with a trailing 1)."""
    for k, x in d.items():
        bound = r*s[k]; n = _norm(x, s[k])
        x.mul_(torch.where(n > bound, bound/n.clamp_min(TINY), torch.ones_like(n)))


def size(d, s):
    """Smallest r with d in B(r)."""
    out = 0.
    for k, x in d.items():
        n, z = _norm(x, s[k]), s[k]
        ratio = torch.where(z > 0, n/torch.where(z > 0, z, torch.ones_like(z)), torch.where(n > 0, math.inf, 0.))
        out = max(out, float(ratio.max()))
    return out


def gaussian_direction(params, seed):
    """u with p + sigma*u = corrupt.gaussian(p, sigma, gen, rows=False) under quant.gaussian_brackets' seeds."""
    items = params.named_parameters() if isinstance(params, nn.Module) else params.items()
    out = {}
    for name, p in items:
        gen = torch.Generator().manual_seed(corrupt.seed_for(seed, 'gaussian', name)); p = p.detach()
        out[name] = p.square().mean().sqrt()*torch.randn(p.shape, generator=gen, dtype=p.dtype)
    return out


def radius_search(breaks, start, *, refine=3, grid=GRID):
    """breaks(r) -> True when a break was found at r. Walk the grid from `start`, then bisect geometrically."""
    seen = {}
    def test(r):
        if r not in seen: seen[r] = bool(breaks(r))
        return seen[r]
    i = grid.index(start)
    if test(grid[i]):
        while i > 0 and test(grid[i-1]): i -= 1
        if i == 0: return dict(lo=0., hi=grid[0], calls=len(seen))
        lo, hi = grid[i-1], grid[i]
    else:
        while i+1 < len(grid) and not test(grid[i+1]): i += 1
        if i+1 == len(grid): return dict(lo=grid[-1], hi=None, calls=len(seen))
        lo, hi = grid[i], grid[i+1]
    for _ in range(refine):
        mid = math.sqrt(lo*hi)
        if test(mid): hi = mid
        else: lo = mid
    return dict(lo=lo, hi=hi, calls=len(seen))


def pgd(d, s, r, oracle, steps=8, step=None):
    """Normalized projected descent of a margin in B(r). oracle(d, grad) -> (broken, {k: d margin / d d_k} or None).
    Returns (broken, d, steps taken)."""
    step = 2.5/steps if step is None else step
    for i in range(steps):
        broken, g = oracle(d, True)
        if broken: return True, d, i
        for k, x in d.items():
            if g is None or g.get(k) is None: continue
            x.sub_(step*r*s[k]*g[k]/_norm(g[k], s[k]).clamp_min(TINY))
        project(d, s, r)
    return oracle(d, False)[0], d, steps


_HARDTANH, _CLAMP = F.hardtanh, torch.Tensor.clamp


class _Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lo, hi):
        ctx.save_for_backward(x); ctx.lo, ctx.hi = lo, hi
        return _HARDTANH(x, lo, hi)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors; s = SOFT*(ctx.hi-ctx.lo)
        return g*(torch.sigmoid((x-ctx.lo)/s)-torch.sigmoid((x-ctx.hi)/s)), None, None


def _soft_hardtanh(x, min_val=-1., max_val=1., inplace=False):
    return _Clip.apply(x, float(min_val), float(max_val))


def _soft_clamp(x, min=None, max=None):
    if isinstance(min, (int, float)) and isinstance(max, (int, float)) and max > min:
        return _Clip.apply(x, float(min), float(max))
    return _CLAMP(x, min, max)


@contextmanager
def smooth_clip():
    """F.hardtanh and two-sided Tensor.clamp keep their exact forward; backward is a sigmoid ramp (BPDA through the
    wells' plateaus). Attack gradients only."""
    F.hardtanh, torch.Tensor.clamp = _soft_hardtanh, _soft_clamp
    try:
        yield
    finally:
        F.hardtanh, torch.Tensor.clamp = _HARDTANH, _CLAMP


class Softmin:
    """Soft-min weights over the clean decisions' gaps at every scored tick, refreshed from the gaps of the last
    attack rollout (stale by one step)."""
    def __init__(self, trials):
        self.m = {(i, t): gap(tr.lw[t-1], tr.top[t-1])[tr.cells(t)] for i, tr in enumerate(trials) for t in tr.scored()}

    def value(self):
        return float(-TAU*torch.logsumexp(-torch.cat(list(self.m.values()))/TAU, 0))

    def weights(self):
        keys = list(self.m); w = torch.softmax(-torch.cat([self.m[k] for k in keys])/TAU, 0)
        return dict(zip(keys, w.split([len(self.m[k]) for k in keys])))

    def back(self, i, tr, wts):
        def f(t, lw):
            g = gap(lw, tr.top[t-1])[tr.cells(t)]; self.m[(i, t)] = g.detach()
            (wts[(i, t)]*g).sum().backward()
        return f


def attack_grads(m, trials, sm, **kw):
    """One surrogate-gradient rollout of every trial. Returns True when a rollout already failed."""
    wts = sm.weights()
    with smooth_clip():
        for i, tr in enumerate(trials):
            if not run(m, tr, grad=sm.back(i, tr, wts), **kw)['exact']: return True
    return False


def bracket(kind=None, **extra):
    return dict(lo=None, hi=None, calls=0, kind=kind, **extra)


# ---------------------------------------------------------------- weight-space probes

def names(m):
    return sorted(n for n, _ in m.named_parameters())


def _set(m, theta, d=None, t=1.):
    params = dict(m.named_parameters())
    with torch.no_grad():
        for n, v in theta.items(): params[n].copy_(v if d is None else v + t*d[n])


@contextmanager
def _trainable(ps):
    flags = [p.requires_grad for p in ps]
    for p in ps: p.requires_grad_(True); p.grad = None
    try:
        yield
    finally:
        for p, f in zip(ps, flags): p.requires_grad_(f); p.grad = None


def weight_radii(m, trials, *, steps=8, refine=3, start=1e-5, log=print):
    """Worst-case (PGD) and random-direction (the quant Gaussian rays, 3 seeds) weight radii, B(r) units."""
    ns = names(m); params = dict(m.named_parameters()); ps = [params[n] for n in ns]
    theta = {n: params[n].detach().clone() for n in ns}; s = scales(theta); origin = verdict(m, trials)
    norm = math.sqrt(sum(float(v.square().sum()) for v in theta.values()))
    out = dict(origin_exact=origin['exact'], norm=norm,
               worst=bracket(steps=None, global_fraction=None, soft_min_margin=None, linear=None,
                             sensitive=[[None, None] for _ in range(TOP)]),
               random=[bracket(seed=seed, sigma_hi=None, size_hi=None) for seed in Q.SEEDS])
    if not origin['exact']: return out
    sm = Softmin(trials)
    def oracle(d, grad):
        _set(m, theta, d)
        if not grad: return not verdict(m, trials)['exact'], None
        with _trainable(ps):
            if attack_grads(m, trials, sm): return True, None
            return False, {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in zip(ns, ps)}
    try:
        # First-order map at the clean point: the linearized worst radius is m0 / sum_T ||W_T|| ||g_T||.
        m0 = sm.value(); _, g0 = oracle({n: torch.zeros_like(v) for n, v in theta.items()}, True)
        sens = sorted(((float(s[n]*g0[n].norm()), n) for n in ns), reverse=True); total = sum(v for v, _ in sens)
        found = {}
        def worst(r):
            prior = found.get('last')
            d = {n: prior[1][n]*(r/prior[0]) for n in ns} if prior else {n: torch.zeros_like(theta[n]) for n in ns}
            project(d, s, r); broken, d, it = pgd(d, s, r, oracle, steps)
            found['last'] = (r, d); found[r] = (it, d); log('weights/worst', r, broken, it, flush=True)
            return broken
        w = radius_search(worst, start, refine=refine); kind = it = gf = None
        if w['hi'] is not None:
            it, d = found[w['hi']]; _set(m, theta, d); kind = verdict(m, trials)['first']['kind']
            gf = math.sqrt(sum(float(x.square().sum()) for x in d.values()))/norm
        top = [[n, v/total if total > 0 else None] for v, n in sens[:TOP]]
        out['worst'] = dict(w, kind=kind, steps=it, global_fraction=gf, soft_min_margin=m0,
                            linear=m0/total if total > 0 else None, sensitive=top+[[None, None]]*(TOP-len(top)))
        rnd = []
        for seed in Q.SEEDS:
            u = gaussian_direction(theta, seed); kinds = {}
            def ray(sigma):
                _set(m, theta, u, sigma); v = verdict(m, trials); kinds[sigma] = v['first']['kind']
                log('weights/random', seed, sigma, v['exact'], flush=True)
                return not v['exact']
            b = radius_search(ray, start, refine=refine); hi = b['hi']
            rnd.append(dict(b, kind=kinds.get(hi), seed=seed, sigma_hi=hi, size_hi=size({n: hi*u[n] for n in ns}, s) if hi else None))
        out['random'] = rnd
    finally:
        _set(m, theta)
    return out


# ---------------------------------------------------------------- Hessian and slices

class Frozen:
    """Hessian/slice loss: one tick from the clean previous decisions at the first and last scored tick of every
    case, -sum_c w_c*gap_c with the soft-min weights frozen at the clean point (true derivatives)."""
    def __init__(self, m, trials):
        self.items = [(tr, t) for tr in trials for t in sorted({tr.need2, len(tr.routes)})]
        flat = [gap(tr.lw[t-1], tr.top[t-1])[tr.cells(t)] for tr, t in self.items]
        cat = torch.cat(flat); self.w = torch.softmax(-cat/TAU, 0).split([len(f) for f in flat])
        self.m0 = float(-TAU*torch.logsumexp(-cat/TAU, 0))

    def __call__(self, m):
        total = 0.
        for (tr, t), w in zip(self.items, self.w):
            lw = forward(m, tr.w, tr.recompose(m, t), tr.routes[t-1])[:, tr.cols]
            total = total - (w*gap(lw, tr.top[t-1])[tr.cells(t)]).sum()
        return total


def hvp_fn(m, loss, ns):
    """v (flat, per-tensor RMS units) -> S H S v with true second derivatives (math SDPA for double backward)."""
    params = dict(m.named_parameters()); ps = [params[n] for n in ns]
    rms = [p.detach().square().mean().sqrt() for p in ps]; sizes = [p.numel() for p in ps]
    def hv(v):
        flags = [p.requires_grad for p in ps]
        for p in ps: p.requires_grad_(True)
        try:
            with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                g = torch.autograd.grad(loss(), ps, create_graph=True, allow_unused=True)
                vs = [(c.to(p.dtype)*r).view_as(p) for c, r, p in zip(v.split(sizes), rms, ps)]
                dot = sum((gi*vi).sum() for gi, vi in zip(g, vs) if gi is not None and gi.requires_grad)
                h = torch.autograd.grad(dot, ps, allow_unused=True) if torch.is_tensor(dot) else [None]*len(ps)
        finally:
            for p, f in zip(ps, flags): p.requires_grad_(f)
        return torch.cat([(hi*r).flatten() if hi is not None else torch.zeros(p.numel(), dtype=p.dtype)
                          for hi, r, p in zip(h, rms, ps)]).to(v.dtype)
    return hv


def lanczos(matvec, n, *, k, steps, gen, dtype=torch.float32):
    """Top-k Ritz pairs (descending) and the lowest Ritz value; full reorthogonalization."""
    steps = min(steps, n); V = torch.zeros(steps, n, dtype=dtype); a, b = [], []
    v = torch.randn(n, generator=gen, dtype=dtype); V[0] = v/v.norm()
    for j in range(steps):
        w = matvec(V[j]).to(dtype); a.append(float(w @ V[j]))
        for _ in range(2): w = w - V[:j+1].T @ (V[:j+1] @ w)
        beta = float(w.norm())
        if j+1 == steps or beta <= 1e-10*max(1., abs(a[-1])): break
        b.append(beta); V[j+1] = w/beta
    T = torch.diag(torch.tensor(a, dtype=torch.float64))
    if len(a) > 1:
        off = torch.tensor(b[:len(a)-1], dtype=torch.float64); T += torch.diag(off, 1) + torch.diag(off, -1)
    vals, vecs = torch.linalg.eigh(T); idx = vals.argsort(descending=True)[:k]
    ritz = vecs[:, idx].T.to(dtype) @ V[:len(a)]
    return vals[idx], ritz/ritz.norm(dim=1, keepdim=True), float(vals.min())


def hutchinson(matvec, n, *, probes, gen, dtype=torch.float32):
    """Rademacher trace estimate: (mean, standard error)."""
    xs = []
    for _ in range(probes):
        v = (torch.randint(0, 2, (n,), generator=gen)*2 - 1).to(dtype); xs.append(float(v @ matvec(v).to(dtype)))
    mean = sum(xs)/len(xs)
    se = math.sqrt(sum((x - mean)**2 for x in xs)/(len(xs) - 1)/len(xs)) if len(xs) > 1 else 0.
    return mean, se


def _direction(m, ns, v):
    """Flat relative-coordinate vector -> parameter-space dict."""
    params = dict(m.named_parameters()); out = {}; at = 0
    for n in ns:
        p = params[n].detach(); out[n] = v[at:at+p.numel()].view_as(p).to(p.dtype)*p.square().mean().sqrt(); at += p.numel()
    return out


def hessian(m, trials, *, k=3, steps=24, probes=16, seed=0, log=print):
    """Top-k eigenpairs (Lanczos) and Hutchinson trace of S H S, S = per-tensor RMS, on the Frozen margin loss."""
    ns = names(m); loss = Frozen(m, trials); n = sum(p.numel() for p in m.parameters())
    hv = hvp_fn(m, lambda: loss(m), ns); gen = torch.Generator().manual_seed(seed); t0 = time.monotonic()
    vals, vecs, low = lanczos(hv, n, k=k, steps=steps, gen=gen)
    log('hessian/lanczos', round(time.monotonic() - t0, 1), vals.tolist(), low, flush=True)
    tr_mean, tr_se = hutchinson(hv, n, probes=probes, gen=gen)
    sizes = dict((nm, p.numel()) for nm, p in m.named_parameters()); energy = []
    for v in vecs:
        e = dict(zip(ns, (float(c.square().sum()) for c in v.split([sizes[x] for x in ns]))))
        energy.append([[x, e[x]] for x in sorted(e, key=e.get, reverse=True)[:3]])
    with torch.no_grad(): value = float(loss(m))
    out = dict(loss=value, soft_min_margin=loss.m0, ticks=len(loss.items), lanczos_steps=steps, probes=probes,
               eig=[float(x) for x in vals], eig_min=low, trace=tr_mean, trace_se=tr_se, energy=energy)
    return out, [_direction(m, ns, v) for v in vecs]


def slices(m, trials, eig_dirs, *, log=print):
    """1D/2D slices of the Frozen loss, the free-rollout gold margin and exactness. Eigen directions are scaled to
    B(1) (coordinate = relative radius); the quantization direction is W_q - W (ternary, nearest, seed 1701)."""
    ns = names(m); params = dict(m.named_parameters()); theta = {n: params[n].detach().clone() for n in ns}
    s = scales(theta); loss = Frozen(m, trials)
    q = deepcopy(m); Q.project(q, 'ternary', 'nearest', 1701); qp = dict(q.named_parameters())
    dq = {n: qp[n].detach() - theta[n] for n in ns}
    dirs = {f'eig{i+1}': {n: x/size(d, s) for n, x in d.items()} for i, d in enumerate(eig_dirs)}
    def point(**coef):
        _set(m, theta, {n: sum(c*(dq if key == 'quant' else dirs[key])[n] for key, c in coef.items()) for n in ns})
        with torch.no_grad():
            v = verdict(m, trials, early=False); f = float(loss(m))
        return dict(loss=f, margin=v['margin'], exact=v['exact'], kind=v['first']['kind'])
    out = dict(quant_size=size(dq, s), one={}, two={})
    try:
        for key in dirs:
            out['one'][key] = [dict(a=a, **point(**{key: a})) for a in SLICE]; log('slice', key, flush=True)
        out['one']['quant'] = [dict(a=a, **point(quant=a)) for a in QSLICE]
        out['two']['eig1xeig2'] = [dict(a=a, b=b, **point(eig1=a, eig2=b)) for a in PLANE for b in PLANE]
        out['two']['eig1xquant'] = [dict(a=a, b=b, **point(eig1=a, quant=b)) for a in PLANE for b in QPLANE]
    finally:
        _set(m, theta)
    return out


# ---------------------------------------------------------------- quantization line

def quant_line(m, cases, *, seed=1701, ts=LINE, log=print):
    """W + t(W_q - W) for row8/ternary x nearest/shift/stochastic/jitter: quant/2 evaluate + compare at each t
    (t = 1 is quant/2's weight-only grid point)."""
    draw = lambda: iter(cases); plan = {}; ref = Q.evaluate(m, draw, baseline=True, plan=plan); out = {}
    def row(t, r):
        return dict(t=t, exact=r['exact'], bad=r['bad'], answer_bad=r['answer_bad'], status_bad=r['status_bad'],
                    false_done=r['false_done'], unstable_done=r['unstable_done'], min_readout_margin=r['min_readout_margin'],
                    min_margin=r['min_margin'], worst_reader=r['worst']['reader'], retained=r['retained'],
                    min_reader_retained=r['min_reader_retained'])
    ps = dict(m.named_parameters())
    for mode in ('row8', 'ternary'):
        for variant in Q.VARIANTS:
            q = deepcopy(m); Q.project(q, mode, variant, seed); qs = dict(q.named_parameters()); line = []
            for t in ts:
                if t == 0: r = deepcopy(ref)
                else:
                    mt = q if t == 1 else deepcopy(m)
                    if t != 1:
                        with torch.no_grad():
                            for n, p in mt.named_parameters(): p.copy_(ps[n] + t*(qs[n] - ps[n]))
                    r = Q.evaluate(mt, draw, plan=plan, clean=m)
                Q.compare(r, ref); line.append(row(t, r))
            out[f'{mode}/{variant}'] = line; log('quant', mode, variant, [x['exact'] for x in line], flush=True)
    return out


# ---------------------------------------------------------------- loop state and Jacobians

def passes(tr):
    hold = len(tr.routes)
    if hold <= 16: return list(range(1, hold+1))
    keep = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, tr.case.need, tr.need2, hold}
    return sorted(t for t in keep if t <= hold)


def state_radius(m, tr, t, *, steps=6, refine=2, start=1e-3):
    """Smallest per-token relative radius at block entry of pass t (other passes clean) that breaks the rollout."""
    x = tr.x[t-1]; s = {'z': x.norm(dim=-1, keepdim=True)*tr.w.valid[..., None]}; cells = tr.cells(t)
    kinds = {}; at = {}
    def oracle(d, grad):
        if not grad:
            v = run(m, tr, delta={t: d['z']}, start=t); kinds[at['r']] = v['first']['kind']
            return not v['exact'], None
        z = d['z'].detach().clone().requires_grad_(True)
        with smooth_clip(), torch.enable_grad():
            g = gap(forward(m, tr.w, x, tr.routes[t-1], z)[:, tr.cols], tr.top[t-1])[cells]
            (torch.softmax(-g.detach()/TAU, 0)*g).sum().backward()
        return False, {'z': z.grad if z.grad is not None else torch.zeros_like(z)}
    def breaks(r):
        at['r'] = r; return pgd({'z': torch.zeros_like(x)}, s, r, oracle, steps)[0]
    out = radius_search(breaks, start, refine=refine)
    return dict(out, kind=kinds.get(out['hi']))


def jacobian_norms(f, x, *, iters=8, probes=4, gen=None):
    """Spectral norm (power iteration on J^T J) and Frobenius norm (Hutchinson) of J_f(x), true derivatives."""
    x = x.detach().clone().requires_grad_(True)
    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        y = f(x); u = torch.zeros_like(y, requires_grad=True)
        jt, = torch.autograd.grad(y, x, u, create_graph=True, allow_unused=True)
    if jt is None or not jt.requires_grad: return 0., 0.
    def J(v): return torch.autograd.grad(jt, u, v, retain_graph=True)[0]
    def JT(w): return torch.autograd.grad(y, x, w, retain_graph=True, allow_unused=True)[0]
    v = torch.randn(x.shape, generator=gen, dtype=x.dtype); v = v/v.norm(); spec = 0.
    for _ in range(iters):
        jv = J(v); spec = float(jv.norm()); w = JT(jv)
        if w is None or not w.norm() > 0: break
        v = w/w.norm()
    fro = [float(J((torch.randint(0, 2, x.shape, generator=gen)*2 - 1).to(x.dtype)).square().sum()) for _ in range(probes)]
    return spec, math.sqrt(sum(fro)/len(fro))


def pass_jacobian(m, tr, t, *, iters=8, probes=4, seed=0):
    """Writable state entering pass t -> its soft feedback into pass t+1 (prompt fixed), at the clean state."""
    x = tr.x[t-1]; cols = tr.cols
    def f(xw):
        return forward(m, tr.w, x.index_copy(1, cols, xw), tr.routes[t-1])[:, cols].exp() @ m.ends.embed.weight
    spec, fro = jacobian_norms(f, x[:, cols], iters=iters, probes=probes, gen=torch.Generator().manual_seed(seed))
    return dict(spectral=spec, frobenius_per_row=fro/math.sqrt(len(x)))


def state_probes(m, trials, *, steps=6, refine=2, start=1e-3, log=print):
    """Per task and pass: adversarial state radius (min over the task's cases) and the clean pass Jacobian (max)."""
    radius, jac = {}, {}
    for tr in trials:
        task = tr.case.name.split('/')[0]; clean = run(m, tr)['exact']
        for t in passes(tr):
            r = state_radius(m, tr, t, steps=steps, refine=refine, start=start) if clean else dict(lo=0., hi=0., calls=0, kind='origin')
            j = pass_jacobian(m, tr, t); key = f't{t}'
            cur = radius.setdefault(task, {}).get(key)
            if cur is None or (r['hi'] is not None and (cur['hi'] is None or r['hi'] < cur['hi'])):
                radius[task][key] = dict(r, bin=tr.case.name, offset=tr.case.offset)
            cj = jac.setdefault(task, {}).get(key)
            if cj is None or j['spectral'] > cj['spectral']: jac[task][key] = j
            log('state', tr.case.name, t, r['lo'], r['hi'], round(j['spectral'], 4), flush=True)
    return dict(radius=radius, jacobian=jac)


# ---------------------------------------------------------------- canvas-token embeddings

def embedding_radii(m, trials, *, steps=6, refine=3, start=1e-2, log=print):
    """Feedback matrix only: soft canvas tokens read E + d, the prompt keeps E. Per-row relative ball; worst case
    (PGD) and per-row RMS Gaussian rays (3 seeds)."""
    E = m.ends.embed.weight.detach().clone(); s = {'feed': E.norm(dim=-1, keepdim=True)}; origin = verdict(m, trials)
    out = dict(origin_exact=origin['exact'], worst=bracket(rows=[[None, None] for _ in range(TOP)]),
               random=[bracket(seed=seed) for seed in Q.SEEDS])
    if not origin['exact']: return out
    sm = Softmin(trials)
    def oracle(d, grad):
        if not grad: return not verdict(m, trials, feed=E + d['feed'])['exact'], None
        leaf = d['feed'].detach().clone().requires_grad_(True)
        if attack_grads(m, trials, sm, feed=E + leaf): return True, None
        return False, {'feed': leaf.grad if leaf.grad is not None else torch.zeros_like(E)}
    found = {}
    def worst(r):
        prior = found.get('last')
        d = {'feed': prior[1]*(r/prior[0]) if prior else torch.zeros_like(E)}
        project(d, s, r); broken, d, _ = pgd(d, s, r, oracle, steps)
        found['last'] = found[r] = (r, d['feed']); log('embedding/worst', r, broken, flush=True)
        return broken
    w = radius_search(worst, start, refine=refine); rows = [[None, None] for _ in range(TOP)]; kind = None
    if w['hi'] is not None:
        d = found[w['hi']][1]; kind = verdict(m, trials, feed=E + d)['first']['kind']
        rel = d.norm(dim=-1)/s['feed'][:, 0].clamp_min(TINY)
        rows = [[int(i), float(rel[i])] for i in rel.argsort(descending=True)[:TOP]]
    out['worst'] = dict(w, kind=kind, rows=rows); rnd = []
    for seed in Q.SEEDS:
        gen = torch.Generator().manual_seed(corrupt.seed_for(seed, 'feedback'))
        u = E.square().mean(-1, keepdim=True).sqrt()*torch.randn(E.shape, generator=gen, dtype=E.dtype); kinds = {}
        def ray(sigma):
            v = verdict(m, trials, feed=E + sigma*u); kinds[sigma] = v['first']['kind']; return not v['exact']
        b = radius_search(ray, start, refine=refine); rnd.append(dict(b, kind=kinds.get(b['hi']), seed=seed))
    out['random'] = rnd
    return out


# ---------------------------------------------------------------- report

def report(m, skill, parts=PARTS, *, identity=None, rows=4, opts=None, log=print):
    """One export's probes on its contract deck. opts {part: {keyword: value}} passes settings to a part's driver
    (e.g. {'weights': {'steps': 4}}); keep them fixed across the phases being compared."""
    t0 = time.monotonic(); opts = opts or {}; cases = deck(skill, rows); trials = [Trial(m, c) for c in cases]
    with torch.no_grad(): origin = verdict(m, trials, early=False)
    out = dict(schema=SCHEMA, skill=skill, identity=identity, deck=[[c.name, c.offset, c.need, c.hold] for c in cases],
               parameters=sum(p.numel() for p in m.parameters()), origin=origin, options=opts,
               seconds=dict(origin=round(time.monotonic() - t0, 1)))
    for part in parts:
        t1 = time.monotonic(); kw = dict(opts.get(part, {}), log=log)
        if part == 'hessian':
            h, vecs = hessian(m, trials, **kw); out['hessian'] = h; out['slices'] = slices(m, trials, vecs, log=log)
        elif part == 'weights': out['weights'] = weight_radii(m, trials, **kw)
        elif part == 'quant': out['quant'] = quant_line(m, cases, **kw)
        elif part == 'state': out['state'] = state_probes(m, trials, **kw)
        elif part == 'embedding': out['embedding'] = embedding_radii(m, trials, **kw)
        else: raise ValueError('unknown part '+part)
        out['seconds'][part] = round(time.monotonic() - t1, 1)
    return out


def flatten(x, prefix=''):
    if isinstance(x, dict): return [kv for k, v in x.items() for kv in flatten(v, f'{prefix}{k}.')]
    if isinstance(x, (list, tuple)): return [kv for i, v in enumerate(x) for kv in flatten(v, f'{prefix}{i}.')]
    return [(prefix[:-1], x)]


def tsv(rep):
    def cell(v):
        if v is None: return 'null'
        if isinstance(v, bool): return 'true' if v else 'false'
        return repr(v) if isinstance(v, float) else str(v)
    return '\n'.join(['key\tvalue', *(f'{k}\t{cell(v)}' for k, v in flatten(rep))]) + '\n'


def write(rep, out, stem):
    out = Path(out)
    with (out/f'{stem}.json').open('x') as f: json.dump(rep, f, allow_nan=False, indent=1)
    with (out/f'{stem}.tsv').open('x') as f: f.write(tsv(rep))
    return out/f'{stem}.json', out/f'{stem}.tsv'


# ---------------------------------------------------------------- training hooks (anneal.py calls these)

def ascent(params, grads, radius, norm='global'):
    """Ascent step e: SAM 'global' (||e|| = radius), ASAM 'element' (||e/(|w|+ETA)|| = radius) or AWP 'tensor'
    (||e_T|| = radius*||w_T||)."""
    if norm == 'global':
        n = torch.sqrt(sum(g.square().sum() for g in grads)); return [radius*g/n.clamp_min(TINY) for g in grads]
    if norm == 'element':
        t = [p.detach().abs() + ETA for p in params]; n = torch.sqrt(sum((a*g).square().sum() for a, g in zip(t, grads)))
        return [radius*a*a*g/n.clamp_min(TINY) for a, g in zip(t, grads)]
    if norm == 'tensor':
        return [radius*p.detach().norm()*g/g.norm().clamp_min(TINY) for p, g in zip(params, grads)]
    raise ValueError('unknown norm '+norm)


def sharpness_grad(params, loss_fn, radius, norm='global'):
    """One SAM/ASAM/AWP gradient: p.grad <- gradient of loss_fn() at w + ascent(w); weights restored bit-exactly.
    loss_fn() rebuilds its graph from the parameters on every call; the caller then runs optimizer.step()."""
    ps = [p for p in params if p.requires_grad]; saved = [p.detach().clone() for p in ps]
    for p in ps: p.grad = None
    loss = loss_fn()
    grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(torch.autograd.grad(loss, ps, allow_unused=True), ps)]
    try:
        with torch.no_grad():
            for p, e in zip(ps, ascent(ps, grads, radius, norm)): p.add_(e)
        adv = loss_fn(); adv.backward()
    finally:
        with torch.no_grad():
            for p, v in zip(ps, saved): p.copy_(v)
    return dict(loss=float(loss.detach()), adv_loss=float(adv.detach()))


class LatentAdversary:
    """Latent adversarial training at a module's input (the residual stream at block entry). attack(loss_fn) gives
    call i of the module inside loss_fn its own delta_i, ||delta_i[token]|| <= radius*||z[token]||, by `steps` of
    normalized PGD ascent. Afterwards the deltas are fixed constants reused by call position (cyclically) until the
    context exits and the hook is removed. radius 0 = no-op."""
    def __init__(self, module, radius, *, steps=1, gen=None):
        self.module, self.radius, self.steps, self.gen = module, radius, steps, gen
        self.deltas, self.bounds, self.calls, self.attacking = [], [], 0, False

    def __enter__(self):
        self.handle = self.module.register_forward_pre_hook(self._hook); return self

    def __exit__(self, *exc):
        self.handle.remove()

    def _hook(self, _, args):
        if not self.radius or not (self.deltas or self.attacking): return None
        z = args[0]; i = self.calls; self.calls += 1
        if self.attacking and i == len(self.deltas):
            bound = self.radius*z.detach().norm(dim=-1, keepdim=True); d = torch.zeros_like(z)
            if self.gen is not None:
                d = torch.randn(z.shape, generator=self.gen, dtype=z.dtype).to(z.device)
                d = d*(.5*bound/d.norm(dim=-1, keepdim=True).clamp_min(TINY))
            self.deltas.append(d.requires_grad_(True)); self.bounds.append(bound)
        return (z + self.deltas[i % len(self.deltas)], *args[1:])

    def attack(self, loss_fn):
        if not self.radius: return
        self.attacking = True
        try:
            for _ in range(self.steps):
                self.calls = 0
                for d in self.deltas: d.requires_grad_(True)
                gs = torch.autograd.grad(loss_fn(), self.deltas, allow_unused=True)
                with torch.no_grad():
                    for d, g, b in zip(self.deltas, gs, self.bounds):
                        if g is None: continue
                        d.add_((2.5/self.steps)*b*g/g.norm(dim=-1, keepdim=True).clamp_min(TINY))
                        d.mul_((b/d.norm(dim=-1, keepdim=True).clamp_min(TINY)).clamp(max=1.))
        finally:
            self.attacking = False; self.calls = 0
            for d in self.deltas: d.requires_grad_(False)


def latent_delta(loss_fn, shape, radius, *, steps=1, gen=None, dtype=torch.float32, device=None):
    """Adversarial relative entry noise for anneal's disturb(z, e) = z + e*rms(z): per token ||e|| <= radius*sqrt(D),
    i.e. ||e*rms(z)|| <= radius*||z||. Normalized PGD ascent on loss_fn(e); returns e detached."""
    bound = radius*math.sqrt(shape[-1]); e = torch.zeros(shape, dtype=dtype, device=device)
    if not radius: return e
    if gen is not None:
        e = torch.randn(shape, generator=gen, dtype=dtype).to(device)
        e = e*(.5*bound/e.norm(dim=-1, keepdim=True).clamp_min(TINY))
    for _ in range(steps):
        e = e.detach().requires_grad_(True); g, = torch.autograd.grad(loss_fn(e), e)
        with torch.no_grad():
            e = e + (2.5/steps)*bound*g/g.norm(dim=-1, keepdim=True).clamp_min(TINY)
            e = e*(bound/e.norm(dim=-1, keepdim=True).clamp_min(TINY)).clamp(max=1.)
    return e.detach()
