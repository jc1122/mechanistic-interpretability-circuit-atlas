"""Basin of the certified reader/2 exports (opus-lfc1b-basin-v1). CPU only; measurements, no training.

Needles are exact function-preserving symmetries of a reader/2 ReaderBlock (rules/contract.py, copy/tables):
- curved: per-head Q/K gauge (amplitude*c, key/c); per-lane V/O gauge (value*d, out.gain/d); rotations of
  the token chips (every E/P replica + tokread), of the position chips (all three nibbles of every replica
  + posread) and of the output word (W2 rows + every U replica block; needs a uniform norm weight there).
- flat (a linear null space, so every chord stays exact): zero-sum E/P replica redistribution, fill of the
  unread E/P lanes and of the norm weight on h's zero pad, one common shift of every U row.
- discrete: the GELU order (outids buffer, hinge gain/bias, W2 columns). Replica permutations are no-ops on
  the export (its replicas are identical); heads have fixed roles in pack(), so permuting heads is not a
  weight symmetry of reader/2.
U redistribution, U pad fill and U-column/norm scaling also preserve the function but change the row
distances quant.Planes uses for the readout margin, so they are left out.
Alignment undoes the discrete part blind (sort by the outids wiring); linear chords then test the rest.
Radii: per-tensor-RMS Gaussian directions (quant.gaussian_brackets seeds and draws) above the 1e-5 floor,
and a worst case: margin descent with a surrogate clip gradient, checked on the true model (upper bound).

v2 (opus-lfc1b-basin-v2) adds, all opt-in (v1 calls and defaults are unchanged):
- reader/3 (contract-v3 copy.v3, tables.peak.v3, isa.peak.public.v3) and code-domain (countsort.cd1,
  dyck.cd1) needles. reader/3 is all gains: Q/K and V/O gauges, and positive rescales that its pilot ratios
  divide out (position-nibble and entry-replica gains, readout-gain scale, level-writer gain), plus the GELU
  order (outids + writer columns; ISA pairs its GELU halves by index, so it has none). Code domain: rotation
  of the D output lanes (W2 rows, U columns), Q/K gauge, per-head V and O scales (pilot-relative), GELU
  order, one common U row shift (flat).
- unaligned chords (Git Re-Basin's naive interpolation): the GELU wiring buffers are one-hot routing
  matrices and are interpolated with the weights; aligned chords undo the order first.
- radius metrics: 'rms' (v1), 'abs' (sigma on every scalar, so all-zero tensors move too) and 'wrel'
  (sigma*(|w|+ETA), ASAM's scale-invariant ball); every draw also reports the scale-invariant size
  si = RMS(delta/(|w|+ETA)) next to the raw ||delta||/||theta||.
- attack options: metric 'asam', only='zeros' (perturb exactly-zero entries: CodeNorm bias, unused lanes),
  transfer (also line-search the unmodified export's gradient directions), and fix variants:
- fix (a), reader/2 position read: relative best-competitor nibble decode and/or a DONE veto from one alarm
  head when any valid cell's nibble read is within m0 of its decision boundary (posfix);
- fix (b), CodeNorm bias: guard (not applied), clamp to +-beta, or snap (dead zone beta, re-derived as 0
  each pass) (biasfix).
"""
from contextlib import contextmanager
from copy import deepcopy
import math
import time

import torch
from torch.nn import functional as F

from lfc import gate
from lfc.model import routed
from . import corrupt, quant as Q, recovery as R

CURVED = ('token', 'pos', 'word', 'qk', 'vo')
KINDS = (*CURVED, 'gelu', 'flat')
LADDER = (1/16, 1/8, 1/4, 1/2, 1.)
ALPHAS = tuple(i/10 for i in range(11))
SOFT = .5     # surrogate clip window, in units of the clip range (attack backward only)
TAU = .05     # soft-min temperature over the scored margins, nats
LS = math.log(R.SINGLETON_MASS)
KINDS3 = ('qk', 'vo', 'pos', 'embed', 'readout', 'writer', 'gelu')   # reader/3 needles
KINDSCD = ('word', 'qk', 'vo', 'gelu', 'flat')                      # code-domain needles
CD = {'countsort': ('count', 'sort'), 'dyck': ('dyck',)}            # code-domain export -> G1 skills
ETA = .01     # ASAM's T_w = |w| + ETA (Kwon et al. 2021)


def log(*a):
    print(*a, flush=True)


def chart(m):
    b = m.blocks[0]
    if 'ReaderBlock' not in {k.__name__ for k in type(b).__mro__} or getattr(b, 'v3', False) or b.skill == 'isa':
        raise ValueError('reader/2 copy or tables block expected')
    return dict(D=b.D, H=b.H, V=b.V, te=b.te, n=b.te+b.pe, reps=b.reps, ow=b.ow, ur=b.D//b.ow, nout=b.nout)


def flat(m):
    return torch.cat([p.detach().double().flatten() for _, p in sorted(m.named_parameters())])


def rel(a, b):
    x = flat(a)
    return float((flat(b)-x).norm()/x.norm())


def rotation(k, t, gen):
    a = torch.randn(k, k, generator=gen, dtype=torch.float64)
    return torch.linalg.matrix_exp(t*(a-a.T))


def gauge(shape, t, gen):
    return 2.**(t*(4*torch.rand(shape, generator=gen, dtype=torch.float64)-2))


@torch.no_grad()
def needle(m, spec, seed):
    """Copy of m with each named symmetry {kind: strength t} applied. Every kind has its own generator, so
    one seed gives one direction per kind for any t (rotation exp(tA), gauge 2**(t*u), flat magnitude t)."""
    c = chart(m); out = deepcopy(m); b = out.blocks[0]; e = out.ends
    n, te, reps, ow, ur, H = c['n'], c['te'], c['reps'], c['ow'], c['ur'], c['H']
    E, P, U = (x.weight.double() for x in (e.embed, e.pos, e.readout))
    tok, pr, W2 = b.tokread.double(), b.posread.double(), b.mlp[2].weight.double()
    amp, key, val, gain = b.q.amplitude.double(), b.kv.key.double(), b.kv.value.double(), b.out.gain.double()

    def chips(X, lo, hi, rot):
        for r in range(reps):
            X[:, r*n+lo:r*n+hi] = X[:, r*n+lo:r*n+hi]@rot

    for i, kind in enumerate(KINDS):
        t = spec.get(kind)
        if t is None: continue
        gen = torch.Generator().manual_seed(1000*seed+i)
        if kind == 'token':
            rot = rotation(te, t, gen); tok = tok@rot
            for X in (E, P): chips(X, 0, te, rot)
        elif kind == 'pos':
            rot = rotation(16, t, gen); pr = pr@rot
            for X in (E, P):
                for k in range(3): chips(X, te+16*k, te+16*k+16, rot)
        elif kind == 'word':
            w, bias = e.norm.weight[:ur*ow], e.norm.bias[:ur*ow]
            if not (bool((w == w[0]).all()) and not bool(bias.any())):
                raise ValueError('output-word rotation needs a uniform norm weight and zero bias on the word lanes')
            rot = rotation(ow, t, gen); W2 = rot@W2
            for r in range(ur): U[:, r*ow:(r+1)*ow] = U[:, r*ow:(r+1)*ow]@rot.T
        elif kind == 'qk':
            g = gauge((H, 1), t, gen); amp, key = amp*g, key/g
        elif kind == 'vo':
            if c['D'] != 16*H: raise ValueError('V/O gauge needs D == 16 H')
            g = gauge((H, 16), t, gen); val, gain = val*g, gain/g.flatten()
        elif kind == 'gelu':
            pi = torch.randperm(c['nout'], generator=gen)
            b.outids.copy_(b.outids[pi].clone()); W2 = W2[:, pi]
            for p in (b.mlp[0].gain, b.mlp[0].bias): p.copy_(p[pi].clone())
        elif kind == 'flat':
            for X in (E, P):
                s = float(X[:, :reps*n].pow(2).mean().sqrt())
                d = torch.randn(X.shape[0], reps, n, generator=gen, dtype=torch.float64)*t*s
                X[:, :reps*n] += (d-d.mean(1, keepdim=True)).flatten(1)
                X[:, reps*n:] = torch.randn(X[:, reps*n:].shape, generator=gen, dtype=torch.float64)*t*s
            if ur*ow < c['D']:
                e.norm.weight[ur*ow:] += t*torch.randn(c['D']-ur*ow, generator=gen).to(e.norm.weight.dtype)
            U += t*float(U.pow(2).mean().sqrt())*torch.randn(1, c['D'], generator=gen, dtype=torch.float64)
    for dst, src in ((e.embed.weight, E), (e.pos.weight, P), (e.readout.weight, U), (b.tokread, tok), (b.posread, pr),
                     (b.mlp[2].weight, W2), (b.q.amplitude, amp), (b.kv.key, key), (b.kv.value, val), (b.out.gain, gain)):
        dst.copy_(src.to(dst.dtype))
    return out


@torch.no_grad()
def align(ref, m):
    """Blind undo of the discrete part: put m's GELUs in ref's order, matched on the outids wiring buffer."""
    b, r = m.blocks[0], ref.blocks[0]
    at = {int(x): i for i, x in enumerate(b.outids)}
    pi = torch.tensor([at[int(x)] for x in r.outids])
    out = deepcopy(m); o = out.blocks[0]
    o.outids.copy_(b.outids[pi]); o.mlp[2].weight.copy_(b.mlp[2].weight[:, pi])
    for dst, src in ((o.mlp[0].gain, b.mlp[0].gain), (o.mlp[0].bias, b.mlp[0].bias)): dst.copy_(src[pi])
    return out


@torch.no_grad()
def lerp(a, b, alpha):
    if alpha == 0: return a
    if alpha == 1: return b
    for (k, x), (_, y) in zip(a.named_buffers(), b.named_buffers(), strict=True):
        if not torch.equal(x, y): raise ValueError('align the needles first: buffer '+k)
    out = deepcopy(a); rhs = dict(b.named_parameters())
    for k, v in out.named_parameters(): v.lerp_(rhs[k], alpha)
    return out


# ---- v2: architectures, decks, needles ----

def arch(m):
    b = m.blocks[0]
    if hasattr(b, 'unbus'): return 'cd'
    if hasattr(b, 'transport'): return 'r3' if getattr(b, 'v3', False) else 'r2'
    raise ValueError('unsupported block '+type(b).__name__)


def deck_for(skill):
    """The proof deck the export was certified on: contract-v1 qdeck (copy/tables/isa) or codedomain-v1's."""
    import panels
    if skill not in CD: return panels.qdeck(skill)
    bars = Q.gate2.pinned_json(Q.gate2.default_bars(), Q.gate2.BARS_SHA)
    picked = [c for p in ('stage1', 'stage1-long') for c in Q.cases(p, 4, 'diagnostic', 4, bars) if c.name.split('/')[0] in CD[skill]]
    return lambda: iter(picked)


def g1_for(m, skill, rows, path, routes=None):
    """G1 v4 (contract-v1 panels.g1); a code-domain export reads its own skills on the stock parser branch."""
    import panels
    opt = dict(rows=rows, **({'routes': routes} if routes else {}))
    with torch.inference_mode():   # the ISA root uses its lowered C graph only without autograd
        if skill in CD: return panels.g1(m, 'copy', dict(opt, select=CD[skill]), None, path)
        return panels.g1(m, skill, opt, None, path)


def curved(m):
    a = arch(m)
    return CURVED if a == 'r2' else KINDS3[:-1] if a == 'r3' else ('word', 'qk', 'vo')


def default_kinds(m):
    """Full-needle kinds: every exact symmetry except the null-space fill; ISA has no GELU permutation."""
    a = arch(m)
    if a == 'r3' and m.blocks[0].skill == 'isa': return curved(m)
    return (*curved(m), 'gelu')


def setp(dst, src):
    dst.copy_(src.to(dst.dtype))


@torch.no_grad()
def needle3(m, spec, seed):
    """reader/3 symmetries {kind: t}; positive factors 2**(t*U(-2,2)) stay above every pilot clamp (.125)."""
    out = deepcopy(m); b = out.blocks[0]; e = out.ends
    for i, kind in enumerate(KINDS3):
        t = spec.get(kind)
        if t is None: continue
        gen = torch.Generator().manual_seed(1000*seed+i)
        if kind == 'qk':
            g = gauge((b.H, 1), t, gen); setp(b.q.amplitude, b.q.amplitude.double()*g); setp(b.kv.key, b.kv.key.double()/g)
        elif kind == 'vo':
            if b.D != 16*b.H: raise ValueError('V/O gauge needs D == 16 H')
            g = gauge((b.H, 16), t, gen); setp(b.kv.value, b.kv.value.double()*g); setp(b.out.gain, b.out.gain.double()/g.flatten())
        elif kind in ('pos', 'embed', 'readout', 'writer'):
            p = {'pos': e.pos.gain, 'embed': e.embed.gain, 'readout': e.readout.gain, 'writer': b.mlp[2].gain}[kind]
            setp(p, p.double()*gauge(p.shape if kind in ('pos', 'embed') else (), t, gen))
        elif kind == 'gelu':
            if b.skill == 'isa': raise ValueError('ISA pairs its GELU halves by index: no permutation symmetry')
            pi = torch.randperm(b.nout, generator=gen)
            b.outids.copy_(b.outids[pi].clone()); b.mlp[2].columns.copy_(b.mlp[2].columns[pi].clone())
            for p in (b.mlp[0].gain, b.mlp[0].bias): p.copy_(p[pi].clone())
    return out


@torch.no_grad()
def needle_cd(m, spec, seed):
    """Code-domain symmetries {kind: t}. V and O scale per head independently: unbus divides by the pilot."""
    out = deepcopy(m); b = out.blocks[0]; e = out.ends
    U, W2 = e.readout.weight.double(), b.mlp[2].weight.double()
    for i, kind in enumerate(KINDSCD):
        t = spec.get(kind)
        if t is None: continue
        gen = torch.Generator().manual_seed(1000*seed+i)
        if kind == 'word':
            w, bias = e.norm.weight, e.norm.bias
            if not (bool((w == w[0]).all()) and not bool(bias.any())):
                raise ValueError('output rotation needs a uniform norm weight and zero bias')
            rot = rotation(b.D, t, gen); W2 = rot@W2; U = U@rot.T
        elif kind == 'qk':
            g = gauge((b.H, 1), t, gen); setp(b.q.amplitude, b.q.amplitude.double()*g); setp(b.kv.key, b.kv.key.double()/g)
        elif kind == 'vo':
            setp(b.kv.value, b.kv.value.double()*gauge((b.H, 1), t, gen)); setp(b.out.gain, b.out.gain.double()*gauge((b.H, 1), t, gen))
        elif kind == 'gelu':
            pi = torch.randperm(len(b.outids), generator=gen)
            b.outids.copy_(b.outids[pi].clone()); W2 = W2[:, pi]
            for p in (b.mlp[0].gain, b.mlp[0].bias): p.copy_(p[pi].clone())
        elif kind == 'flat':
            U = U+t*float(U.pow(2).mean().sqrt())*torch.randn(1, b.D, generator=gen, dtype=torch.float64)
    setp(e.readout.weight, U); setp(b.mlp[2].weight, W2)
    return out


def needle_any(m, spec, seed):
    a = arch(m)
    return needle(m, spec, seed) if a == 'r2' else needle3(m, spec, seed) if a == 'r3' else needle_cd(m, spec, seed)


def order(ref, m):
    """pi with m.outids[pi] == ref.outids (the GELU order, matched blind on the wiring buffer)."""
    at = {int(x): i for i, x in enumerate(m.blocks[0].outids)}
    if len(at) != len(m.blocks[0].outids): raise ValueError('outids not unique')
    return torch.tensor([at[int(x)] for x in ref.blocks[0].outids])


@torch.no_grad()
def align_any(ref, m):
    a = arch(m)
    if a == 'r2': return align(ref, m)
    if torch.equal(ref.blocks[0].outids, m.blocks[0].outids): return m
    pi = order(ref, m); b = m.blocks[0]; out = deepcopy(m); o = out.blocks[0]
    o.outids.copy_(b.outids[pi])
    for dst, src in ((o.mlp[0].gain, b.mlp[0].gain), (o.mlp[0].bias, b.mlp[0].bias)): dst.copy_(src[pi])
    if a == 'r3': o.mlp[2].columns.copy_(b.mlp[2].columns[pi])
    else: o.mlp[2].weight.copy_(b.mlp[2].weight[:, pi])
    return out


@torch.no_grad()
def soft_lerp(a, b, alpha):
    """Unaligned chord: the weights and the GELU wiring buffers, read as one-hot routing matrices, are
    interpolated together (u = (1-alpha) R_a p + alpha R_b p; reader/3 writer y = (1-alpha) C_a v + alpha C_b v).
    alpha = 1 computes b's function exactly."""
    pi = order(b, a)   # b.outids == a.outids[pi], so b's GELU inputs are a's inputs permuted by pi
    out = deepcopy(a); rhs = dict(b.named_parameters())
    for k, v in out.named_parameters(): v.lerp_(rhs[k], alpha)
    o = out.blocks[0]
    o.mlp[0].register_forward_pre_hook(lambda mod, args: ((1-alpha)*args[0]+alpha*args[0][..., pi], *args[1:]))
    if arch(a) == 'r3':
        sigma = torch.argsort(pi)   # writer of b == writer of a on its input permuted by pi^-1
        o.mlp[2].register_forward_hook(lambda mod, args, y: (1-alpha)*y+alpha*type(mod).forward(mod, args[0][..., sigma]))
    return out


def si(a, b):
    """ASAM's scale-invariant size of b - a: RMS over all scalars of (b - a)/(|a| + ETA)."""
    pb = dict(b.named_parameters()); tot = n = 0
    for k, v in a.named_parameters():
        tot += float(((pb[k].double()-v.double())/(v.double().abs()+ETA)).pow(2).sum()); n += v.numel()
    return math.sqrt(tot/n)


# ---- v2: fix (a), the reader/2 position read; fix (b), the CodeNorm bias ----

_POSFIX = {}


def _posfix_class(base):
    if base in _POSFIX: return _POSFIX[base]
    from lfc.stage1b.rules.contract import bit, clip

    class PosFix(base):
        """reader/2 with an opt-in position read. rel: each nibble decodes against its best competitor
        (clip(1 + G*(c - best)), exact while the gap >= 1/G) behind a presence gate (best >= .25; PAD has
        no code), instead of the absolute correlation bit (exact only while matched >= .625, rivals <= .375).
        gate: one more head whose key is every valid cell's low-margin flag (1 once a nibble read is within
        m0 of its decision boundary); its vote vetoes DONE. The flag uses the read actually in use."""
        def transport(self, x):
            n = self.te+self.pe; xx = x[..., :n*self.reps].unflatten(-1, (self.reps, n)).mean(-2)
            c = (xx[..., self.te:].unflatten(-1, (3, 16))@self.posread.T)/16
            top = c.topk(2, -1).values; best, second = top[..., 0], top[..., 1]
            if self.rel:
                dec = clip(1+self.G*(c-best[..., None]))*clip(8*best-1)[..., None]
                mu = torch.minimum(best-second-1/self.G, best-.25)
            else:
                dec = bit(c); mu = torch.minimum(best-.625, .375-second)
            self._low = clip(1-mu.amin(-1)/self.m0)
            pids = torch.arange(4*self.seg, device=x.device)
            a = clip(dec[..., 0, pids & 15]+dec[..., 1, (pids >> 4) & 15]+dec[..., 2, pids >> 8]-2.)
            corr = xx[..., :self.te]@self.tokread.T/self.te
            return clip(1+8*(corr-corr.amax(-1, True))), a.unflatten(-1, (4, self.seg))

        def forward(self, x, valid, rows, cols, rope):
            self._seqs = rows.unique_consecutive()
            return super().forward(x, valid, rows, cols, rope)

        def pack(self, key, value, extra, bos):
            if self.gate:
                low = self._low[self._seqs]; extra = [*extra, (low, torch.ones_like(low)[..., None])]
            return super().pack(key, value, extra, bos)

        def unpack(self, y):
            b, k, ix, own = super().unpack(y)
            if self.gate: self._alarm = clip(8*b[:, -1, 0]-.5)
            return b, k, ix, own

        def emit(self, p, k, active, ready):
            return super().emit(p, k, active, ready*(1-self._alarm) if self.gate else ready)

    _POSFIX[base] = PosFix
    return PosFix


@torch.no_grad()
def posfix(m, rel=False, gate=False, m0=.25, G=8.):
    """Fix (a) as a NEW export (opt-in; never the certified file). gate adds one head (+16 lanes, D=16H kept);
    E/P/U, the norm and all other weights are copied, the new lanes are zero, the entry replicas unchanged."""
    from dataclasses import replace
    from lfc.model import LFC
    old = m.blocks[0]
    if arch(m) != 'r2' or old.skill == 'isa': raise ValueError('fix (a) targets the reader/2 copy/tables position read')
    if gate:
        c = m.config; D, H = c.width, c.heads
        out = LFC(replace(c, width=D+16, heads=H+1)).eval().requires_grad_(False)
        out.temperature = m.temperature; out.train_streams = list(m.train_streams)
        b, e, oe = out.blocks[0], out.ends, m.ends
        for dst, src in ((e.embed.weight, oe.embed.weight), (e.pos.weight, oe.pos.weight), (e.readout.weight, oe.readout.weight)):
            dst.zero_(); dst[:, :D] = src
        e.norm.weight.fill_(1.); e.norm.weight[:D] = oe.norm.weight; e.norm.bias.zero_(); e.norm.bias[:D] = oe.norm.bias
        for name in ('tokread', 'posread'): getattr(b, name).copy_(getattr(old, name))
        for dst, src in ((b.mlp[0].gain, old.mlp[0].gain), (b.mlp[0].bias, old.mlp[0].bias), (b.mlp[2].weight, old.mlp[2].weight)): dst.copy_(src)
        b.q.amplitude[:H] = old.q.amplitude; b.kv.key[:H] = old.kv.key; b.kv.value[:H] = old.kv.value; b.out.gain[:D] = old.out.gain
        b.reps = old.reps
        if dict(m.named_parameters()).keys() != dict(out.named_parameters()).keys(): raise ValueError('parameter set changed')
        nb = dict(b.named_buffers())
        if not all(torch.equal(nb[k], v) for k, v in old.named_buffers()): raise ValueError('wiring buffers changed')
    else:
        out = deepcopy(m); b = out.blocks[0]
    b.__class__ = _posfix_class(type(old)); b.rel, b.gate, b.m0, b.G = rel, gate, m0, G
    return out


_BIASFIX = {}


def _biasfix_class(base):
    if base in _BIASFIX: return _BIASFIX[base]

    class BiasFix(base):
        """CodeNorm with its bias guarded (not applied), clamped to +-beta, or snapped (dead zone beta:
        re-derived as 0 each pass while |b| <= beta)."""
        def forward(self, x):
            b = self.bias
            b = (b*0 if self.mode == 'guard' else b.clamp(-self.beta, self.beta) if self.mode == 'clamp'
                 else b.sign()*(b.abs()-self.beta).clamp_min(0))
            return F.normalize(x, dim=-1)*self.weight+b

    _BIASFIX[base] = BiasFix
    return BiasFix


def biasfix(m, mode, beta=.01):
    if mode not in ('guard', 'clamp', 'snap'): raise ValueError(mode)
    out = deepcopy(m); n = out.ends.norm
    if type(n).__name__ != 'CodeNorm': raise ValueError('no CodeNorm bias on this export')
    n.__class__ = _biasfix_class(type(n)); n.mode, n.beta = mode, beta
    return out


def prep(m, opt):
    """opt variant: {pos: 'rel', gate: bool, m0, G} (fix a) and/or {bias: guard|clamp|snap, beta} (fix b)."""
    v = opt.get('variant')
    if not v: return m
    if v.get('pos') or v.get('gate'):
        m = posfix(m, rel=v.get('pos') == 'rel', gate=bool(v.get('gate')), m0=v.get('m0', .25), G=v.get('G', 8.))
    if v.get('bias'): m = biasfix(m, v['bias'], v.get('beta', .01))
    return m


def g1sum(g):
    """G1 totals over route x bin; `failed` names each inexact bin (route/skill/split/bin: exact rows per read)."""
    named = {f'{sd}/{k}': c for sd, rr in g['bins'].items() for k, c in rr.items()}; bins = list(named.values())
    full = sum(c['normal'] == [c['n']]*len(c['normal']) for c in bins)
    return dict(exact=full == len(bins), bins=len(bins), exact_bins=full, rows=sum(c['n'] for c in bins),
                wrong_reads=sum(len(c['normal'])*c['n']-sum(c['normal']) for c in bins),
                bypass_hits=sum(sum(c['skip']) for c in bins),
                failed={k: c['normal'] for k, c in named.items() if c['normal'] != [c['n']]*len(c['normal'])})


def evaluate(m, deck):
    """v2: quant.evaluate(early=True) on the proof deck. A non-finite log probability or margin (the perturbed
    forward overflows) is a failure of that point, not a crash."""
    try: return Q.evaluate(m, deck, early=True)
    except FloatingPointError as e: return dict(exact=False, first_failure=dict(nonfinite=str(e)))


def point(m, skill, deck, path, g1rows=0, g1routes=None):
    """Proof-deck exactness and margins (quant.evaluate, own plan), optionally G1 v4 at g1rows rows/bin (g1routes: all)."""
    st = time.monotonic(); r = Q.evaluate(m, deck, baseline=True)
    row = dict(exact=bool(r['exact']), readout=r['min_readout_margin'], margin=r['min_margin'], reader=r['worst']['reader'],
               **{k: int(r.get(k, 0)) for k in ('bad', 'status_bad', 'answer_bad', 'violations', 'unstable_done', 'false_done')})
    if g1rows: row['g1'] = g1sum(g1_for(m, skill, g1rows, path, g1routes))
    row['seconds'] = round(time.monotonic()-st, 1)
    return row


@torch.no_grad()
def drift(a, b, deck):
    """Largest probability difference between two nets over the first deck case's free rollout."""
    case = next(iter(deck())); x, k, _ = gate.tensors(case.b, a.config, 'cpu'); wa, wb = R.Wire(a, x, k), R.Wire(b, x, k)
    za, zb, worst = wa.x0, wb.x0, 0.
    for rt in wa.routes(case.hold, 1):
        za, la = wa.tick(za, rt); zb, lb = wb.tick(zb, rt)
        worst = max(worst, float((la.exp()-lb.exp())[:, wa.wr[0]].abs().max()))
    return worst


def ladder(m, skill, deck, path, kinds, ts, seed, g1rows=0):
    rows = []
    for kind in kinds:
        for t in ts:
            far = needle_any(m, {kind: t}, seed); sep = rel(m, far)
            for a in ALPHAS[1:]:
                row = dict(family='ladder', kind=kind, t=t, alpha=a, sep=sep, **point(lerp(m, far, a), skill, deck, path, g1rows))
                rows.append(row); log('POINT', row)
    return rows


# ---- actions (worker: basin2.<action>(m, skill, opt, out, path)) ----

def inspect(m, skill, opt, out, path):
    """Export layout, per-symmetry exactness/drift at t=1, alignment recovery and timings."""
    import panels
    if arch(m) != 'r2' or opt.get('variant'): return inspect_any(m, skill, opt, out, path)
    c = chart(m); b = m.blocks[0]; e = m.ends; n, te, reps, ow, ur, V = c['n'], c['te'], c['reps'], c['ow'], c['ur'], c['V']
    E, P, U = e.embed.weight, e.pos.weight, e.readout.weight
    words = b.writer_words(); deck = panels.qdeck(skill)
    lay = dict(
        embed_token_chips=bool(torch.equal(E[:, :n*reps].reshape(V, reps, n)[..., :te], b.tokread[:, None].expand(V, reps, te))),
        embed_other_zero=not bool(E[:, :n*reps].reshape(V, reps, n)[..., te:].any() or E[:, n*reps:].any()),
        pos_chips=bool(torch.equal(P[:, :n*reps].reshape(-1, reps, n)[..., te:], b.position_words(P.shape[0]).float()[:, None].expand(-1, reps, n-te))),
        pos_other_zero=not bool(P[:, :n*reps].reshape(-1, reps, n)[..., :te].any() or P[:, n*reps:].any()),
        readout_words=float((U-16*b.expand(words)/math.sqrt(ur*ow)).abs().max()),
        w2_words=float((b.mlp[2].weight-words[b.outids].T).abs().max()),
        unread_entry_lanes=c['D']-n*reps, h_pad_lanes=c['D']-ur*ow)
    params = {k: dict(shape=list(p.shape), norm=float(p.double().norm()), min=float(p.min()), max=float(p.max()),
                      distinct=int(p.unique().numel())) for k, p in m.named_parameters()}
    buffers = {k: list(v.shape) for k, v in m.named_buffers()}
    t0 = time.monotonic(); clean = point(m, skill, deck, path); clean['seconds_full'] = clean.pop('seconds')
    t0 = time.monotonic(); early = Q.evaluate(m, deck, early=True); t_early = time.monotonic()-t0
    sym = {}
    for kind in KINDS:
        nd = needle(m, {kind: 1.}, 7)
        sym[kind] = dict(sep=rel(m, nd), drift=drift(m, nd, deck), **point(nd, skill, deck, path)); log('SYM', kind, sym[kind])
    spec = {k: 1. for k in CURVED}
    plain, perm = needle(m, spec, 11), needle(m, {**spec, 'gelu': 1.}, 11)
    back = align(m, perm)
    recovered = torch.equal(flat(back), flat(plain)) and all(
        torch.equal(x, y) for (_, x), (_, y) in zip(back.named_buffers(), m.named_buffers()))
    full = dict(sep=rel(m, back), perm_sep=rel(m, perm), aligned_recovers_permutation=recovered, drift=drift(m, back, deck),
                **point(back, skill, deck, path))
    t0 = time.monotonic(); g = panels.g1(m, skill, dict(rows=4, routes=(1,)), None, path); t_g1 = time.monotonic()-t0
    t0 = time.monotonic(); sc = Scorer(m, deck); grad, mmin, smin = sc.grad(m); t_grad = time.monotonic()-t0
    return dict(chart=c, layout=lay, params=params, buffers=buffers, theta_norm=float(flat(m).norm()), clean=clean,
                early_exact=bool(early['exact']), seconds=dict(early=round(t_early, 1), g1_rows4_route1=round(t_g1, 1), grad=round(t_grad, 1)),
                g1_rows4_route1=g1sum(g), symmetries=sym, full_needle=full,
                attack_probe=dict(min_margin=mmin, softmin=smin, grad_norms={k: float(v.norm()) for k, v in grad.items()}))


def inventory(m):
    return {k: dict(shape=list(p.shape), numel=p.numel(), norm=float(p.double().norm()), min=float(p.min()), max=float(p.max()),
                    zeros=int((p == 0).sum()), distinct=int(p.unique().numel())) for k, p in m.named_parameters()}


def inspect_any(m, skill, opt, out, path):
    """v2 inspect for any export or fix variant: parameter inventory with exactly-zero entries, clean point,
    every needle kind at t=1 (separation, scale-invariant size, drift, exactness), the full needle and its
    blind alignment, the unaligned chord midpoint, timings. A variant also reports its drift from the export."""
    base = m; m = prep(m, opt); a = arch(m); deck = deck_for(skill)
    params = inventory(m)
    res = dict(arch=a, block=type(m.blocks[0]).__name__, D=m.config.width, H=m.config.heads, params=params,
               buffers={k: list(v.shape) for k, v in m.named_buffers()}, theta_norm=float(flat(m).norm()),
               numel=sum(p['numel'] for p in params.values()), zeros=sum(p['zeros'] for p in params.values()),
               all_zero_tensors=[k for k, p in params.items() if p['zeros'] == p['numel']])
    clean = point(m, skill, deck, path); clean['seconds_full'] = clean.pop('seconds'); res['clean'] = clean
    t0 = time.monotonic(); res['early_exact'] = bool(Q.evaluate(m, deck, early=True)['exact']); t_early = time.monotonic()-t0
    if m is not base:
        res['variant'] = dict(opt['variant'], drift=drift(base, m, deck), base_numel=sum(p.numel() for p in base.parameters()),
                              base_D=base.config.width, base_H=base.config.heads)
    kinds = KINDS if a == 'r2' else KINDS3 if a == 'r3' else KINDSCD
    sym = {}
    for kind in kinds:
        if kind == 'gelu' and 'gelu' not in default_kinds(m): continue
        nd = needle_any(m, {kind: 1.}, 7)
        sym[kind] = dict(sep=rel(m, nd), si=si(m, nd), drift=drift(m, nd, deck), **point(nd, skill, deck, path)); log('SYM', kind, sym[kind])
    res['symmetries'] = sym
    spec = {k: 1. for k in curved(m)}; plain = needle_any(m, spec, 11); full = dict(sep=rel(m, plain), si=si(m, plain))
    if 'gelu' in default_kinds(m):
        perm = needle_any(m, {**spec, 'gelu': 1.}, 11); back = align_any(m, perm)
        full.update(perm_sep=rel(m, perm), aligned_recovers_permutation=torch.equal(flat(back), flat(plain)) and all(
            torch.equal(x, y) for (_, x), (_, y) in zip(back.named_buffers(), m.named_buffers())))
        mid = point(soft_lerp(m, perm, .5), skill, deck, path); res['unaligned_mid'] = mid; log('UNALIGNED', mid)
    else: back = plain
    full.update(drift=drift(m, back, deck), **point(back, skill, deck, path)); res['full_needle'] = full; log('FULL', full)
    t0 = time.monotonic(); res['g1_rows4_route1'] = g1sum(g1_for(m, skill, 4, path, routes=(1,))); t_g1 = time.monotonic()-t0
    t0 = time.monotonic(); grad, mmin, smin = Scorer(m, deck).grad(m); t_grad = time.monotonic()-t0
    res['attack_probe'] = dict(min_margin=mmin, softmin=smin, grad_norms={k: float(v.norm()) for k, v in grad.items()})
    res['seconds'] = dict(early=round(t_early, 1), g1_rows4_route1=round(t_g1, 1), grad=round(t_grad, 1))
    return res


def paths(m, skill, opt, out, path):
    """family 'full': aligned chords between N0 and full needles (opt kinds at t=1, default all curved + GELU order);
    'unaligned': N0 -> each full needle without alignment (soft_lerp); 'ladder': N0 -> one kind at strength t;
    'flat': the null-space kinds. 11 points per chord (alpha step .1). opt variant: measure a fix (prep); chords also
    take opt alphas (subset of points) and g1_routes (G1 route seeds, default all)."""
    m = prep(m, opt); deck = deck_for(skill); fam = opt['family']; g1rows = opt.get('g1', 0)
    if fam == 'ladder': return dict(rows=ladder(m, skill, deck, path, opt.get('kinds', curved(m)), opt.get('ts', LADDER), opt.get('seed', 21), g1rows))
    if fam == 'flat': return dict(rows=ladder(m, skill, deck, path, ('flat',), opt.get('ts', (1., 4.)), opt.get('seed', 21), g1rows))
    seeds = opt.get('seeds', (11, 12, 13)); spec = {k: 1. for k in opt.get('kinds', default_kinds(m))}
    alphas, routes = tuple(opt.get('alphas', ALPHAS)), opt.get('g1_routes')
    if fam == 'unaligned':
        rows, clean = [], None
        for j, s in enumerate(seeds, 1):
            far = needle_any(m, spec, s); sep = rel(m, far); size = si(m, far)
            for a in alphas:
                if a == 0: clean = res = clean or point(m, skill, deck, path, g1rows, routes)
                else: res = point(far if a == 1 else soft_lerp(m, far, a), skill, deck, path, g1rows, routes)
                row = dict(family='unaligned', pair=f'N0-N{j}', alpha=a, sep=sep, si=size, **res); rows.append(row); log('POINT', row)
        return dict(rows=rows, seeds=list(seeds))
    nd = [m]+[align_any(m, needle_any(m, spec, s)) for s in seeds]
    pairs = opt.get('pairs') or [(i, j) for i in range(len(nd)) for j in range(i+1, len(nd))]
    rows, ends = [], {}
    for i, j in pairs:
        sep = rel(nd[i], nd[j])
        for a in alphas:
            end = i if a == 0 else j if a == 1 else None
            res = ends.get(end) or point(lerp(nd[i], nd[j], a), skill, deck, path, g1rows, routes)
            if end is not None: ends[end] = res
            row = dict(family='full', pair=f'N{i}-N{j}', alpha=a, sep=sep, **res); rows.append(row); log('POINT', row)
    return dict(rows=rows, seeds=list(seeds))


@torch.no_grad()
def noisy(m, sigma, seed, metric='rms'):
    """quant.gaussian_brackets' weight draw: per tensor, sigma times its RMS, seed_for(seed,'gaussian',name).
    The same z per tensor for metric 'abs' (sigma*z: all-zero tensors move too) and 'wrel' (sigma*(|w|+ETA)*z)."""
    out = deepcopy(m)
    for name, v in sorted(out.named_parameters()):
        gen = torch.Generator().manual_seed(corrupt.seed_for(seed, 'gaussian', name))
        if metric == 'rms': v.copy_(corrupt.gaussian(v, sigma, gen, rows=False)); continue
        z = torch.randn(v.shape, generator=gen, dtype=v.dtype, device=v.device)
        v.add_(sigma*z if metric == 'abs' else sigma*(v.abs()+ETA)*z)
    return out


def radii(m, skill, opt, out, path):
    """Random-direction weight radius: all three quant seeds exact at lo, one fails at hi (x2 grid, then two
    geometric bisections). opt needle=<seed> measures a full needle instead of the export; opt g1=<rows/bin>
    also runs G1 v4 on the three draws at lo; opt g1_gate=<rows/bin> makes a draw count as exact only if
    G1 v4 is exact too (otherwise the bracket uses the proof deck only). v2: opt metric 'rms' (default) | 'abs' |
    'wrel' (noisy), opt variant (prep), opt g1_routes (G1 route seeds, default all); every draw also reports its
    scale-invariant size si."""
    m = prep(m, opt); deck = deck_for(skill); metric = opt.get('metric', 'rms')
    base = m if opt.get('needle') is None else align_any(m, needle_any(m, {k: 1. for k in default_kinds(m)}, opt['needle']))
    trials = []

    def ok(s):
        for seed in Q.SEEDS:
            z = noisy(base, s, seed, metric); r = evaluate(z, deck)
            t = dict(sigma=s, seed=seed, rel=rel(base, z), si=si(base, z), exact=bool(r['exact']), first=r.get('first_failure'))
            if t['exact'] and opt.get('g1_gate'):
                t['g1'] = g1sum(g1_for(z, skill, opt['g1_gate'], path, opt.get('g1_routes'))); t['exact'] = t['g1']['exact']
            trials.append(t); log('TRIAL', t)
            if not t['exact']: return False
        return True
    s, lo, hi = opt.get('start', 1e-5), 0., None
    while s <= opt.get('top', 4.):
        if not ok(s): hi = s; break
        lo, s = s, 2*s
    if lo == 0. and hi is not None:
        for _ in range(12):
            s = hi/4
            if ok(s): lo = s; break
            hi = s
    for _ in range(2 if lo and hi else 0):
        mid = math.sqrt(lo*hi)
        if ok(mid): lo = mid
        else: hi = mid
    res = dict(lo=lo, hi=hi, metric=metric, needle=opt.get('needle'), sep=rel(m, base), theta_norm=float(flat(base).norm()), trials=trials)
    if opt.get('g1') and lo:
        res['g1_at_lo'] = {str(seed): g1sum(g1_for(noisy(base, lo, seed, metric), skill, opt['g1'], path, opt.get('g1_routes')))
                           for seed in Q.SEEDS}
        log('G1', res['g1_at_lo'])
    return res


# ---- worst case: margin descent with a surrogate clip gradient ----

_HT = F.hardtanh


class _Clip(torch.autograd.Function):
    """Exact hardtanh forward; a smooth window derivative backward, so plateaus near a threshold pass gradient."""
    @staticmethod
    def forward(ctx, x, lo, hi):
        ctx.save_for_backward(x); ctx.lo, ctx.hi = lo, hi
        return x.clamp(lo, hi)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors; s = SOFT*(ctx.hi-ctx.lo)
        return g*(torch.sigmoid((x-ctx.lo)/s)-torch.sigmoid((x-ctx.hi)/s)), None, None


@contextmanager
def surrogate():
    def hardtanh(x, min_val=-1., max_val=1., inplace=False):
        return _Clip.apply(x, float(min_val), float(max_val)) if x.requires_grad else _HT(x, min_val, max_val, inplace)
    F.hardtanh = hardtanh
    try: yield
    finally: F.hardtanh = _HT


def margin(lw, top, single):
    """Singleton cells keep their clean top and SINGLETON_MASS; the others stay below SINGLETON_MASS."""
    l0 = lw.gather(-1, top[..., None]).squeeze(-1)
    other = lw.masked_fill(F.one_hot(top, lw.size(-1)).bool(), -math.inf).amax(-1)
    return torch.where(single, torch.minimum(l0-other, l0-LS), LS-lw.amax(-1))


class Scorer:
    """Free rollouts of the proof deck, as recovery.Wire.tick (no noise); scored ticks t >= need+2, writable
    columns. One-tick backprop: the incoming soft state is detached, E/P/U/block all receive gradient."""
    def __init__(self, m, deck):
        self.items = []
        for case in deck():
            x, k, _ = gate.tensors(case.b, m.config, 'cpu'); w = R.Wire(m, x, k)
            self.items.append((case, w, torch.where(w.wr[0])[0], list(w.routes(case.hold, 1))))
        self.ref = [self.run(m, i) for i in range(len(self.items))]

    def run(self, m, i, weights=None):
        case, w, cols, routes = self.items[i]; probs = None; out = []; ref = getattr(self, 'ref', None)
        for t, rt in enumerate(routes, 1):
            scored = t >= case.need+2
            with torch.set_grad_enabled(weights is not None and scored):
                pos = m.ends.position(w.k); fixed = m.ends.embed(w.init_ids)+pos
                x = fixed if probs is None else torch.where(w.wr[..., None], probs@m.ends.embed.weight+pos, fixed)
                lp = m.ends.logp(routed(m.blocks, x, rt.masked_fill(~w.wr, -1), w.valid, w.rope), 1.)
                probs = lp.detach().exp()
                if not scored: continue
                lw = lp[:, cols]
                if ref is None: out.append((lw.argmax(-1), lw.amax(-1) >= LS)); continue
                mg = margin(lw, *ref[i][len(out)])
                if weights is not None: (weights[len(out)]*mg).sum().backward()
                out.append(mg.detach())
        return out

    def grad(self, m):
        """Gradient of the soft-min scored margin (sum of w_i * grad m_i, w = softmax(-m/TAU) over all cells)."""
        with torch.no_grad(): ms = [self.run(m, i) for i in range(len(self.items))]
        allm = torch.cat([x.flatten() for per in ms for x in per]); w = torch.softmax(-allm/TAU, 0)
        parts, at = [], 0
        for per in ms:
            parts.append([])
            for x in per:
                parts[-1].append(w[at:at+x.numel()].view_as(x)); at += x.numel()
        for p in m.parameters(): p.grad = None; p.requires_grad_(True)
        try:
            with surrogate():
                for i in range(len(self.items)): self.run(m, i, parts[i])
            g = {k: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for k, p in m.named_parameters()}
        finally:
            for p in m.parameters(): p.grad = None; p.requires_grad_(False)
        return g, float(allm.min()), float(-TAU*torch.logsumexp(-allm/TAU, 0))


def norm(d):
    return math.sqrt(sum(float(v.double().pow(2).sum()) for v in d.values()))


def attack(m, skill, opt, out, path):
    """Worst-case weight radius (upper bound): line searches along the clean margin gradient, globally and
    per tensor (x4 grid from opt start, three bisections), then projected descent on an L2 ball (radius
    eps*||theta||, x sqrt2 ladder from best/8). A point counts only if the true model is inexact."""
    import panels
    if arch(m) != 'r2' or any(k in opt for k in ('metric', 'only', 'transfer', 'variant')): return attack2(m, skill, opt, out, path)
    deck = panels.qdeck(skill); sc = Scorer(m, deck)
    theta = {k: p.detach().clone() for k, p in m.named_parameters()}; tn = norm(theta)
    zero = {k: torch.zeros_like(v) for k, v in theta.items()}; last = {}

    def put(d):
        with torch.no_grad():
            for k, p in m.named_parameters(): p.copy_(theta[k]+d[k])
        return m

    def exact(d):
        r = Q.evaluate(put(d), deck, early=True); last['first'] = r.get('first_failure'); return bool(r['exact'])

    def line(unit, tag):
        test = lambda e: exact({k: v*e*tn for k, v in unit.items()})
        e, lo, hi = opt.get('start', 1e-9), 0., None
        while e <= opt.get('top', 1.):
            if not test(e): hi = e; break
            lo, e = e, 4*e
        first = last.get('first') if hi else None
        for _ in range(3 if hi else 0):
            mid = math.sqrt(lo*hi) if lo else hi/4
            if test(mid): lo = mid
            else: hi, first = mid, last.get('first')
        log('LINE', tag, lo, hi); return dict(lo=lo, hi=hi, first=first)
    g0, m0, s0 = sc.grad(put(zero)); gn = norm(g0)
    res = dict(theta_norm=tn, clean_min_margin=m0, clean_softmin=s0, grad_norms={k: float(v.norm()) for k, v in g0.items()})
    res['global'] = line({k: -v/gn for k, v in g0.items()}, 'global')
    res['tensor'] = {}
    for name, gk in g0.items():
        nk = float(gk.norm())
        res['tensor'][name] = None if nk == 0 else line({k: (-gk/nk if k == name else torch.zeros_like(v)) for k, v in theta.items()}, name)
    his = [x['hi'] for x in (res['global'], *res['tensor'].values()) if x and x['hi']]
    best = min(his) if his else opt.get('top', 1.)
    e, d, trail = best/8, dict(zero), []
    while e <= best*1.01:
        r = e*tn
        for it in range(opt.get('iters', 6)):
            g, mn, sm = sc.grad(put(d)); n_ = norm(g)
            if n_ == 0: break
            d = {k: d[k]-(r/3)*g[k]/n_ for k in d}; dn = norm(d)
            if dn > r: d = {k: v*(r/dn) for k, v in d.items()}
            ok = exact(d); trail.append(dict(eps=e, it=it, min_margin=mn, softmin=sm, rel=norm(d)/tn, exact=ok)); log('PGD', trail[-1])
            if not ok:
                res['pgd'] = dict(eps=norm(d)/tn, first=last.get('first'), share={k: float(v.double().pow(2).sum())/norm(d)**2 for k, v in d.items()}, trail=trail)
                put(zero); return res
        e *= math.sqrt(2); d = {k: v*math.sqrt(2) for k, v in d.items()}
    res['pgd'] = dict(eps=None, trail=trail); put(zero)
    return res


def attack2(m, skill, opt, out, path):
    """v2 worst case, attack() generalized to any export or fix variant. opt metric 'raw' (L2 ball eps*||theta||, as
    v1) | 'asam' (ball in the scale-invariant size si = RMS(delta/T), T = |theta|+ETA; steepest direction -T^2 g,
    Kwon et al. 2021); only='zeros' (move only the entries that are exactly zero: CodeNorm bias, unused lanes);
    transfer (also line-search the unmodified export's gradient where the variant's own gradient is zero, as in a
    dead zone); variant (prep); tensors (per-tensor lines on these names only); random=n (n seeded Gaussian lines in
    each tensor whose gradient is exactly zero; not used to start the descent). Bracket ends report rel, si, l2, linf."""
    base = m; m = prep(m, opt); deck = deck_for(skill); sc = Scorer(m, deck)
    metric, only = opt.get('metric', 'raw'), opt.get('only')
    if metric not in ('raw', 'asam') or only not in (None, 'zeros'): raise ValueError((metric, only))
    theta = {k: p.detach().clone() for k, p in m.named_parameters()}; tn = norm(theta); N = sum(v.numel() for v in theta.values())
    T = {k: v.abs()+ETA for k, v in theta.items()}
    mask = {k: (v == 0).to(v.dtype) for k, v in theta.items()} if only else None
    zero = {k: torch.zeros_like(v) for k, v in theta.items()}; last = {}
    scale = 1. if metric == 'asam' else tn

    def sizes(d):
        return dict(rel=norm(d)/tn, si=math.sqrt(sum(float((v/T[k]).double().pow(2).sum()) for k, v in d.items())/N),
                    l2=norm(d), linf=max(float(v.abs().max()) for v in d.values()))

    def size(d):
        return sizes(d)['si'] if metric == 'asam' else norm(d)/tn

    def unit(g, name=None):
        """Steepest descent direction of metric size 1 (optionally one tensor), restricted to the moving entries."""
        g = {k: (v*mask[k] if mask else v) if name in (None, k) else torch.zeros_like(v) for k, v in g.items()}
        if metric == 'asam':
            n = norm({k: T[k]*v for k, v in g.items()})
            return None if n == 0 else {k: -T[k].pow(2)*v*math.sqrt(N)/n for k, v in g.items()}
        n = norm(g)
        return None if n == 0 else {k: -v/n for k, v in g.items()}

    def rnd(name, seed):
        """A seeded Gaussian direction inside one tensor (metric size 1; asam draws T*z), for tensors whose margin
        gradient is exactly zero (saturated softmax/clip plateaus give first-order descent nothing to follow)."""
        z = torch.randn(theta[name].shape, generator=torch.Generator().manual_seed(corrupt.seed_for(seed, 'random-line', name)),
                        dtype=torch.float64).to(theta[name].dtype)
        if mask: z = z*mask[name]
        d = {k: (T[k]*z if metric == 'asam' else z) if k == name else torch.zeros_like(v) for k, v in theta.items()}
        n = sizes(d)['si'] if metric == 'asam' else norm(d)
        return None if n == 0 else {k: v/n for k, v in d.items()}

    def put(d):
        with torch.no_grad():
            for k, p in m.named_parameters(): p.copy_(theta[k]+d[k])
        return m

    def exact(d):
        r = evaluate(put(d), deck); last['first'] = r.get('first_failure'); return bool(r['exact'])

    def line(u, tag):
        if u is None: return None
        at = lambda e: {k: v*e*scale for k, v in u.items()}
        e, lo, hi = opt.get('start', 1e-9), 0., None
        while e <= opt.get('top', 1.):
            if not exact(at(e)): hi = e; break
            lo, e = e, 4*e
        first = last.get('first') if hi else None
        for _ in range(3 if hi else 0):
            mid = math.sqrt(lo*hi) if lo else hi/4
            if exact(at(mid)): lo = mid
            else: hi, first = mid, last.get('first')
        log('LINE', tag, lo, hi); return dict(lo=lo, hi=hi, first=first, at_hi=sizes(at(hi)) if hi else None)
    g0, mg, sm = sc.grad(put(zero))
    res = dict(metric=metric, only=only, variant=opt.get('variant'), theta_norm=tn, numel=N,
               moving=int(sum(float(v.sum()) for v in mask.values())) if mask else N, clean_min_margin=mg, clean_softmin=sm,
               grad_norms={k: float(v.norm()) for k, v in g0.items()})
    res['global'] = line(unit(g0), 'global')
    res['tensor'] = {k: line(unit(g0, k), k) for k in g0 if k in opt.get('tensors', g0)}
    if opt.get('random'):   # n seeded random lines in each tensor that has no gradient line
        res['random'] = {f'{k}#{s}': line(rnd(k, s), f'random:{k}#{s}') for k, x in res['tensor'].items() if x is None
                         for s in range(1, opt['random']+1)}
    if opt.get('transfer'):
        gb, _, _ = Scorer(base, deck).grad(base)
        gb = {k: gb[k] if k in gb and gb[k].shape == v.shape else torch.zeros_like(v) for k, v in theta.items()}
        res['transfer'] = dict(grad_norms={k: float(v.norm()) for k, v in gb.items()}, global_=line(unit(gb), 'transfer:global'),
                               tensor={k: line(unit(gb, k), 'transfer:'+k) for k in res['tensor'] if res['tensor'][k] is None and gb[k].any()})
    his = [x['hi'] for x in (res['global'], *res['tensor'].values()) if x and x['hi']]
    if 'transfer' in res: his += [x['hi'] for x in (res['transfer']['global_'], *res['transfer']['tensor'].values()) if x and x['hi']]
    best = min(his) if his else opt.get('top', 1.)
    e, d, trail = best/8, dict(zero), []
    while e <= best*1.01:
        for it in range(opt.get('iters', 6)):
            g, mn, smn = sc.grad(put(d)); u = unit(g)
            if u is None: break
            d = {k: d[k]+(e/3)*scale*u[k] for k in d}; sz = size(d)
            if sz > e: d = {k: v*(e/sz) for k, v in d.items()}
            ok = exact(d); trail.append(dict(eps=e, it=it, min_margin=mn, softmin=smn, size=size(d), rel=norm(d)/tn, exact=ok)); log('PGD', trail[-1])
            if not ok:
                res['pgd'] = dict(eps=size(d), at=sizes(d), first=last.get('first'),
                                  share={k: float(v.double().pow(2).sum())/norm(d)**2 for k, v in d.items()}, trail=trail)
                put(zero); return res
        e *= math.sqrt(2); d = {k: v*math.sqrt(2) for k, v in d.items()}
    res['pgd'] = dict(eps=None, trail=trail); put(zero)
    return res
