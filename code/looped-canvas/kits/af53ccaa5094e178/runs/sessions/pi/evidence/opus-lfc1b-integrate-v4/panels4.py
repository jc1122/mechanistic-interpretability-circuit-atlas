"""integrate-v4 scoring on the actual switch/1 file. Stock ticks (recovery.Wire),
stock scorers, no fast engine, no caches; pure observers.

  g1     integrate-v2 blank_one on the 204 stock bins: both route seeds, 2x/4x reads, bypass
  long   stage1-long, editdist, editdist-long: 256 rows, reads 2n/4n, both seeds, bypass
  r      strict R: every corrupt.PANEL condition, 3 draws, both routes, normal + bypass, H = max(4n, n+18)
  w      wells: state, weight, uniform, other (x .1/.3/1) and held gain; 3 draws, both routes
  q      guarded quant/2 (51 grids) per frame deck, frame-observer adapter below
  radii  quant.gaussian_brackets per frame deck, plus an absolute-sigma draw on all-zero tensors
  forge  donor transplant and soft re-tag at the held state (integrate-v3 audit.transplant cases)
  par    union stock vs union fast vs the frame built alone: bitwise logp every tick, full horizon
  scope  the prompt-only scope of every row of every scored batch is the one-hot of its frame
  rad    owner 15:00 item 1, random: Gaussian weight radius in ASAM's scale-invariant ball (wrel), per frame deck
  pgd    owner 15:00 item 1, worst case: probe-v1 PGD in the per-tensor ball (rms; with its random rays) and
         basin-v2 attack2 in the ASAM ball (asam), per frame deck
  flops  owner 15:00 item 3: FLOPs of one pass per R-panel bin, x need, 2x, 4x (dense stock tick and exact Fast step)

opt fast=1 runs r/long through `Fast` (exact, asserted; see its docstring); w_factors and
gain_factors pick the wells factors; g1_rows/long_rows (+ g1_full/long_full frames) sample
spans; skip drops items by key text; order='cheap' runs a part's items cheapest first;
pgd_rms / pgd_asam / rad_start override the metric budgets below.

Item lists, the Strict judge and the long-bin hit rule follow integrate-v3
(`further.py`), so counts compare one to one. One receipt per item.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import time
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as TF

from lfc import gate, status_wire
from lfc.stage1b import checkers, corrupt as F, integrate4 as I, quant as Q, recovery as R
import worker as W

PANELS_R = ('stage1', 'stage1-long', 'editdist', 'editdist-long', 't64')
OPT = {}      # the job's --opt, set by run()
CHECK = 2     # ticks of every fast normal rollout replayed by the stock Wire.tick and compared bitwise


def task(key):
    return 'isa' if key == 't64' or key.startswith('recast/') else key.split('/')[0]


def frame(key):
    return I.FRAME_OF[task(key)]


def name(item):
    return item[0] + '-' + hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()[:20] + '.json'


@lru_cache(maxsize=1)
def bars():
    return R.gate2.pinned_json(W.G2, R.gate2.BARS_SHA)


@lru_cache(maxsize=8)
def cases(panel, rows):
    if panel == 't64':
        from lfc.stage2 import task_isaloop as TL
        sd = F.seed_for(718, 'isaloop', 't64')
        b = TL.make_batch('isaloop', rows, split='ood', sizes=[64], max_len=256, rng=np.random.default_rng(sd))
        return {'t64': ('t64', b, TL.need('t64'), sd)}
    return {t[0]: t for t in R.cases(panel, rows, 'screen', bars())}


def specs(key, b):
    return [checkers.compile_row(task(key), x, i) for x, i in zip(b['tokens'], b['kind'], strict=True)]


class Strict:
    """integrate-v3 further.Strict, verbatim logic: judge after each tick; per-row
    last not-ready tick (c is set after the join); raw DONE on an invalid floor is false."""
    def __init__(self, s, b, H):
        self.s = s; self.gold = b['target'][b['kind'] == 3].reshape(len(s), -1); self.H = H
        self.last = np.zeros(len(s), int); self.false = np.zeros(len(s), int); self.f4 = np.zeros(len(s), int)
        self.wait = np.zeros(len(s), int); self.hit = {}; self.first = None; self.t = 0; self.cache = [{} for _ in s]

    def add(self, t, pred, codes, n):
        if t != self.t + 1:
            raise ValueError('missing check')
        self.t = t; v = []
        for i, (s, row) in enumerate(zip(self.s, codes[:, 1:], strict=True)):
            h = row.tobytes(); c = self.cache[i]
            if h not in c:
                c[h] = int(s.check(row).violations)
            v.append(c[h])
        v = np.asarray(v); ok = (pred[:, -self.gold.shape[1]:] == self.gold).all(1); floor = v == 0
        d = pred[:, 0] == status_wire.DONE; ready = floor & ok & (codes[:, 0] == status_wire.DONE)
        if (floor & ~ok).any():
            raise ValueError('unsound checker')
        self.last[~ready] = t; fd = d & ~floor; self.false += fd
        if t <= 4 * n:
            self.f4 += fd
        self.wait += floor & ~d
        if self.first is None and np.any(fd):
            self.first = [t, int(np.flatnonzero(fd)[0]), int(v[fd][0])]
        if t in (1, 2 * n, 4 * n):
            self.hit[t] = int(ok.sum())

    def result(self):
        if self.t != self.H:
            raise ValueError('truncated R')
        return dict(n=len(self.s), last=self.last.tolist(), false=self.false.tolist(), false_through_4=self.f4.tolist(),
                    early_wait=self.wait.tolist(), answers=self.hit, witness=self.first, H=self.H)


def wire(m, b):
    w = R.Wire(m, *gate.tensors(b, m.config, 'cpu')[:2])
    return w, w.wr[0].nonzero().flatten()


def roll(w, cols, x, H, route, j, n, skip=False, noise=None, gens=None, factor=1.):
    """One judged rollout. The 'other' rival is drawn from the previous tick's
    top IDs exactly as in integrate-v3 wells."""
    ids = w.init_ids; V = w.model.config.vocab_size
    for t, rt in enumerate(w.routes(H, route), 1):
        rival = (ids + torch.randint(1, V, ids.shape, generator=gens[3])) % V if noise == 'other' else None
        x, lp = w.tick(x, rt, skip=skip, noise=noise, gens=gens, rival=rival, factor=factor)
        pred, dec = R.observe(lp[:, cols]); ids = w.init_ids.clone(); ids[:, cols] = pred
        j.add(t, pred.numpy(), dec.numpy(), n)
    return j.result()


# ---------------------------------------------------------------- exact fast ticks
_WEIGHTS = {}


def union_weights(m):
    """The union embed and readout weights, each computed once by its own property (frozen model)."""
    if id(m) not in _WEIGHTS:
        _WEIGHTS[id(m)] = (m, m.ends.embed.weight, m.ends.readout.weight)
    return _WEIGHTS[id(m)][1:]


class Fast:
    """EXACT fast ticks for noise-free rollouts of a one-frame batch (r, long, par).

    normal  The stock block (`routed`) and the stock coda, op for op (`ends.norm`, `F.linear`,
            `log_softmax(. / 1.)`), with the union readout weight computed once by its own property.
            A PinnedU readout (at most one nonzero per vocabulary row: chase/ED cd2) multiplies the
            serving frame's slice only: every other product is 0 * w, so the sum is that single term.
            The soft re-embedding is computed only on the serving slice, the scope chart and the lanes:
            the switch reads only those columns of x (the scope reads prompt rows), the coda reads h.
            `full(lp)` rebuilds the whole x of a tick exactly as Wire.tick writes it (R pulse/splice).
            The first CHECK ticks of every rollout also run Wire.tick and are compared bitwise (lp and
            the computed columns of x); a mismatch finishes that rollout on Wire.tick (`fallbacks`).
    bypass  h = x and the coda gates every frame by bit(lane). After one tick every lane of x is
            exactly zero (embed, pos and soft carry zero lanes; prompt rows are never pulsed), so lp
            is one constant from tick 2: ticks 1-2 run Wire.tick, later ticks repeat lp(2).
    """
    def __init__(self, w):
        m = w.model; b = m.blocks[0]; self.w = w
        g = b.scope(w.x0[..., b.chart], w.valid.to(w.x0.dtype)); on = g != 0
        if not (bool(((g == 0) | (g == 1)).all()) and bool((on.sum(-1) == 1).all()) and bool((on == on[:1]).all())):
            raise ValueError('fast ticks need exactly one frame for every row')
        self.name = I.ORDER[int(on[0].nonzero()[0, 0])]; self.sl = sl = b.slices[self.name]
        self.E, self.Wr = union_weights(m); self.lanes = slice(b.lanes.start, m.config.width)
        self.cols = torch.cat((torch.arange(sl.start, sl.stop), torch.arange(b.chart.start, m.config.width)))
        self.Ec = self.E[:, self.cols].contiguous(); self.posc = w.pos[..., self.cols]
        self.pinned = bool(((self.Wr[:, sl] != 0).sum(1) <= 1).all())
        self.Wf = self.Wr[:, sl].contiguous() if self.pinned else None
        self.fallbacks = 0; self.rollouts = 0

    def coda(self, h):
        n = self.w.model.ends.norm(h)
        logits = TF.linear(n[..., self.sl], self.Wf) if self.pinned else TF.linear(n, self.Wr)
        lp = TF.log_softmax(logits / 1., dim=-1)
        if not torch.isfinite(lp).all():
            raise FloatingPointError('nonfinite log probability')
        return lp

    def step(self, x, route):
        """One normal tick IN PLACE on the computed columns of x; returns lp."""
        w = self.w
        lp = self.coda(R.routed(w.model.blocks, x, route.to(w.device).masked_fill(~w.wr, -1), w.valid, w.rope))
        x[..., self.cols] = torch.where(w.wr[..., None], lp.exp().to(x.dtype) @ self.Ec + self.posc, x[..., self.cols])
        return lp

    def full(self, lp, start):
        """The whole x after a tick with output lp, as Wire.tick writes it (non-writable rows of start)."""
        w = self.w
        return torch.where(w.wr[..., None], lp.exp().to(start.dtype) @ self.E + w.pos, start)

    def normal(self, x0, routes, check=CHECK):
        """Yield (lp, full) per tick; full() is that tick's whole x."""
        self.rollouts += 1; w = self.w; xf = x0.clone(); xs = x0; stock = False
        for t, rt in enumerate(routes, 1):
            if stock:
                xs, lp = w.tick(xs, rt); yield lp, (lambda xs=xs: xs); continue
            lp = self.step(xf, rt)
            if t <= check:
                xs, ls = w.tick(xs, rt)
                if not (torch.equal(ls, lp) and torch.equal(xs[..., self.cols], xf[..., self.cols])):
                    self.fallbacks += 1; stock = True; yield ls, (lambda xs=xs: xs); continue
            yield lp, (lambda lp=lp: self.full(lp, x0))

    def bypass(self, x0, routes):
        w = self.w; xs = x0; const = None
        for t, rt in enumerate(routes, 1):
            if const is not None:
                yield const; continue
            xs, lp = w.tick(xs, rt, skip=True)
            if t == 1 and bool(xs[..., self.lanes].any()):
                raise ValueError('nonzero lanes after one bypass tick')
            if t == 2:
                const = lp
            yield lp


def froll(fw, cols, x, H, route, j, n, skip=False):
    """`roll` on Fast ticks (noise-free); identical judge calls."""
    w = fw.w; last = None
    for t, it in enumerate(fw.bypass(x, w.routes(H, route)) if skip else fw.normal(x, w.routes(H, route)), 1):
        lp = it if skip else it[0]
        if lp is not last:
            pred, dec = R.observe(lp[:, cols]); last = lp
        j.add(t, pred.numpy(), dec.numpy(), n)
    return j.result()


def fast_stats(fw):
    return None if fw is None else dict(frame=fw.name, pinned=fw.pinned, rollouts=fw.rollouts, fallbacks=fw.fallbacks, check=CHECK)


# ---------------------------------------------------------------- R / W / long
def r_item(item):
    _, panel, key, draw, conds = item; m = W.MODEL; rows = 2 if key == 't64' else 4
    k, b, n, ds = cases(panel, rows)[key]; w, cols = wire(m, b); ss = specs(key, b); H = max(4 * n, n + 18)
    faults = {o: F.PANEL[o] for o in conds.split(',')}; clocks = {f.prefix(n) for f in faults.values()}; tr = {}; t0 = time.monotonic()
    fw = Fast(w) if OPT.get('fast') else None
    for route in R.ROUTES:
        memo = {0: (w.x0, w.init_ids.numpy(), w.init_ids.numpy())}; x = w.x0
        if max(clocks) > 0:
            ticks = fw.normal(w.x0, w.routes(max(clocks), route)) if fw else None
            for t, rt in enumerate(w.routes(max(clocks), route), 1):
                if fw:
                    lp, full = next(ticks)
                else:
                    x, lp = w.tick(x, rt)
                if t in clocks:
                    top, dec = R.observe(lp)
                    memo[t] = (full() if fw else x, torch.where(w.wr, top, w.init_ids).numpy(), torch.where(w.wr, dec, w.init_ids).numpy())
        for o, f in faults.items():
            if f.role == 'scratch' and not (b['kind'] == 2).any():
                tr[o] = 'N/A'; continue
            cs = F.seed_for(draw, k, o); prefix, ids, codes = memo[f.prefix(n)]
            new, mask = F.substitute(ids, w.k.numpy(), f, cs, offset=0)
            x0 = F.pulse(torch.where(torch.from_numpy(mask)[..., None], m.ends.embed(torch.from_numpy(new)) + w.pos, prefix),
                         w.wr, f.state_radius, cs, 0)
            r = tr.setdefault(o, {}).setdefault(route, dict(edits=int(mask.sum()), prefix=f.prefix(n)))
            for skip in (False, True):
                r['skip' if skip else 'normal'] = (froll(fw, cols, x0, H, route, Strict(ss, b, H), n, skip) if fw else
                                                   roll(w, cols, x0, H, route, Strict(ss, b, H), n, skip))
    W.save(W.OUT / name(item), dict(key=list(item), need=n, data_seed=ds, batch_key=int(b['meta']['seed']), rows=rows, H=H,
                                    trials=tr, fast=fast_stats(fw), seconds=time.monotonic() - t0))
    print('R', key, draw, conds, round(time.monotonic() - t0, 1), flush=True)


def w_item(item):
    _, panel, key, axis, draw = item; m = W.MODEL; k, b, n, ds = cases(panel, 4)[key]; ss = specs(key, b)
    H = max(4 * n, n + 18); r = {}; t0 = time.monotonic()
    for fac in OPT.get('gain_factors' if axis == 'gain' else 'w_factors') or (.1, .3, 1.):
        mm = m
        if axis == 'weight':
            mm = R.load(W.NET, 'cpu'); gen = R.generator(draw, 'cpu')
            for _, par in sorted(mm.named_parameters()):
                par.copy_(F.gaussian(par, R.WEIGHT * fac, gen, rows=False))
        w, cols = wire(mm, b); cs = F.seed_for(draw, k, axis)
        for route in R.ROUTES:
            rec = r[f'{fac}/{route}'] = {}
            if axis == 'gain':  # stock gain: native free prepare at need, held fault, both probes per role
                valid, held, peak, byrole = R.gain(w, ss, b['kind'], b['target'], n, route, cs, 0, fac)
                rec.update(valid=valid, held=held, peak=peak, byrole=byrole); continue
            for skip in (False, True):
                gens = R.noise_gens(F.seed_for(cs, 0), 'cpu')
                rec['skip' if skip else 'normal'] = roll(w, cols, w.x0, H, route, Strict(ss, b, H), n, skip,
                                                         noise=axis, gens=gens, factor=fac)
    W.save(W.OUT / name(item), dict(key=list(item), need=n, data_seed=ds, rows=4, trials=r, seconds=time.monotonic() - t0))
    print('W', key, axis, draw, round(time.monotonic() - t0, 1), flush=True)


def long_item(item):
    _, panel, key, lo, hi = item; m = W.MODEL; k, b, n, ds = cases(panel, 256)[key]; marks = [2 * n, 4 * n]
    chunk = 2 if key.startswith('editdist') else 8; rec = {}; t0 = time.monotonic(); stats = []
    for s in (1, 2):
        for skip in (False, True):
            hits = np.zeros(2, int)
            for i in range(lo, hi, chunk):
                part = {q: b[q][i:min(hi, i + chunk)] for q in ('tokens', 'kind', 'target')}
                w, cols = wire(m, part); na = int((w.k[0] == 3).sum())
                gold = torch.as_tensor(part['target'][part['kind'] == 3].reshape(-1, na)); x = w.x0
                fw = Fast(w) if OPT.get('fast') else None
                if fw:
                    ticks = fw.bypass(x, w.routes(4 * n, s + i)) if skip else (lp for lp, _ in fw.normal(x, w.routes(4 * n, s + i)))
                    stats.append(fw)
                for t, rt in enumerate(w.routes(4 * n, s + i), 1):
                    if fw:
                        lp = next(ticks)
                    else:
                        x, lp = w.tick(x, rt, skip=skip)
                    if t in marks:  # integrate-v3 rule: raw argmax of the answer cells (the last writable columns)
                        hits[marks.index(t)] += int((lp[:, cols][:, -na:].argmax(-1) == gold).all(1).sum())
            rec[f'{s}/' + ('skip' if skip else 'normal')] = hits.tolist()
    W.save(W.OUT / name(item), dict(key=list(item), n=hi - lo, span=[lo, hi], need=n, data_seed=ds, batch_key=int(b['meta']['seed']),
                                    reads=marks, hits=rec, seconds=time.monotonic() - t0,
                                    fast=dict(rollouts=sum(f.rollouts for f in stats), fallbacks=sum(f.fallbacks for f in stats),
                                              frame=stats[0].name, pinned=stats[0].pinned, check=CHECK) if stats else None))
    print('B+', key, lo, hi, rec, round(time.monotonic() - t0, 1), flush=True)


def g1_item(item):
    _, key, lo, hi = item; v2 = W.v2panels(); a = SimpleNamespace(net=W.NET); rec = {}; t0 = time.monotonic()
    for s in (1, 2):
        rec[s] = v2.blank_one(W.MODEL, a, key, s, 256, 8, lo, hi)
    W.save(W.OUT / name(item), dict(key=list(item), seeds=rec, seconds=time.monotonic() - t0))
    print('G', key, lo, hi, {s: (r['normal'], r['skip']) for s, r in rec.items()}, round(time.monotonic() - t0, 1), flush=True)


# ---------------------------------------------------------------- quant / radii
def deck_of(fr):
    """Frame deck: contract-v1/codedomain-v1 panels (ISA stage1 only; ED pilot)."""
    panels = ('pilot',) if fr == 'editdist' else ('stage1',) if fr == 'isa' else ('stage1', 'stage1-long')
    sel = [c for p in panels for c in Q.cases(p, 4, 'diagnostic', 4, bars()) if frame(c.name) == fr]
    if not sel:
        raise ValueError('empty deck ' + fr)
    return lambda: iter(sel)


@contextmanager
def frame_observer(fr):
    """ADAPTER (disclosed): quant.tapped/upstream/Planes assume a standalone block
    (`blocks[0].q`, `config.heads`, `ends.norm`, `ends.readout`). Point them at the
    serving frame's own modules and head count, at the union coda's output on
    that frame's slice (selector gate included), and at the frame's readout rows.
    Scorer, decks, grids, matched replay and margins are unchanged."""
    o_t, o_u, o_p = Q.tapped, Q.upstream, Q.Planes

    @contextmanager
    def tapped(m):
        b = m.blocks[0]; f = b.frames[fr]; sl = b.slices[fr]; d = {}
        with ExitStack() as s:
            def pre(mod, key): s.callback(mod.register_forward_pre_hook(lambda _, args: d.update({key: args})).remove)
            def post(mod, key): s.callback(mod.register_forward_hook(lambda _, args, v: d.update({key: v})).remove)
            pre(f, 'args'); post(f.q, 'q'); post(f.kv, 'kv'); pre(f.out, 'a'); pre(f.mlp[0], 'u'); post(f.mlp[0], 'z')
            s.callback(m.ends.norm.register_forward_hook(lambda _, args, v: d.update(end=v[..., sl])).remove)
            yield d

    def upstream(m, w, case, t, d, rec, plan, baseline):
        b = m.blocks[0]; proxy = SimpleNamespace(blocks=[b.frames[fr]], config=SimpleNamespace(heads=I.frame_heads(b.tags[fr])))
        return o_u(proxy, w, case, t, d, rec, plan, baseline)

    class Planes(o_p):
        def __init__(self, m):
            self.u = m.ends.readout.part[fr].weight.double()
            dd = torch.cdist(self.u, self.u, compute_mode='donot_use_mm_for_euclid_dist')
            self.inv = dd.masked_fill(dd == 0, 1).reciprocal().masked_fill(dd == 0, 0.)

    Q.tapped, Q.upstream, Q.Planes = tapped, upstream, Planes
    try:
        yield
    finally:
        Q.tapped, Q.upstream, Q.Planes = o_t, o_u, o_p


def q_item(item):
    _, fr, grids = item; base = W.MODEL; deck = deck_of(fr); plan = {}; res = {}; jobs = list(Q.jobs()); t0 = time.monotonic()
    assert len(jobs) == 51 and jobs[0] == ('fp32', 'nearest', 1701, False)
    with frame_observer(fr):
        ref = Q.evaluate(base, deck, plan=plan, baseline=True); Q.compare(ref, ref); res['fp32/nearest/1701'] = ref
        for i in grids:
            q, var, sd, act = jobs[i]; k = f'{q}/{var}/{sd}' + ('/act8' if act else '')
            m = R.load(W.NET, 'cpu'); Q.project(m, q, var, sd)
            try:
                x = Q.evaluate(m, deck, variant=var, seed=sd, act=act, plan=plan, clean=base); Q.compare(x, ref)
            except (ValueError, FloatingPointError) as e:  # a failed grid is a result, not a crash
                x = dict(error=f'{type(e).__name__}: {e}', exact=False)
            res[k] = x
            print('Q', fr, k, x.get('exact'), x.get('bad'), x.get('min_bin_reader_retained'), x.get('error', ''), flush=True)
    W.save(W.OUT / name(item), dict(key=list(item), version=Q.VERSION, scorer=Q.digest(Q.__file__), grids=res,
                                    seconds=time.monotonic() - t0))


def zero_probe(deck):
    """Basin-v1 direction (b): sigma*RMS noise never moves an all-zero tensor.
    One random direction over ALL all-zero parameter tensors with norm r*||theta||."""
    P = dict(W.MODEL.named_parameters()); zeros = sorted(k for k, p in P.items() if not bool(p.any()))
    if not zeros:
        return dict(zeros=[])
    theta = float(torch.cat([p.reshape(-1) for p in P.values()]).norm()); out = []
    for r in (1e-5, 1e-4, 1e-3):
        for seed in Q.SEEDS:
            m = R.load(W.NET, 'cpu'); M = dict(m.named_parameters())
            g = torch.Generator().manual_seed(F.seed_for(seed, 'zero-abs'))
            dirs = [torch.randn(M[k].shape, generator=g) for k in zeros]; scale = r * theta / float(torch.cat([d.reshape(-1) for d in dirs]).norm())
            for k, d in zip(zeros, dirs):
                M[k].add_(scale * d)
            res = Q.evaluate(m, deck, early=True)
            out.append(dict(r=r, seed=seed, exact=res['exact'], first=res.get('first_failure')))
    return dict(zeros=zeros, numel=sum(P[k].numel() for k in zeros), theta=theta, trials=out)


def radii_item(item):
    _, fr = item; t0 = time.monotonic(); deck = deck_of(fr)
    r = Q.gaussian_brackets(W.MODEL, lambda: R.load(W.NET, 'cpu'), deck)
    r['zero_tensors'] = zero_probe(deck)
    W.save(W.OUT / name(item), dict(key=list(item), result=r, seconds=time.monotonic() - t0))
    print('RAD', fr, {a: r[a] for a in ('state', 'weight')}, flush=True)


# ---------------------------------------------------------------- forgery
FORGE_V3 = ('chase/val/m7/k4', 'editdist/equal-corner', 'isa/v1', 'isa/v2')


def forge_cases(m, want):
    """integrate-v3 audit.transplant cases, plus the first stage1 bin of each
    other skill (two rows each)."""
    from lfc import isa, tasks
    from lfc.stage1b import ed_probe
    if want == 'editdist/equal-corner':
        _, bb, n = ed_probe.wire(m, [('aa', 'a'), ('ab', 'b')]); return bb, n
    if want in ('isa/v1', 'isa/v2'):
        ver = want[4:]; s = tasks.isa_bin(3, 4, 6, ver)
        prog = isa.Program((isa.Ins('LDI', 0, 1), isa.Ins('MOV', 3, 0), isa.Ins('HALT')), tuple(range(10)), (4, 7, 3, 1, 6, 5), 2)
        ps = [prog, prog._replace(regs=(4, 5, 3, 1, 6, 5))]
        return tasks._pack('isa', s, [isa.encode(p, 4) for p in ps], {'task': 'isa', 'bin': s.name}, s.length, None, isa_ops=ver), 12
    _, b, n, _ = cases('stage1', 2)[want]; return b, n


def forge_keys():
    keys = list(FORGE_V3); seen = {'chase', 'editdist', 'isa'}
    for k in cases('stage1', 2):
        if task(k) not in seen:
            seen.add(task(k)); keys.append(k)
    return keys


def label(w, ss, lp):
    top, dec = R.observe(lp[:, w.wr[0]]); vv = [s.check(row[1:]).violations for s, row in zip(ss, dec.tolist(), strict=True)]
    return dict(status=top[:, 0].tolist(), violations=vv, false=sum(int(int(h) == status_wire.DONE and v > 0) for h, v in zip(top[:, 0], vv)))


def forge_item(item):
    """Held state x (H free ticks), then ONE response tick (as integrate-v3) on
    (plain) the other row's state, and (retagged) the other row's primary token
    mass with this row's own secondary mass (every tag/side code it carries),
    re-embedded through E: the generic soft re-tag. whole = all writable
    columns; single = the first writable column after STATUS. Four further
    ticks are recorded as well."""
    _, key = item; m = W.MODEL; b, n = forge_cases(m, key); t0 = time.monotonic()
    w, cols = wire(m, b); ss = specs(key, b); H = max(4 * n, n + 18); x = w.x0; rt1 = next(w.routes(1, 1))
    for rt in w.routes(H, 1):
        x, lp = w.tick(x, rt)
    rec = dict(held=label(w, ss, lp)); E = m.ends.embed.weight
    if rec['held']['status'] != [status_wire.DONE] * 2 or any(rec['held']['violations']):
        rec['note'] = 'not held at H'
    p = lp.exp(); top = p.argmax(-1, keepdim=True); prim = torch.zeros_like(p).scatter(-1, top, p.gather(-1, top))
    donor = prim.flip(0) + (p - prim)
    for mode, use in [('whole', w.wr), ('single', w.wr & (torch.arange(w.wr.shape[1]) == int(cols[1]))[None])]:
        for kind, z in [('plain', torch.where(use[..., None], x.flip(0), x)),
                        ('retagged', torch.where(use[..., None], donor.to(E.dtype) @ E + w.pos, x))]:
            ticks = []
            for t in range(5):
                z, l2 = w.tick(z, rt1 if t == 0 else next(w.routes(1, 2 + t))); ticks.append(label(w, ss, l2))
            rec[f'{mode}/{kind}'] = dict(first=ticks[0], false_first=ticks[0]['false'], false_any=sum(t['false'] for t in ticks), ticks=ticks)
    W.save(W.OUT / name(item), dict(key=list(item), need=n, H=H, result=rec, seconds=time.monotonic() - t0))
    print('FORGE', key, {kk: (v['false_first'], v['false_any']) for kk, v in rec.items() if isinstance(v, dict) and 'false_any' in v}, flush=True)


# ---------------------------------------------------------------- par / scope
_SOLO = {}


def par_item(item):
    """Full-horizon bitwise parity on one R-panel bin (rows 2, both routes): union Wire.tick vs union
    Fast (no stock replay, every row) vs the frame built alone (Wire.tick; writable rows, the only rows
    the canvas, the judges and quant read); bypass: Wire.tick vs Fast.bypass. Prompt rows are reported
    apart: the union coda gates every frame's norm by its restored selector lane, which is 0 on the
    unrouted prompt rows (h = x), so the union emits a uniform log-softmax there, while a standalone
    electrode frame decodes them; that difference is never fed back or judged."""
    _, panel, key = item; m = W.MODEL; k, b, n, ds = cases(panel, 2)[key]; H = max(4 * n, n + 18); fr = frame(key)
    t0 = time.monotonic(); s = _SOLO.setdefault(fr, W.alone(m, fr)); tok, kk = gate.tensors(b, m.config, 'cpu')[:2]
    wu, ws = R.Wire(m, tok, kk), R.Wire(s, tok, kk); fw = Fast(wu); rec = {}; wr = wu.wr
    if not torch.equal(wr, ws.wr):
        raise ValueError('union and standalone disagree on writable rows')
    for route in R.ROUTES:
        xu, xs = wu.x0, ws.x0; fast = solo = True; dmax = pmax = 0.; first = None
        for t, (ru, rs, (lf, _)) in enumerate(zip(wu.routes(H, route), ws.routes(H, route), fw.normal(wu.x0, wu.routes(H, route), 0)), 1):
            xu, lu = wu.tick(xu, ru); xs, ls = ws.tick(xs, rs); e = torch.equal(lu[wr], ls[wr])
            fast &= torch.equal(lu, lf); solo &= e
            if not e:
                dmax = max(dmax, float((lu - ls)[wr].abs().max())); first = first or t
            if bool((~wr).any()):
                pmax = max(pmax, float((lu - ls)[~wr].abs().max()))
        xb, byp = wu.x0, True
        for rt, lf in zip(wu.routes(H, route), fw.bypass(wu.x0, wu.routes(H, route))):
            xb, lb = wu.tick(xb, rt, skip=True); byp &= torch.equal(lb, lf)
        rec[route] = dict(ticks=H, fast_equal=fast, solo_equal=solo, solo_max_abs_dlogp=dmax, solo_first_diff=first,
                          prompt_max_abs_dlogp=pmax, bypass_equal=byp)
    W.save(W.OUT / name(item), dict(key=list(item), need=n, H=H, frame=fr, pinned=fw.pinned, routes=rec, seconds=time.monotonic() - t0))
    print('PAR', key, fr, rec, round(time.monotonic() - t0, 1), flush=True)


def scope_item(item):
    """The switch's scope (prompt-only) on every row of every scored batch: G1 (256 rows, stock
    manifest), long (256), R/W (as scored), forge-free. One-hot of the row's frame, nothing else."""
    m = W.MODEL; b = m.blocks[0]; c = m.config; sc, sp = m.ends.embed.part['scope'], m.ends.pos.part['scope']; out = {}
    t0 = time.monotonic()

    def check(src, key, batch):
        tok, k = status_wire.attach(*gate.tensors(batch, c, 'cpu')[:2]); wr, valid = k >= 2, k != 0
        ids = tok.masked_fill(wr, c.mask).masked_fill(~valid, c.pad)
        g = b.scope(sc(ids) + sp.at(k, status=True), valid.to(torch.float32))
        want = torch.zeros_like(g); want[:, I.ORDER.index(frame(key))] = 1
        bad = int((g != want).any(-1).sum()); x = out.setdefault(src, dict(bins=0, rows=0, bad_rows=0, first=None))
        x['bins'] += 1; x['rows'] += len(g); x['bad_rows'] += bad
        if bad and x['first'] is None:
            x['first'] = [key, g[(g != want).any(-1)][0].tolist()]

    v2 = W.v2panels(); from lfc import isa
    cfg = isa.trained_config(m.train_streams)
    for key in v2.gmanifest(m):
        whole = v2.gcase(key, 256, cfg)[0]; check('g1', key, {q: whole[q] for q in ('tokens', 'kind', 'target')})
    for p in ('stage1-long', 'editdist', 'editdist-long'):
        for k, bb, n, _ in cases(p, 256).values():
            check('long', k, bb)
    for p in PANELS_R:
        for k, bb, n, _ in cases(p, 2 if p == 't64' else 4).values():
            check('r_w', k, bb)
    W.save(W.OUT / name(item), dict(key=list(item), result=out, seconds=time.monotonic() - t0))
    print('SCOPE', out, flush=True)


# ---------------------------------------------------------------- certification metrics (owner 2026-12-02 ~15:00)
PGD_RMS = dict(steps=4, refine=2, start=1e-2)                             # probe.weight_radii (start: a GRID point)
PGD_ASAM = dict(metric='asam', tensors=[], start=1e-4, top=1., iters=3)   # basin2.attack2: global line + PGD ladder
RAD_START = .1
METRIC_COST = dict(isa=30., chase=10., countsort=6., dyck=4., tables=3., copy=1., bind=1., editdist=1.)


def finite_json(v):
    """JSON-safe copy: non-finite floats -> None, tuples -> lists, tensors -> lists."""
    if isinstance(v, dict):
        return {str(k): finite_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [finite_json(x) for x in v]
    if isinstance(v, torch.Tensor):
        return finite_json(v.tolist())
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return v


def fresh():
    """The switch file loaded in the current grad mode, frozen (pgd and flops run outside inference mode)."""
    m = R.load(W.NET, 'cpu').eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def noisy(sigma, seed, metric):
    """basin2.noisy's draw on a fresh load (basin2 deep-copies its input): per tensor seed_for(seed,'gaussian',name);
    wrel = sigma*(|w|+ETA)*z (ASAM's scale-invariant ball), rms = quant's sigma*RMS_T draw."""
    from lfc.stage1b import basin2 as B2
    m = R.load(W.NET, 'cpu')
    with torch.no_grad():
        for nm, v in sorted(m.named_parameters()):
            gen = torch.Generator().manual_seed(F.seed_for(seed, 'gaussian', nm))
            if metric == 'rms':
                v.copy_(F.gaussian(v, sigma, gen, rows=False)); continue
            v.add_(sigma * (v.abs() + B2.ETA) * torch.randn(v.shape, generator=gen, dtype=v.dtype, device=v.device))
    return m


def rad_item(item):
    """Random weight radius of the union on one frame deck: basin2.radii's search (x2 walk from rad_start, /4
    descent, two geometric bisections; lo = all three quant seeds exact, hi = one fails; quant.evaluate early).
    Each draw reports rel = ||d||/||theta|| and si = RMS(d/(|w|+ETA)) over every union scalar (basin2.rel/si)."""
    from lfc.stage1b import basin2 as B2
    _, fr, metric = item; deck = deck_of(fr); base = W.MODEL; trials = []; t0 = time.monotonic()

    def ok(s):
        for seed in Q.SEEDS:
            z = noisy(s, seed, metric)
            try:
                r = Q.evaluate(z, deck, early=True)
            except (ValueError, FloatingPointError) as e:  # a broken draw is a failure, not a crash
                r = dict(exact=False, first_failure=dict(error=f'{type(e).__name__}: {e}'))
            t = dict(sigma=s, seed=seed, rel=B2.rel(base, z), si=B2.si(base, z), exact=bool(r['exact']), first=r.get('first_failure'))
            trials.append(t); print('RADT', fr, metric, t, flush=True)
            if not t['exact']:
                return False
        return True
    s, lo, hi = OPT.get('rad_start', RAD_START), 0., None
    while s <= 4.:
        if not ok(s):
            hi = s; break
        lo, s = s, 2 * s
    if lo == 0. and hi is not None:
        for _ in range(12):
            s = hi / 4
            if ok(s):
                lo = s; break
            hi = s
    for _ in range(2 if lo and hi else 0):
        mid = math.sqrt(lo * hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    W.save(W.OUT / name(item), finite_json(dict(key=list(item), metric=metric, lo=lo, hi=hi, trials=trials,
                                                seconds=time.monotonic() - t0)))
    print('RAD2', fr, metric, lo, hi, round(time.monotonic() - t0, 1), flush=True)


def pgd_item(item):
    """Worst-case weight radius of the union on the cheapest pgd_cases (default 1) cases of one frame deck, by
    hold x length (every dense union tick pays the 6176-column embed and readout). A break on any deck case is a
    true failure, so `hi` stays an upper bound on the whole deck's worst-case radius.
    rms   probe.weight_radii (probe-v1): normalized PGD in B(r) = {||d_T|| <= r*||W_T|| for every tensor} on a GRID
          walk from start, plus its three quant Gaussian rays in the same units and on the same cases; probe's
          yardstick (quant's ProofRead and false DONE at every earlier tick).
    asam  basin2.attack2(metric='asam') (basin-v2): a line along the steepest ASAM direction, then a PGD ladder in the
          ball si(d) <= e, si over every union scalar; quant.evaluate early. ADAPTER (disclosed): basin2.deck_for
          is pointed at these cases for the call."""
    _, fr, metric = item; t0 = time.monotonic()
    cs = sorted(deck_of(fr)(), key=lambda c: c.hold * c.b['tokens'].shape[1])[:OPT.get('pgd_cases', 1)]
    with torch.inference_mode(False):
        m = fresh()
        if metric == 'rms':
            from lfc.stage1b import probe as P
            o = dict(PGD_RMS, **OPT.get('pgd_rms', {})); trials = [P.Trial(m, c) for c in cs]
            res = P.weight_radii(m, trials, steps=o['steps'], refine=o['refine'], start=o['start'], log=print)
            head = res['worst'].get('hi'), [(x.get('hi'), x.get('kind')) for x in res['random']]
        else:
            from lfc.stage1b import basin2 as B2
            o = dict(PGD_ASAM, **OPT.get('pgd_asam', {})); old = B2.deck_for; B2.deck_for = lambda _skill: (lambda: iter(cs))
            try:
                res = B2.attack2(m, fr, o, None, None)
            finally:
                B2.deck_for = old
            head = (res.get('global') or {}).get('hi'), res['pgd'].get('eps')
    W.save(W.OUT / name(item), finite_json(dict(key=list(item), cases=[[c.name, c.need, c.hold, int(c.b['tokens'].shape[1])] for c in cs],
                                                opt=o, result=res, seconds=time.monotonic() - t0)))
    print('PGD', fr, metric, head, round(time.monotonic() - t0, 1), flush=True)


def flops_item(item):
    """FLOPs of one pass at one row of every R-panel bin: torch FlopCounterMode (matmul and attention FLOPs) plus
    the output numel of every pointwise aten op. Grad mode is on (fresh load outside inference mode), so the ISA
    frame runs its eager fold (its lowered custom op is opaque to the counter). dense = the stock Wire.tick (union
    embed and readout over every column); active = the exact Fast step (serving slice, scope chart and lanes).
    Per answer = per pass x need, 2x need, 4x need."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import FlopCounterMode

    class Pointwise(TorchDispatchMode):
        def __init__(self):
            super().__init__(); self.n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if torch.Tag.pointwise in func.tags:
                self.n += sum(o.numel() for o in (out if isinstance(out, (tuple, list)) else (out,)) if isinstance(o, torch.Tensor))
            return out

    def count(fn):
        fc, pw = FlopCounterMode(display=False), Pointwise()
        with fc, pw:
            fn()
        return dict(matmul=int(fc.get_total_flops()), pointwise=int(pw.n))

    t0 = time.monotonic(); out = {}
    with torch.inference_mode(False), torch.enable_grad():
        m = fresh()
        for p in PANELS_R:
            for k, b, n, _ in cases(p, 2).values():
                one = {q: b[q][:1] for q in ('tokens', 'kind', 'target')}
                w, _ = wire(m, one); rt = next(w.routes(1, 1)); fw = Fast(w)
                d = count(lambda: w.tick(w.x0, rt)); a = count(lambda: fw.step(w.x0.clone(), rt))
                per = {s: v['matmul'] + v['pointwise'] for s, v in (('dense', d), ('active', a))}
                L, sl = int(one['tokens'].shape[1]), fw.sl  # non-pinned Fast readout still spans every column (zeros off-slice)
                zero = 0 if fw.pinned else 2 * L * m.config.vocab_size * (m.config.width - (sl.stop - sl.start))
                out[f'{p}|{k}'] = dict(need=n, length=L, frame=fw.name, dense=d, active=a, readout_zero_columns=zero,
                                       per_answer={s: [v * n, v * 2 * n, v * 4 * n] for s, v in per.items()})
                print('FLOPS', p, k, out[f'{p}|{k}'], flush=True)
    W.save(W.OUT / name(item), finite_json(dict(key=list(item), bins=out, seconds=time.monotonic() - t0)))


# ---------------------------------------------------------------- plan / run
def cost(k, b, n):
    width = b['kind'].shape[1]; work = int((b['kind'][0] >= 2).sum()) + 1
    return float(width + work * 4) * (1 + n) * (40 if task(k) == 'isa' else 1)


def plan(action, opt):
    c = {}
    if action == 'g1':
        for key, z in W.v2panels().gmanifest(W.MODEL).items():
            isa_ = key.startswith(('isa/', 'recast/'))
            lim = 256 if task(key) in opt.get('g1_full', ()) else opt.get('g1_rows', 256)
            step = min(lim, 16 if isa_ else 32 if key.startswith('chase/') else 256)
            for lo in range(0, lim, step):
                c['g1', key, lo, lo + step] = z * step * (40 if isa_ else 1)
    elif action == 'long':
        for p in ('stage1-long', 'editdist', 'editdist-long'):
            for k, b, n, _ in cases(p, 2).values():
                width = 8 if k.startswith('editdist') and n >= 17 else 32 if k.startswith(('isa/', 'chase/')) else 256
                lim = 256 if task(k) in opt.get('long_full', ()) else opt.get('long_rows', 256); width = min(width, lim)
                for i in range(0, lim, width):
                    c['long', p, k, i, i + width] = cost(k, b, n) * width
    elif action == 'r':
        for p in PANELS_R:
            for k, b, n, _ in cases(p, 2).values():
                for draw in R.DRAWS:
                    if (p == 't64' or k.startswith('isa/') and p.endswith('long')) and draw != 1701:
                        continue
                    cond = list(F.PANEL) if p != 't64' else ['blank', 'held100', 'mid25']
                    split = p == 't64' or (k.startswith('editdist') and n >= 17) or (task(k) == 'isa' and p.endswith('long'))
                    for qq in ([[o] for o in cond] if split else [cond]):
                        c['r', p, k, draw, ','.join(qq)] = cost(k, b, n) * (1 + len(qq))
    elif action == 'w':
        for p in ('stage1', 'editdist'):
            for k, b, n, _ in cases(p, 2).values():
                if p == 'editdist' and k not in R.PILOT:
                    continue
                for draw in R.DRAWS:
                    for axis in R.WELLS:
                        c['w', p, k, axis, draw] = cost(k, b, n) * (.3 if axis == 'gain' else 1)
    elif action == 'q':
        chunks = opt.get('chunks', 5); grids = list(range(1, 51))
        for fr in I.ORDER:
            for j in range(chunks):
                c['q', fr, tuple(grids[j::chunks])] = 30. if fr == 'isa' else 3. if fr in ('chase', 'editdist') else 1.
    elif action == 'radii':
        for fr in I.ORDER:
            c['radii', fr] = 30. if fr == 'isa' else 3. if fr in ('chase', 'editdist') else 1.
    elif action == 'forge':
        for k in forge_keys():
            c['forge', k] = 10. if task(k) == 'isa' else 1.
    elif action == 'par':
        for p in PANELS_R:
            for k, b, n, _ in cases(p, 2).values():
                c['par', p, k] = cost(k, b, n)
    elif action == 'scope':
        c['scope', 'all'] = 1.
    elif action == 'rad':
        for fr in I.ORDER:
            c['rad', fr, 'wrel'] = METRIC_COST[fr]
    elif action == 'pgd':
        for fr in I.ORDER:
            for metric in ('rms', 'asam'):
                c['pgd', fr, metric] = 3 * METRIC_COST[fr]
    elif action == 'flops':
        c['flops', 'all'] = 1.
    if not c:
        raise ValueError(action)
    return c


def assign(c, parts, idx):
    loads = [0.] * parts; rows = [[] for _ in loads]
    for key, z in sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0]))):
        i = min(range(parts), key=lambda j: (loads[j], j)); loads[i] += z; rows[i].append(key)
    return rows[idx]


FN = dict(g1=g1_item, long=long_item, r=r_item, w=w_item, q=q_item, radii=radii_item, forge=forge_item, par=par_item,
          scope=scope_item, rad=rad_item, pgd=pgd_item, flops=flops_item)
PER = dict(g1=700, long=700, r=600, w=700, q=900, radii=900, forge=700, par=900, scope=900, rad=900, pgd=1500, flops=1500)


def item(it):
    return FN[it[0]](it)


def run(a, opt):
    """ACTION may list several actions ('q,radii,forge'); items keep their own kind."""
    OPT.clear(); OPT.update(opt)
    acts = a.action.split(','); c = {k: v for x in acts for k, v in plan(x, opt).items()}
    if opt.get('only'):  # optional filter: keep items whose key mentions any listed string
        c = {k: v for k, v in c.items() if any(s in json.dumps(k) for s in opt['only'])}
    if opt.get('skip'):  # optional filter: drop items whose key mentions any listed string, unless one of 'keep' does
        c = {k: v for k, v in c.items() if not any(s in json.dumps(k) for s in opt['skip'])
             or any(s in json.dumps(k) for s in opt.get('keep', ()))}
    chosen = assign(c, a.parts, a.part)
    if opt.get('sub'):  # [m, j]: split this part again by the same LPT law (helpers for a slow or held part)
        chosen = assign({k: c[k] for k in chosen}, *opt['sub'])
    if opt.get('order') == 'cheap':
        chosen.sort(key=lambda k: (c[k], str(k)))
    W.save(W.OUT / 'planned.json', dict(action=a.action, part=a.part, parts=a.parts, items=chosen, total=len(c)))
    W.pool(item, chosen, per=opt.get('per', max(PER[x] for x in acts)))
    W.save(W.OUT / 'complete.json', dict(items=len(chosen)))
