"""DONE veto compiled into the net (opus-lfc1b-doneveto-v1, row 211). CPU FP32 measurement; no optimizer.

GOALS bar 2: DONE only on a fully valid canvas. confidence-v1's margin gate cut false DONE by 93 % but left confident,
wrong canvases; its external local-checker veto removed them. This module computes that veto in weights, after the
readout, at the STATUS cell. DONE survives a tick only if all four terms hold; otherwise DONE and EMPTY swap at STATUS
(only where DONE outranks EMPTY), exactly as confidence.Gate, so STATUS reads WAIT and the loop runs on.

  margin    confidence.Gate at the part's pick (readout gap >= m, live blocks.0.mlp hinge rho >= f), unchanged.
  checkers  every local rule recomputed by the TWIN, a second stored copy of the part (embedding, positions, block,
            readout). The twin runs one tick on the POST-tick canvas: this tick's soft feedback through the twin's
            embedding, prompt cells from the twin's own embedding, every writable cell routed. Each writable cell must
            decode to the writer's decoded token and the twin's STATUS must decode DONE. On the rules ABI
            (rules/monitor.py): violations = cells whose rule, recomputed from their parents in the post-tick canvas,
            disagrees with the cell; unstable = 0 iff the post-tick canvas is a decoded fixed point. Both are measured on
            the post-tick canvas, never against the incoming ids, so the first completion is not delayed: with clean
            weights the twin's tick IS the writer's next tick, bit for bit.
            look = L (per part, stored in the file; default 1): the twin runs L consecutive ticks, each on its own
            previous output, and every one must hold the writer's decoded canvas with STATUS DONE. With clean weights
            these are the writer's next L ticks, bit for bit; under independent draws, L fresh draws must agree.
  snap      every writable cell (STATUS included) holds top-token mass >= recovery.SINGLETON_MASS (.75), the judge's
            floor (an unsnapped cell decodes MASK).
  KAT       known-answer self-test: the twin must hold stored converged canvases (calibration cases disjoint from the
            proof deck) exactly, once per substrate configuration. A common-mode fault the twin shares with the writer
            (deterministic 'nearest' activation rounding) passes the twin check; it passes the KAT only if it also keeps
            the known answers.
  rules     (opt-in, doneveto-v2; per part, stored as rules.*; absent = v1 bit for bit) an integer circuit that is NOT a
            copy of the writer: it checks the writer's decoded post-tick answer against the immutable prompt ids with
            one-hot sums and comparisons (class Rules). Under weight attacks the twin is common-mode (the attacker edits
            both copies); this term shares no weight with the writer. It runs after every v1 term, so the twin's and the
            KAT's computations and draws are v1's; it can only turn a DONE that v1 passes into WAIT.

The certified skill tensors are untouched: the veto is its own file (twin.*, gate.*, kat.*, snap, opt-in rules.*).

The twin is a separate stored copy, so each perturbation family reaches it as it would reach hardware:
  independent (seed tag TAG): weights-gauss / weights-asam (same radius, own direction); state noise and embedding blur
    (own generators at the twin's own seams); stochastic activation grids (own act8 generators);
  common mode: quantization (quant blend, qbar's 51 projected grids: the twin holds the same projected values), PGD and
    PGD-ASAM (the attacker edits both copies), gfloor's weight noise, 'nearest' activation rounding (deterministic),
    and every clean-weight family (canvas, rpanel, rbar).
"""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import json
import math

import numpy as np
import torch
from torch import nn

from .. import gate as G, status_wire, vocab as V
from ..model import routed
from . import confidence as C, corrupt, probe as P, quant as Q, recovery as R

SCHEMA = 'lfc.doneveto/1'
DONE = status_wire.DONE
SNAP = R.SINGLETON_MASS
LOG_SNAP = float(np.log(SNAP))  # recovery.observe's own threshold
TAG = 'doneveto-twin'
TERMS = ('claims', 'snap', 'twin', 'kat', 'rules', 'vetoed', 'kat_runs', 'kat_fail')  # rules: 0 unless opted in


def twin_seed(seed):
    return corrupt.seed_for(seed, TAG)


def hooked(mod):
    return any(s._forward_pre_hooks or s._forward_hooks or 'feedforward' in vars(s) or 'logp' in vars(s) for s in mod.modules())


class Twin(nn.Module):
    """The part's ends + loop block as a second, separately stored copy (no hooks, no grad)."""
    def __init__(self, m):
        super().__init__()
        if hooked(m.ends) or hooked(m.blocks): raise ValueError('twin: copy a pristine model (no hooks or patches)')
        self.config = m.config; self.ends = deepcopy(m.ends); self.blocks = deepcopy(m.blocks)
        self.requires_grad_(False).eval()


def plain(mod, w, y):
    """One routed pass of `mod` (a model or a Twin) on state y, every writable cell routed, no noise."""
    return mod.ends.logp(routed(mod.blocks, y, torch.zeros_like(w.k).masked_fill(~w.wr, -1), w.valid, w.rope), 1.)


class Known:
    """A known-answer case: its geometry, the converged soft canvas at its writable cells, and the codes the clean part
    decodes one tick later (the held canvas: every cell snapped, STATUS DONE)."""
    def __init__(self, m, tokens, kind, soft, codes=None, name=''):
        self.w = R.Wire(m, tokens, kind); self.tokens, self.kind, self.soft, self.codes, self.name = tokens, kind, soft, codes, name
        self.cols = torch.where(self.w.wr[0])[0]
        self.ids = self.w.init_ids.index_copy(1, self.cols, soft.argmax(-1))

    def input(self, mod):
        pos = mod.ends.position(self.w.k); fixed = mod.ends.embed(self.w.init_ids) + pos
        soft = self.soft.to(fixed.dtype) @ mod.ends.embed.weight
        return fixed.index_copy(1, self.cols, soft + pos[:, self.cols]), pos


def known(m, case):
    """Known-answer reference from a calibration case: the clean free rollout's last tick (held DONE)."""
    tr = P.Trial(m, case); soft = tr.lw[-1].exp()
    x, k, _ = G.tensors(case.b, m.config, 'cpu')
    kn = Known(m, x, k, soft, name=f'{case.name}@{case.offset}')
    with torch.no_grad(): lq = plain(m, kn.w, kn.input(m)[0])
    codes = R.observe(lq)[1][:, kn.cols]; held = R.observe(tr.lw[-1])[1]
    if not (torch.equal(codes, held) and bool((codes != V.MASK).all()) and bool((codes[:, 0] == DONE).all())):
        raise ValueError(f'known answer {kn.name}: the clean part does not hold a snapped DONE canvas')
    kn.codes = codes; return kn


def kat_cases(deck_cases, wide_cases, n=1, pick='simplest'):
    """Calibration cases for the KAT: wide-deck cases sharing no row with the proof deck.
    pick='simplest' (default, v1): the n with the smallest need (the simplest canvases: a fault that breaks them is
    gross; a certified grid keeps them). pick='longest' (opt-in): per task (the case name's first field, in name order)
    the free case with the largest need, the first n tasks. Why: a common-mode fault can break only long inputs and
    keep every simple canvas (countsort PGD-ASAM r .1732 at look 3: all 4 count/long/n48 rows false DONE, while
    count/ood/n32 @4, @8 and @12 all held)."""
    seen = {bytes(np.ascontiguousarray(r).tobytes()) for c in deck_cases for r in c.b['tokens']}
    free = [c for c in wide_cases if not any(bytes(np.ascontiguousarray(r).tobytes()) in seen for r in c.b['tokens'])]
    if pick == 'simplest': return sorted(free, key=lambda c: (c.need, c.name, c.offset))[:n]
    if pick != 'longest': raise ValueError(f'kat pick {pick!r}')
    best = {}
    for c in sorted(free, key=lambda c: (-c.need, c.name, c.offset)): best.setdefault(c.name.split('/')[0], c)
    return [best[t] for t in sorted(best)][:n]


class Rules:
    """The rules term (opt-in, doneveto-v2): an exact integer check of the writer's decoded post-tick answer against the
    prompt, by a circuit that shares no weight with the writer (count and sort; countsort's veto).

    Its weights are three vocabulary maps, stored as rules.* (int64 [V]): `digit` (DIGITS[d] -> d, else -1), `task`
    (the task tag at the prompt's second cell: COUNT -> 1, SORT -> 2, else 0) and `mark` (GET -> 1, EQ -> 2, else 0).
    The circuit is one-hot reads of the immutable prompt ids (kind 1) and of the decoded answer cells (kind 3, MASK
    where unsnapped), then integer sums and comparisons:
      count  BOS COUNT w_1..w_n GET q EQ | tens units   sum invariant: sum_i [w_i = q] = 10 tens + units
      sort   BOS SORT d_1..d_n EQ | a_1..a_n            permutation invariant: hist(a) = hist(d) over the 10 digits,
                                                         and order: a_j <= a_(j+1)
    Both are complete: the rules hold iff every answer cell decodes to a digit and the answer is the gold answer
    (tasks._SOLVE: the count of q in w; sorted(d)). A row whose tag is neither COUNT nor SORT passes (no veto).
    Integer arithmetic on decoded ids, like the snap floor, the KAT's codes and the twin's agreement test: no
    float perturbation family reaches it except through the canvas it reads."""
    NAME = 'countsort/1'

    def __init__(self, digit, task, mark):
        self.digit, self.task, self.mark = (torch.as_tensor(x, dtype=torch.long) for x in (digit, task, mark))

    @classmethod
    def countsort(cls):
        n = V.size(); digit = torch.full((n,), -1, dtype=torch.long); task = torch.zeros(n, dtype=torch.long); mark = torch.zeros(n, dtype=torch.long)
        digit[torch.tensor(list(V.DIGITS))] = torch.arange(len(V.DIGITS)); task[V.COUNT], task[V.SORT] = 1, 2; mark[V.GET], mark[V.EQ] = 1, 2
        return cls(digit, task, mark)

    def tensors(self):
        return {'rules.digit': self.digit.contiguous(), 'rules.task': self.task.contiguous(), 'rules.mark': self.mark.contiguous()}

    def __call__(self, w, codes):
        """-> bool [B]: the rules hold on each row. codes [B, T]: the decoded post-tick canvas (recovery.observe)."""
        k, ids = w.k, w.init_ids; B, T = k.shape; j = torch.arange(T).expand(B, T)
        pm, am = k == 1, k == 3
        first = lambda m: torch.where(m.any(1), m.float().argmax(1), torch.full((B,), T)).long()  # first True per row
        hpos = first(pm & (pm.long().cumsum(1) == 2))  # the prompt's second cell: the task tag
        tag = self.task[ids.gather(1, hpos.clamp_max(T-1)[:, None])[:, 0]].masked_fill(hpos >= T, 0)
        mk = self.mark[ids].masked_fill(~pm, 0)
        gpos, epos = first(mk == 1), first(mk == 2)
        inner = lambda stop: pm & (j > hpos[:, None]) & (j < stop[:, None])
        dv = self.digit[codes].masked_fill(~am, -1); na = am.sum(1)
        digits_ok = ((dv >= 0) | ~am).all(1) & (na > 0)
        # count: the sum invariant (one-hot equality with the query id, summed over the word)
        q = ids.gather(1, (gpos+1).clamp_max(T-1)[:, None])
        c = (inner(gpos) & (ids == q)).sum(1)
        place = torch.pow(10, (na[:, None] - am.long().cumsum(1)).clamp(0, 9)) * am  # 10^(answer cells after this one)
        value = (dv.clamp_min(0) * place).sum(1)
        count_ok = digits_ok & (gpos < T) & (na <= 9) & (value == c)
        # sort: the permutation invariant (two 10-bin histograms) and the order of adjacent answer cells
        D = int(self.digit.max()) + 1
        din = self.digit[ids].masked_fill(~inner(epos), -1)
        hist = lambda v: torch.nn.functional.one_hot(v.clamp_min(0), D).mul((v >= 0)[..., None]).sum(1)
        order = ~(am[:, :-1] & am[:, 1:] & (dv[:, :-1] > dv[:, 1:])).any(1)
        sort_ok = digits_ok & (epos < T) & (hist(din) == hist(dv)).all(1) & order
        return torch.where(tag == 1, count_ok, torch.where(tag == 2, sort_ok, torch.ones(B, dtype=torch.bool)))


def load_rules(path):
    """The rules term stored in a veto file (rules.*), or None (v1 files)."""
    from safetensors import safe_open
    with safe_open(str(path), 'pt') as f:
        if 'rules.digit' not in set(f.keys()): return None
        return Rules(f.get_tensor('rules.digit'), f.get_tensor('rules.task'), f.get_tensor('rules.mark'))


class Monitor:
    """In-net DONE veto on a loaded model (`with Monitor(m, twin, ...)`, entered AFTER a confidence.Gate if any).
    Wires are looked up by their `valid` tensor (bind() them first). own = (d, t): the twin holds theta + t d
    (independent weight draw); else mirror=True: the twin mirrors m's current weights (common mode, re-synced when they
    change; the evaluation of common-mode families); mirror=False: the twin keeps its own stored weights (deployment)."""
    def __init__(self, m, twin, *, kat=(), snap=SNAP, own=None, theta=None, wires=None, fired=None, mirror=True, look=1,
                 rules=None):
        self.m, self.twin, self.kat, self.own, self.theta, self.mirror = m, twin, tuple(kat), own, theta, mirror
        self.rules = rules  # a Rules or None (v1)
        if int(look) < 1: raise ValueError('look >= 1')
        self.look = int(look)
        self.log_snap = float(np.log(snap)); self.wires = {} if wires is None else wires
        self.fired = Counter() if fired is None else fired
        src = dict(m.named_parameters()); self.pairs = [(n, p, src[n]) for n, p in twin.named_parameters()]
        self.noise = self.ctx = None; self.kat_cache = {}; self.version = 0; self.seen = None; self.rc = None

    def bind(self, trials):
        for tr in trials: self.wires[id(tr.w.valid)] = (tr.w.valid, tr.w)
        return self

    def __enter__(self):
        self.h = self.m.blocks[0].register_forward_pre_hook(self._block)
        self.had = 'logp' in vars(self.m.ends); self.orig = self.m.ends.logp; self.m.ends.logp = self.logp
        self.sync(); return self

    def __exit__(self, *exc):
        self.h.remove()
        if self.had: self.m.ends.logp = self.orig
        else: del self.m.ends.logp

    def quiet(self):
        self.noise = self.ctx = None

    def sync(self):
        with torch.no_grad():
            if self.own is not None:
                if self.seen != 'own':
                    d, t = self.own
                    for n, p, _ in self.pairs: p.copy_(self.theta[n] + t*d[n])
                    self.seen = 'own'; self.version += 1
                return
            if not self.mirror: return
            v = tuple(q._version for _, _, q in self.pairs)
            if v != self.seen:
                for _, p, q in self.pairs: p.copy_(q.detach())
                self.seen = v; self.version += 1

    def _block(self, _, args):
        self.rc = (args[1], args[2], args[3])

    def logp(self, h, temperature):
        lp = self.orig(h, temperature)
        if self.rc is None: raise RuntimeError('monitor: readout without a block call')
        valid, rows, cols = self.rc; self.rc = None
        B, T = lp.shape[:2]; bi = torch.arange(B)
        first = torch.full((B,), T, dtype=torch.long).scatter_reduce(0, rows.long(), cols.long(), 'amin')
        sc = first.clamp_max(T-1)
        claim = (first < T) & (lp[bi, sc, DONE] > lp[bi, sc, V.EMPTY]).detach()
        if not bool(claim.any()): return lp
        fire = claim & ~self.check(lp.detach(), valid, sc, claim)
        if not bool(fire.any()): return lp
        out = lp.clone(); r, c = bi[fire], sc[fire]
        a, b = lp[r, c, DONE], lp[r, c, V.EMPTY]
        out[r, c, DONE], out[r, c, V.EMPTY] = b, a
        return out

    def check(self, lp, valid, sc, claim):
        ent = self.wires.get(id(valid))
        if ent is None or ent[0] is not valid: raise KeyError('monitor: unbound wire')
        w = ent[1]; bi = torch.arange(len(sc))
        with torch.no_grad():
            self.sync()
            snapped = ((lp.amax(-1) >= self.log_snap) | ~w.wr).all(1)
            cw = R.observe(lp)[1]; body = w.wr.clone(); body[bi, sc] = False
            def holds(lq):
                ct = R.observe(torch.nan_to_num(lq, nan=-math.inf))[1]
                return torch.isfinite(lq).flatten(1).all(1) & ((cw == ct) | ~body).all(1) & (ct[bi, sc] == DONE)
            lq = self.lookahead(w, lp, torch.where(w.wr, lp.argmax(-1), w.init_ids)); agree = holds(lq)
            for _ in range(1, self.look):  # each further twin tick reads the previous one (look = 1: v1, unchanged)
                if not bool((claim & snapped & agree).any()): break
                lq = torch.nan_to_num(lq, nan=-math.inf); lq = self.lookahead(w, lq, torch.where(w.wr, lq.argmax(-1), w.init_ids))
                agree = agree & holds(lq)
            ok = snapped & agree
            f = self.fired; f['claims'] += int(claim.sum()); f['snap'] += int((claim & ~snapped).sum()); f['twin'] += int((claim & ~agree).sum())
            if self.kat and bool((claim & ok).any()) and not self.kat_ok():
                f['kat'] += int((claim & ok).sum()); ok = torch.zeros_like(ok)
            if self.rules is not None:  # after every v1 term: the twin's and the KAT's computations and draws are v1's
                rok = self.rules(w, cw); f['rules'] += int((claim & ok & ~rok).sum()); ok = ok & rok
            f['vetoed'] += int((claim & ~ok).sum())
        return ok

    def lookahead(self, w, lp, ids):
        tw = self.twin; pos = tw.ends.position(w.k); fixed = tw.ends.embed(w.init_ids) + pos
        soft = lp.exp().to(fixed.dtype) @ tw.ends.embed.weight
        return self.forward(w, torch.where(w.wr[..., None], soft + pos, fixed), pos, ids)

    def forward(self, w, y, pos, ids):
        """The twin's tick with its own noise (recovery.Wire.tick's seams, the twin's generators)."""
        tw, n = self.twin, self.noise or {}; st, bl = n.get('state'), n.get('blur')
        if st is not None: y = torch.where(w.valid[..., None], corrupt.gaussian(y, R.STATE*st[1], st[0][0]), y)
        if bl is not None:
            kind, gens, f = bl
            e = tw.ends.embed.weight.mean(0) if kind == 'uniform' else tw.ends.embed((ids + torch.randint(1, V.size(), ids.shape, generator=gens[3])) % V.size())
            y = torch.where(w.valid[..., None], corrupt.mix_embedding(y, pos, e, R.BLUR*f), y)
        with R.mid_noise(tw.blocks[0], R.STATE*st[1] if st is not None else 0., st[0][1] if st is not None else None):
            hq = routed(tw.blocks, y, torch.zeros_like(w.k).masked_fill(~w.wr, -1), w.valid, w.rope)
        if st is not None: hq = torch.where(w.wr[..., None], corrupt.gaussian(hq, R.STATE*st[1], st[0][2]), hq)
        return tw.ends.logp(hq, 1.)

    def kat_ok(self):
        key = (self.version, self.ctx)
        if key not in self.kat_cache:
            ok = True
            for kn in self.kat:
                y, pos = kn.input(self.twin); lq = self.forward(kn.w, y, pos, kn.ids)
                if not (bool(torch.isfinite(lq).all()) and torch.equal(R.observe(lq)[1][:, kn.cols], kn.codes)): ok = False; break
            self.kat_cache[key] = ok; self.fired['kat_runs'] += 1; self.fired['kat_fail'] += int(not ok)
        return self.kat_cache[key]


class VLab(C.Lab):
    """confidence.Lab with the in-net veto installed wherever the Lab installs its gate (gated_ctx), and the twin
    perturbed per family as described in the module docstring. veto=False, gate=None: the ungated part (before)."""
    def __init__(self, m, cases, *, kat_cases=(), log=print, gate=None, veto=True, look=1, rules=None):
        self.rules = rules  # a Rules or None (v1); set before the Lab's clean run
        self.twin = Twin(m); self.veto = veto; self.look = int(look); self.tw_own = None; self.wires = {}; self.vfired = Counter()
        self.vrec = {}; self.mon = None; self.calls = 0; self._mark = Counter()
        self.kat = [known(m, c) for c in kat_cases] if veto else []
        super().__init__(m, cases, log=log, gate=gate)
        self.vclean = {k: self.vfired[k] for k in TERMS}; self._mark = Counter(self.vfired)  # the clean deck's own counts

    def bind(self, trials):
        for tr in trials: self.wires[id(tr.w.valid)] = (tr.w.valid, tr.w)

    def gated_ctx(self, m=None, tap=None):
        st = ExitStack(); mm = self.m if m is None else m
        if self.gate is not None:
            g = C.Gate(mm, tap=self.tap if tap is None else tap, **self.gate); g.fired = self.fired; st.enter_context(g)
        if self.veto:
            self.bind(self.trials)
            self.mon = st.enter_context(Monitor(mm, self.twin, kat=self.kat, own=self.tw_own, theta=self.theta, wires=self.wires,
                                                fired=self.vfired, look=self.look, rules=self.rules))
        return st

    def evaluate(self, m, trials, *, tap=None, state=None, starts=None, act8=None, blur=None):
        """confidence.evaluate (the writer's draws bit for bit) plus the twin's own draws."""
        self.bind(trials); self.calls += 1; out = []; unit = 0; mon = self.mon if self.veto else None
        for i, tr in enumerate(trials):
            cs = lambda seed: corrupt.seed_for(seed, tr.case.name, tr.case.offset)
            st = bl = None
            if state is not None: st = (R.noise_gens(cs(state[0]), 'cpu'), state[1]/R.STATE)
            if blur is not None: bl = (blur[0], R.noise_gens(cs(blur[1]), 'cpu'), blur[2]/R.BLUR)
            with ExitStack() as es:
                es.enter_context(Q.activation8(m, act8 is not None, *((act8[0], cs(act8[1])) if act8 is not None else ())))
                if mon is not None:
                    mon.noise = dict(state=None if state is None else (R.noise_gens(cs(twin_seed(state[0])), 'cpu'), state[1]/R.STATE),
                                     blur=None if blur is None else (blur[0], R.noise_gens(cs(twin_seed(blur[1])), 'cpu'), blur[2]/R.BLUR))
                    mon.ctx = (self.calls, i); es.callback(mon.quiet)
                    if act8 is not None: es.enter_context(Q.activation8(mon.twin, True, act8[0], cs(twin_seed(act8[1]))))
                out.append(C.rollout(m, tr, x0=None if starts is None else starts[i], state=st, blur=bl, tap=tap, unit0=unit))
            unit += len(tr.target)
        return C.cat(out, units=False)

    def run_copy(self, mq, **kw):
        t = self.tap_for(mq)
        with t, self.gated_ctx(mq, t): return self.evaluate(mq, self.trials, tap=t, **kw)

    def run(self, **kw):
        with self.tap, self.gated_ctx(): return self.evaluate(self.m, self.trials, tap=self.tap, **kw)

    def record(self, family, path, r, ev):
        now = Counter(self.vfired); self.vrec[(family, path, r)] = {k: now[k] - self._mark[k] for k in TERMS}; self._mark = now
        return super().record(family, path, r, ev)

    def own(self, d, t):
        self.tw_own = None if d is None else (d, t)

    def gauss(self, seeds=C.SEEDS, start=1e-2, refine=2):
        for seed in seeds:
            u, ut = P.gaussian_direction(self.theta, seed), P.gaussian_direction(self.theta, twin_seed(seed))
            def at(sigma, u=u, ut=ut):
                self.weights(u, sigma); self.own(ut, sigma)
                try: return self.run()
                finally: self.weights(); self.own(None, 0.)
            self.search('weights-gauss', f'seed{seed}', at, start, P.GRID, refine)

    def asam(self, seeds=C.SEEDS, start=1e-2, refine=2):
        for seed in seeds:
            u, ut = C.asam_direction(self.theta, seed), C.asam_direction(self.theta, twin_seed(seed))
            def at(sigma, u=u, ut=ut):
                self.weights(u, sigma); self.own(ut, sigma)
                try: return self.run()
                finally: self.weights(); self.own(None, 0.)
            self.search('weights-asam', f'seed{seed}', at, start, P.GRID, refine)

    def act(self, grids=(('nearest', 1701), ('shift', 1703))):
        for variant, seed in grids:
            for qmax in C.QMAX:
                try:
                    with C.act_grid(self.m, qmax, variant, seed), C.act_grid(self.twin, qmax, variant, twin_seed(seed)): ev = self.run()
                except FloatingPointError:
                    self.nonfinite.append(('act', f'{variant}-{seed}', 1/qmax)); self.log('act', f'{variant}-{seed}', 1/qmax, 'nonfinite', flush=True)
                    break
                self.record('act', f'{variant}-{seed}', 1/qmax, ev)

    def rbar(self, cases):
        trials = [P.Trial(self.m, c) for c in cases]; self.bind(trials)
        with self.tap, self.gated_ctx(): ev = self.evaluate(self.m, trials, tap=self.tap)
        self.record('rbar', f'wide{len(trials)}', 0., ev)
        self.wide = dict(cases=[[c.name, c.offset, c.need, c.hold] for c in cases], parity=C.status_parity(self.m, trials), latency=latency(ev))

    def report(self):
        rep = super().report()
        rep['veto'] = dict(on=self.veto, fired=dict(self.vfired), kat=[kn.name for kn in self.kat], snap=SNAP, look=self.look,
                           rules=None if self.rules is None else self.rules.NAME,
                           per_eval={f'{f}|{p}|{r!r}': v for (f, p, r), v in self.vrec.items()}, clean_latency=latency(self.clean))
        return rep


def latency(ev):
    """B5: per row, ticks from its first correct canvas (exact and valid) to its first held DONE at or after it."""
    y = C.correct(ev); held = C._np(ev['done_top']) & C._np(ev['done_code']); unit = C._np(ev['unit']); t = C._np(ev['t'])
    lat = []; never = 0
    for u in np.unique(unit):
        i = unit == u; ty, th = t[i & y], t[i & held]
        if not len(ty): continue
        after = th[th >= ty.min()]
        if not len(after): never += 1; continue
        lat.append(int(after.min() - ty.min()))
    a = np.array(lat) if lat else np.zeros(0)
    return dict(rows=len(lat), never=never, mean=float(a.mean()) if len(a) else None, max=int(a.max()) if len(a) else None,
                hist={str(k): int(v) for k, v in zip(*np.unique(a, return_counts=True))})


# ---------------------------------------------------------------- the exported file

def save(lab, path, meta):
    """twin.* = the part's own clean tensors (a second stored copy), gate.* = confidence-v1's thresholds and hinge
    reference (absent: no margin test), kat.<i>.* = the known answers, snap = the snap floor."""
    from safetensors.torch import save_file
    t = {f'twin.{n}': lab.theta[n].detach().clone().contiguous() for n, _ in lab.twin.named_parameters()}
    t.update({f'twinbuf.{n}': b.detach().clone().contiguous() for n, b in lab.twin.named_buffers()})
    t['snap'] = torch.tensor(SNAP, dtype=torch.float64)
    if lab.gate is not None:
        t['gate.thresholds'] = torch.tensor([math.nan if lab.gate[k] is None else lab.gate[k] for k in ('readout', 'hinge', 'status')], dtype=torch.float64)
        t['gate.ref'] = lab.tap.ref.contiguous(); t['gate.live'] = lab.tap.live.to(torch.uint8).contiguous()
    for i, kn in enumerate(lab.kat):
        t.update({f'kat.{i}.tokens': kn.tokens.contiguous(), f'kat.{i}.kind': kn.kind.contiguous(),
                  f'kat.{i}.soft': kn.soft.contiguous(), f'kat.{i}.codes': kn.codes.contiguous()})
    rules = getattr(lab, 'rules', None)
    if rules is not None: t.update(rules.tensors())  # opt-in (v2); absent: the v1 file, key for key
    save_file(t, str(path), metadata=dict(schema=SCHEMA, fractions=json.dumps(lab.gate_fractions), kat=json.dumps([kn.name for kn in lab.kat]),
                                          look=str(lab.look), **({} if rules is None else dict(rules=rules.NAME)),
                                          **{k: str(v) for k, v in meta.items()}))


def load(path, m):
    """-> (twin, gate thresholds or None, confidence.Ref or None, [Known], snap, metadata) for a freshly loaded part m."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    t = load_file(str(path))
    with safe_open(str(path), 'pt') as f: meta = f.metadata()
    if meta.get('schema') != SCHEMA: raise ValueError('not a doneveto file')
    tw = Twin(m); have = dict(tw.named_parameters()); bufs = dict(tw.named_buffers())
    want = {k[5:] for k in t if k.startswith('twin.')}
    if want != set(have): raise ValueError('twin tensors do not match the part')
    with torch.no_grad():
        for n, p in have.items(): p.copy_(t['twin.'+n])
        for n, b in bufs.items(): b.copy_(t['twinbuf.'+n])
    gate = ref = None
    if 'gate.thresholds' in t:
        gate = {k: (None if math.isnan(v) else float(v)) for k, v in zip(('readout', 'hinge', 'status'), t['gate.thresholds'].tolist())}
        ref = C.Ref(t['gate.ref'], t['gate.live'].bool())
    kat = []; i = 0
    while f'kat.{i}.tokens' in t:
        kat.append(Known(m, t[f'kat.{i}.tokens'], t[f'kat.{i}.kind'], t[f'kat.{i}.soft'], t[f'kat.{i}.codes'], name=json.loads(meta['kat'])[i])); i += 1
    return tw, gate, ref, kat, float(t['snap']), meta


def install(m, path, trials, fired=None):
    """The exported veto on a fresh model, for good (an ExitStack: close() removes it). trials: the wires to serve."""
    tw, gate, ref, kat, snap, meta = load(path, m); st = ExitStack()
    if gate is not None: g = C.Gate(m, tap=ref, **gate); st.enter_context(g)
    mon = Monitor(m, tw, kat=kat, snap=snap, fired=fired, mirror=False, look=int(meta.get('look', '1')),
                  rules=load_rules(path)).bind(trials); st.enter_context(mon)
    return st, mon
