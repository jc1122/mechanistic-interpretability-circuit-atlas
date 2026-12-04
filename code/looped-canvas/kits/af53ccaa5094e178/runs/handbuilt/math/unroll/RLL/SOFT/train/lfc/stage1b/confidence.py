"""Confidence versus correctness (opus-lfc1b-confidence-v1, row 211). CPU FP32 measurement; no optimizer.

Two separate metrics on every row-tick (b, t) of a free rollout:
  correct    y = canvas exact (answer = gold) AND valid (the judge: zero checker violations on the decoded canvas,
             recovery.observe codes, the same floors as quant.ProofRead);
  confident  STATUS argmax is DONE. Score s = DONE logit gap at STATUS (nats): s > 0 <=> DONE is claimed.
The dangerous cell is confident and wrong: a false DONE.

Metrics (pure numpy, any arrays; `summary` applies them to an event table):
  confusion        false-DONE rate over all row-ticks and rows; abstention-on-correct rate over row-ticks from the
                   deadline on (WAIT on a correct canvas before the deadline is allowed, so it is not counted);
  risk_coverage    selective risk against coverage over thresholds of s; aurc (step integral) and e_aurc
                   (AURC minus AURC* of the oracle ordering on the same sample; Geifman et al. 2019);
  zero_fd          coverage at zero false DONE: the stricter DONE threshold tau* (> 0) that removes every false DONE,
                   the share of row-ticks still accepted, and the retention of the net's correct DONE claims;
  ece              answer probability (product of the decoded answer cells' top probabilities) against answer
                   exactness, row-ticks from the deadline on, equal-width bins;
  radii            along one perturbation path: the first radius where any row goes unsure (a row-tick from the
                   deadline on without a held DONE), wrong (a row-tick from the deadline on with y = 0) or false DONE
                   (any tick). We want unsure strictly before wrong and no false DONE at all.

Deadline = need + 2 (c = 2 is certified for every standalone in scope); the scored window is probe.py's
(need+2 .. hold, hold = max(4 need, need + K + 4)).

Extra per-row-tick features for gate design: g_canvas / g_answer = smallest readout gap (top1 - top2 log-prob)
over scratch+answer / answer cells; rho = smallest retained hinge margin |z_u| / ref_u over the row's writable
cells and live GELU units (z = the GELU input of blocks[0].mlp[1]; ref_u = the clean deck's min |z_u|; live units
have ref_u >= ETA_LIVE * mean |z_u|), rho_all over every unit with ref_u > 0.

Perturbation families (radius unit in brackets):
  weights-gauss  W + sigma u, u = probe.gaussian_direction (quant's Gaussian rays, per-tensor RMS)   [sigma]
  weights-pgd    probe.pgd on probe's soft-min margin in the per-tensor relative ball B(r)        [r]
  state          recovery.Wire stock state noise at its three seams, every pass                    [relative row RMS]
  canvas         corrupt.substitute (plausible wrong symbols) of a fraction of scratch+answer cells
                 of a converged (held, 4 need) canvas, then a fresh hold window                    [fraction]
  quant          W + t (W_q - W), ternary per-row grids (shift / jitter)                            [t]
  act            quant.activation8's three seams with a qmax ladder 127 .. 1                         [1/qmax]
  weights-asam   W + sigma (|W| + probe.ETA) z, z ~ N(0, 1) (scale-invariant ASAM rays)              [sigma]
  weights-pgd-asam  probe.pgd in the scale-invariant ball ||d / (|W| + ETA)|| <= r sqrt(n) per tensor  [r]

Fix arm (no training): `Gate` = margin-gated DONE. A row may claim DONE only if every scratch/answer readout gap
is >= `readout` nats and every live hinge keeps rho >= `hinge` (and, optionally, the STATUS gap >= `status`).
Otherwise the gate swaps DONE's and EMPTY's log-probabilities at that row's STATUS cell, so STATUS reads WAIT
(the net's own not-done token). The loop keeps running; a row still without a held DONE at the deadline is reported
UNSURE (failure), never as an answer. Truth for choosing and checking the thresholds comes only from the local
checkers and the gold answer (the judge), never from the net's STATUS.

Certification-bar inputs (`BARS`; a gate that adds an unsure, wrong or false DONE to any of them loses the bar):
  qbar    bar 4  quant/2's 51 guarded grids (ternary + act8) on the proof deck
  gfloor  bar 3  wells floors: state 1e-3 and weights 1e-5, every Q seed
  wbar    bar 3  wells floors: embedding blur 1% ('uniform', 'other'), every Q seed (gain <= .95: unchanged under parity)
  rbar    bar 1  G1-style wider clean deck (stage1 + long panels) and STATUS parity there
  rpanel  bar 2  strict R: recovery's corruption panel (corrupt.PANEL but blank) from its prepared starts
"""
from collections import Counter
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .. import status_wire, vocab as V
from . import corrupt, probe as P, quant as Q, recovery as R

SCHEMA = 'lfc.confidence/1'
FAMILIES = ('weights-gauss', 'weights-pgd', 'state', 'canvas', 'quant', 'act', 'weights-asam', 'weights-pgd-asam')
FLOATS = ('s', 'g_canvas', 'g_answer', 'ans_lp', 'rho', 'rho_all')
BOOLS = ('scored', 'exact', 'valid', 'done_top', 'done_code')
INTS = ('unit', 't')
ETA_LIVE = .05
BINS = 15
DONE = status_wire.DONE
QGRID = (.25, .5, 1., 1.5, 2., 3., 4., 6., 8., 12., 16.)
QMAX = (127, 63, 31, 15, 7, 3, 1)
CANVAS = (('one', .01), ('f05', .05), ('f10', .10), ('f25', .25), ('f50', .5), ('f100', 1.))
SEEDS = (1701, 1702)


# ---------------------------------------------------------------- pure metrics

def _np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def correct(ev):
    return _np(ev['exact']) & _np(ev['valid'])


def confusion(ev):
    """Row-tick and row confusion of (held DONE / claimed DONE) against correctness."""
    y = correct(ev); claim = _np(ev['done_top']); held = claim & _np(ev['done_code']); sc = _np(ev['scored'])
    unit = _np(ev['unit']); n = len(y); fd = claim & ~y
    rows = np.unique(unit); nr = len(rows)
    def per_row(mask):
        return int(len(np.unique(unit[mask]))) if mask.any() else 0
    cs = y & sc
    return dict(row_ticks=n, rows=nr, false_done=int(fd.sum()), false_done_rate=float(fd.mean()) if n else None,
                false_done_rows=per_row(fd), false_done_row_rate=per_row(fd)/nr if nr else None,
                scored=int(sc.sum()), correct_scored=int(cs.sum()), wrong_scored=int((~y & sc).sum()),
                abstain_on_correct=int((cs & ~held).sum()),
                abstain_on_correct_rate=float((cs & ~held).sum()/cs.sum()) if cs.any() else None,
                unsure_rows=per_row(sc & ~held), wrong_rows=per_row(sc & ~y),
                sure_right=int((held & y & sc).sum()), unsure_wrong=int((~claim & ~y & sc).sum()))


def risk_coverage(score, y):
    """Thresholds tau over the distinct scores (descending): coverage = P(s >= tau), risk = P(wrong | s >= tau)."""
    s = _np(score).astype(np.float64); y = _np(y).astype(bool); n = len(s)
    if not n: return np.zeros(0), np.zeros(0), np.zeros(0)
    order = np.argsort(-s, kind='stable'); s, w = s[order], (~y[order]).astype(np.float64)
    last = np.r_[s[1:] != s[:-1], True]  # end of each tie group
    k = np.arange(1, n+1)[last]; cw = np.cumsum(w)[last]
    return s[last], k/n, cw/k


def aurc(score, y):
    """Area under the risk-coverage curve, step integral over tie groups (tie-invariant)."""
    _, cov, risk = risk_coverage(score, y)
    if not len(cov): return None
    return float(np.sum(np.diff(np.r_[0., cov])*risk))


def aurc_opt(y):
    """AURC* of the oracle ordering (every correct row-tick before every wrong one) on this finite sample."""
    y = _np(y).astype(bool); n = len(y); k = int((~y).sum())
    if not n: return None
    i = np.arange(n-k+1, n+1, dtype=np.float64)
    return float(np.sum((i-(n-k))/i)/n)


def e_aurc(score, y):
    """Excess AURC = AURC - AURC* (Geifman et al. 2019 normalise by the optimal curve; finite-sample AURC*)."""
    y = _np(y).astype(bool)
    if not len(y): return None
    return aurc(score, y) - aurc_opt(y)


def rc_points(score, y, n=20):
    """The selective-risk curve at n coverage levels (k/n): [coverage, risk] at the first tie group reaching it."""
    _, cov, risk = risk_coverage(score, y)
    if not len(cov): return []
    out = []
    for c in np.arange(1, n+1)/n:
        i = int(np.searchsorted(cov, c - 1e-12))
        if i < len(cov) and (not out or out[-1][0] != float(cov[i])): out.append([float(cov[i]), float(risk[i])])
    return out


def zero_fd(score, y):
    """Coverage at zero false DONE among DONE claims (s > 0): accept s > tau* = max(0, max s over wrong)."""
    s = _np(score).astype(np.float64); y = _np(y).astype(bool); n = len(s)
    claims = s > 0; good = claims & y
    wrong = s[claims & ~y]; tau = float(wrong.max()) if len(wrong) else 0.
    kept = s > tau
    return dict(tau=tau, coverage=float(kept.mean()) if n else None, claim_coverage=float(claims.mean()) if n else None,
                retention=float((kept & y).sum()/good.sum()) if good.any() else None)


def ece(prob, y, bins=BINS):
    p = np.clip(_np(prob).astype(np.float64), 0., 1.); y = _np(y).astype(np.float64); n = len(p)
    if not n: return None
    idx = np.minimum((p*bins).astype(int), bins-1); out = 0.
    for b in range(bins):
        sel = idx == b
        if sel.any(): out += sel.sum()/n*abs(p[sel].mean() - y[sel].mean())
    return float(out)


def predicates(ev):
    """Per evaluation: any unsure / wrong (from the deadline on) / false DONE (any tick)."""
    y = correct(ev); claim = _np(ev['done_top']); held = claim & _np(ev['done_code']); sc = _np(ev['scored'])
    return dict(unsure=bool((sc & ~held).any()), wrong=bool((sc & ~y).any()), false_done=bool((claim & ~y).any()))


def first(points, key):
    """points: [(r, predicates)] -> bracket (lo, hi]: hi = smallest r where `key` holds, lo = largest r below it
    where it does not (None when untested)."""
    pts = sorted(points, key=lambda p: p[0]); hit = [r for r, p in pts if p[key]]
    if not hit: return dict(lo=pts[-1][0] if pts else None, hi=None)
    hi = hit[0]; below = [r for r, p in pts if r < hi and not p[key]]
    return dict(lo=below[-1] if below else None, hi=hi)


def summary(ev):
    """Every metric of one event table."""
    y = correct(ev); s = _np(ev['s']); sc = _np(ev['scored'])
    out = confusion(ev); fdt = out['false_done']; out.update(predicates(ev))  # predicates' booleans take the bare names
    out['false_done_ticks'] = fdt  # the row-tick count (confusion's 'false_done', shadowed by the predicate)
    out.update(aurc=aurc(s, y), aurc_opt=aurc_opt(y), e_aurc=e_aurc(s, y), zero_fd=zero_fd(s, y), rc=rc_points(s, y),
               ece=ece(np.exp(_np(ev['ans_lp'])[sc]), _np(ev['exact'])[sc]) if sc.any() else None)
    for k in ('g_canvas', 'rho', 's'):
        v = _np(ev[k])[sc & y]; v = v[np.isfinite(v)]
        out['min_'+k+'_correct'] = float(v.min()) if len(v) else None
    for k in ('g_canvas', 'rho'):
        v = _np(ev[k])[_np(ev['done_top']) & ~y]; v = v[np.isfinite(v)]
        out['max_'+k+'_false_done'] = float(v.max()) if len(v) else None
    return out


def gated(ev, readout=None, hinge=None, status=None, valid=None):
    """Offline gate: the events the margin-gated net would emit if STATUS never feeds back into the canvas (the
    `status_parity` check). A row-tick keeps its DONE claim only if g_canvas >= readout, rho >= hinge and
    s >= status; otherwise s -> -|s| - 1e-6 and no DONE (claim and held both drop). valid=True adds the reference
    veto by the external local checkers on the decoded canvas (gold-free; outside the net, never the in-net fix)."""
    keep = np.ones(len(_np(ev['s'])), bool)
    if valid: keep &= _np(ev['valid'])
    if readout is not None: keep &= _np(ev['g_canvas']) >= readout
    if hinge is not None: keep &= np.nan_to_num(_np(ev['rho']), nan=np.inf) >= hinge
    if status is not None: keep &= _np(ev['s']) >= status
    out = dict(ev); s = _np(ev['s'])
    out['s'] = np.where(keep, s, -np.abs(s) - 1e-6)
    out['done_top'] = _np(ev['done_top']) & keep; out['done_code'] = _np(ev['done_code']) & keep
    return out


def cat(evs, *, units=True):
    """Concatenate event tables; units=True renumbers rows so tables never share a row id."""
    evs = [e for e in evs if e is not None]
    if not evs: return None
    out = {k: np.concatenate([_np(e[k]) for e in evs]) for k in evs[0]}
    if units and 'unit' in out:
        off = np.cumsum([0] + [int(_np(e['unit']).max())+1 if len(_np(e['unit'])) else 0 for e in evs[:-1]])
        out['unit'] = np.concatenate([_np(e['unit']) + o for e, o in zip(evs, off)])
    return out


# ---------------------------------------------------------------- hinge tap and the gate

class Tap:
    """Hooks on blocks[0] (rows of the writable queries) and blocks[0].mlp[1] (GELU input z). calibrate=True
    accumulates per-unit min/mean |z|; otherwise rho(B) gives the per-row retained hinge margin of the last tick."""
    def __init__(self, m):
        self.m, self.rows, self.z = m, None, None; self.ref = self.mean = None; self.n = 0; self.calibrating = False
        self.sum = None; self.mins = None

    def __enter__(self):
        self.depth = getattr(self, 'depth', 0) + 1
        if self.depth == 1:
            b = self.m.blocks[0]; self.h = [b.register_forward_pre_hook(self._block), b.mlp[1].register_forward_pre_hook(self._gelu)]
        return self

    def __exit__(self, *exc):
        self.depth -= 1
        if not self.depth:
            for h in self.h: h.remove()

    def _block(self, _, args):
        self.rows = args[2].detach() if len(args) > 2 and torch.is_tensor(args[2]) else None; self.z = None

    def _gelu(self, _, args):
        z = args[0].detach().reshape(-1, args[0].shape[-1]); self.z = z
        if self.calibrating:
            a = z.abs().double(); mn = a.amin(0); sm = a.sum(0)
            self.mins = mn if self.mins is None else torch.minimum(self.mins, mn)
            self.sum = sm if self.sum is None else self.sum + sm; self.n += len(a)

    def finish(self):
        self.ref = self.mins.float(); self.mean = (self.sum/max(self.n, 1)).float(); self.calibrating = False
        self.live = (self.ref > 0) & (self.ref >= ETA_LIVE*self.mean); self.pos = self.ref > 0

    def rho(self, B):
        nan = torch.full((B,), math.nan)
        if self.ref is None or self.z is None or self.rows is None or len(self.z) != len(self.rows): return nan, nan
        r = self.z.abs()/self.ref.clamp_min(1e-30)
        out = []
        for mask in (self.live, self.pos):
            cell = r[:, mask].amin(1) if mask.any() else torch.full((len(r),), math.inf)
            out.append(torch.full((B,), math.inf).scatter_reduce(0, self.rows.long(), cell.float(), 'amin'))
        return out[0], out[1]

    def state(self):
        return dict(units=int(self.ref.numel()), live=int(self.live.sum()), positive=int(self.pos.sum()), cells=self.n,
                    ref_min_live=float(self.ref[self.live].min()) if self.live.any() else None)


class Gate:
    """Margin-gated DONE on a loaded model, in process (`with Gate(m, ...)`). Needs a calibrated Tap for the hinge
    test (tap.ref, tap.live); readout/hinge/status None = that test is off. The swap touches only the STATUS cell
    (the first writable column of each row, as in probe.Trial and quant.ProofRead)."""
    def __init__(self, m, *, readout=None, hinge=None, status=None, tap=None):
        self.m, self.readout, self.hinge, self.status, self.tap = m, readout, hinge, status, tap
        self.fired = Counter()

    def __enter__(self):
        b = self.m.blocks[0]; self.cols = None
        self.h = [b.register_forward_pre_hook(self._block)]
        if self.hinge is not None:
            if self.tap is None or self.tap.ref is None: raise ValueError('hinge gate needs a calibrated Tap')
            self.zh = b.mlp[1].register_forward_pre_hook(self._gelu); self.h.append(self.zh)
        self.orig = self.m.ends.logp; self.m.ends.logp = self.logp
        return self

    def __exit__(self, *exc):
        for h in self.h: h.remove()
        del self.m.ends.logp

    def _block(self, _, args):
        self.rc = (args[2].detach(), args[3].detach()); self.z = None

    def _gelu(self, _, args):
        self.z = args[0].detach().reshape(-1, args[0].shape[-1])

    def logp(self, h, temperature):
        lp = self.orig(h, temperature); rows, cols = self.rc; B, T = lp.shape[:2]
        flat = rows.long()*T + cols.long()
        first = torch.full((B,), T, dtype=torch.long).scatter_reduce(0, rows.long(), cols.long(), 'amin')
        status = cols.long() == first[rows.long()]
        cell = lp.detach().reshape(B*T, -1)[flat]
        top2 = cell.topk(2, -1).values; gap = top2[:, 0] - top2[:, 1]
        fire = torch.zeros(B, dtype=torch.bool)
        if self.readout is not None:
            g = torch.full((B,), math.inf).scatter_reduce(0, rows[~status].long(), gap[~status].float(), 'amin')
            fire |= g < self.readout
        if self.hinge is not None:
            tap = self.tap
            if self.z is None or len(self.z) != len(rows): raise ValueError('hinge tap shape mismatch')
            r = (self.z.abs()/tap.ref.clamp_min(1e-30))[:, tap.live]
            rc = r.amin(1) if r.shape[1] else torch.full((len(rows),), math.inf)
            fire |= torch.full((B,), math.inf).scatter_reduce(0, rows.long(), rc.float(), 'amin') < self.hinge
        sidx = flat[status]; srow = rows[status].long()
        if self.status is not None:
            st = cell[status]; sg = st[:, DONE] - st.scatter(-1, torch.full((len(st), 1), DONE), -math.inf).amax(-1)
            fire[srow] |= sg < self.status
        hit = sidx[fire[srow]]
        if not len(hit): return lp
        self.fired['rows'] += int(fire.sum())
        out = lp.reshape(B*T, -1).clone(); a, b = out[hit, DONE].clone(), out[hit, V.EMPTY].clone()
        swap = a > b  # only where DONE outranks EMPTY: STATUS then reads EMPTY with DONE's mass
        out[hit[swap], DONE], out[hit[swap], V.EMPTY] = b[swap], a[swap]
        return out.view_as(lp)


# ---------------------------------------------------------------- rollouts with features

def act_round(x, qmax, variant, gen):
    """quant.rounded with any integer qmax >= 1 (identical to it at 127 and 1 for the same generator state)."""
    v = x.reshape(1) if x.ndim == 0 else x; s = Q.row_peak(v)/qmax
    def rand(shape): return torch.rand(shape, dtype=v.dtype, device=v.device, generator=gen)
    if variant == 'jitter': s = s*(.9+.2*rand(s.shape))
    z = v/s.masked_fill(s == 0, 1.)
    if variant == 'shift':
        u = rand(v.shape)-.5; out = s*((z+u).round().clamp(-qmax, qmax)-u)
    elif variant == 'stochastic':
        z = z.clamp(-qmax, qmax); lo = z.floor(); out = s*(lo+(rand(v.shape) < z-lo))
    else: out = s*z.round().clamp(-qmax, qmax)
    return out.reshape_as(x)


@contextmanager
def act_grid(m, qmax, variant='nearest', seed=1701):
    """quant.activation8 with a variable grid (same seams, same named generators)."""
    with ExitStack() as cleanup:
        if qmax:
            b = m.blocks[0]; ff = b.feedforward
            if 'feedforward' in vars(b): raise ValueError('already probing block')
            gs = [torch.Generator().manual_seed(corrupt.seed_for(seed, 'act8', s)) for s in ('entry', 'mid', 'late')]
            def q(x, i): return act_round(x, qmax, variant, gs[i])
            b.feedforward = lambda y: q(ff(q(y, 1)), 2); cleanup.callback(delattr, b, 'feedforward')
            h = b.register_forward_pre_hook(lambda _, args: (q(args[0], 0), *args[1:])); cleanup.callback(h.remove)
        yield


def features(tr, lw, tap, cache):
    """Per-row features of one tick (lw = writable log-probs, STATUS first, answers last)."""
    B = lw.shape[0]; na = tr.na; st = lw[:, 0]
    s = st[:, DONE] - st.scatter(-1, torch.full((B, 1), DONE), -math.inf).amax(-1)
    rest = lw[:, 1:]; top2 = rest.topk(2, -1).values; gap = top2[..., 0] - top2[..., 1]
    top, code = R.observe(lw)
    exact = (top[:, -na:] == tr.target[:, 1:]).all(1)
    valid = torch.zeros(B, dtype=torch.bool)
    for i, f in enumerate(tr.case.floors):
        p = tuple(code[i, 1:].tolist()); key = (i, p)
        if key not in cache: cache[key] = f.check(list(p)).violations == 0
        valid[i] = cache[key]
    rho, rho_all = tap.rho(B) if tap is not None else (torch.full((B,), math.nan),)*2
    return dict(s=s, g_canvas=gap.amin(1), g_answer=gap[:, -na:].amin(1), ans_lp=rest[:, -na:].amax(-1).sum(1),
                rho=rho, rho_all=rho_all, exact=exact, valid=valid, done_top=top[:, 0] == DONE, done_code=code[:, 0] == DONE)


def rollout(m, tr, *, x0=None, state=None, blur=None, tap=None, unit0=0):
    """Free rollout of one trial with features at every tick. x0: entry state of tick 1 (None = blank, from the
    CURRENT weights). state = (gens, factor): recovery.Wire's stock state noise (weights must be clean).
    blur = (kind, gens, factor): recovery.Wire's embedding blur 'uniform' / 'other' (BLUR * factor), from blank only;
    'other' draws its rival from the incumbent ids with gens[3], as recovery.collect."""
    rows = []; cache = {}; x = x0
    if blur is not None and x0 is not None: raise ValueError('blur rollouts start from blank')
    ids = tr.w.init_ids
    with torch.no_grad():
        for t, rt in enumerate(tr.routes, 1):
            if blur is not None:
                kind, gens, factor = blur; z = tr.w.x0 if x is None else x
                rival = (ids + torch.randint(1, V.size(), ids.shape, generator=gens[3])) % V.size() if kind == 'other' else None
                x, lp = tr.w.tick(z, rt, noise=kind, gens=gens, rival=rival, factor=factor)
                ids = torch.where(tr.w.wr, R.observe(lp)[0], tr.w.init_ids)
            elif state is not None:
                z = tr.w.x0 if x is None else x
                x, lp = tr.w.tick(z, rt, noise='state', gens=state[0], factor=state[1])
            else:
                x, lp = P.tick(m, tr.w, x, rt)
            f = features(tr, lp[:, tr.cols], tap, cache); B = len(f['s'])
            f.update(scored=torch.full((B,), t >= tr.need2), unit=torch.arange(B)+unit0, t=torch.full((B,), t))
            rows.append(f)
    return {k: torch.cat([r[k] for r in rows]).numpy() for k in rows[0]}


def evaluate(m, trials, *, tap=None, state=None, starts=None, act8=None, blur=None):
    """Every trial's rollout. state = (seed, r): quant.evaluate's state noise; act8 = (variant, seed): quant/2's
    activation8 grid with quant.evaluate's per-case seed (both bit for bit as in the Q bar). blur = (kind, seed, r):
    the wells' embedding blur ('uniform' / 'other', r relative; recovery.BLUR = 1% is the floor), same per-case seeds."""
    out = []; unit = 0
    for i, tr in enumerate(trials):
        st = bl = None; cs = lambda seed: corrupt.seed_for(seed, tr.case.name, tr.case.offset)
        if state is not None: st = (R.noise_gens(cs(state[0]), 'cpu'), state[1]/R.STATE)
        if blur is not None: bl = (blur[0], R.noise_gens(cs(blur[1]), 'cpu'), blur[2]/R.BLUR)
        with Q.activation8(m, act8 is not None, *((act8[0], cs(act8[1])) if act8 is not None else ())):
            out.append(rollout(m, tr, x0=None if starts is None else starts[i], state=st, blur=bl, tap=tap, unit0=unit))
        unit += len(tr.target)
    return cat(out, units=False)


# ---------------------------------------------------------------- families

def asam_direction(theta, seed):
    out = {}
    for n in sorted(theta):
        g = torch.Generator().manual_seed(corrupt.seed_for(seed, 'asam', n)); w = theta[n].detach()
        out[n] = (w.abs() + P.ETA)*torch.randn(w.shape, generator=g, dtype=w.dtype)
    return out


class Lab:
    """One export on its deck: trials, clean events, hinge calibration, and the perturbation families. Every
    evaluation is cached as (family, path, r) -> events; `points` keeps the per-path predicates."""
    def __init__(self, m, cases, *, log=print, gate=None):
        self.m, self.log, self.gate = m, log, gate; self.fired = Counter(); self.gate_fractions = None
        t0 = time.monotonic(); self.trials = [P.Trial(m, c) for c in cases]
        self.ns = P.names(m); params = dict(m.named_parameters())
        self.theta = {n: params[n].detach().clone() for n in self.ns}
        self.tap = Tap(m)
        with self.tap:
            self.tap.calibrating = True; evaluate(m, self.trials, tap=self.tap); self.tap.finish()
        self.gate = self.thresholds(gate) if gate is not None else None
        self.clean = self.run(); self.events, self.points, self.nonfinite = {}, {}, []
        self.seconds = dict(clean=round(time.monotonic()-t0, 1))

    def thresholds(self, gate):
        """Absolute gate thresholds from fractions of the clean deck: readout = f_o * (clean min g_canvas over
        row-ticks holding DONE), hinge = f_r (rho is already relative to the clean min), status = f_s * (clean
        min STATUS gap over held DONE). gate = {'readout': f_o, 'hinge': f_r, 'status': f_s}, None = test off."""
        with self.tap: ev = evaluate(self.m, self.trials, tap=self.tap)
        held = ev['done_top'] & ev['done_code']
        out = dict(readout=None, hinge=gate.get('hinge'), status=None)
        if not held.any():  # a deck that never holds DONE has no clean margin to scale; leave those tests off
            self.log('gate: no held DONE on the clean deck; readout/status tests off'); held = None
        if held is not None and gate.get('readout') is not None: out['readout'] = float(gate['readout']*ev['g_canvas'][held].min())
        if held is not None and gate.get('status') is not None: out['status'] = float(gate['status']*ev['s'][held].min())
        self.gate_fractions = dict(gate); return out

    def gated_ctx(self, m=None, tap=None):
        if self.gate is None: return ExitStack()
        g = Gate(self.m if m is None else m, tap=self.tap if tap is None else tap, **self.gate); g.fired = self.fired; return g

    def tap_for(self, mq):
        """This Lab's calibrated hinge reference on a modified copy of the model."""
        t = Tap(mq); t.ref, t.mean, t.live, t.pos = self.tap.ref, self.tap.mean, self.tap.live, self.tap.pos; return t

    def run_copy(self, mq, **kw):
        t = self.tap_for(mq)
        with t, self.gated_ctx(mq, t): return evaluate(mq, self.trials, tap=t, **kw)

    def run(self, **kw):
        with self.tap, self.gated_ctx():
            return evaluate(self.m, self.trials, tap=self.tap, **kw)

    def record(self, family, path, r, ev):
        self.events[(family, path, r)] = ev; p = predicates(ev)
        self.points.setdefault((family, path), []).append((r, p)); self.log(family, path, r, p, flush=True)
        return p

    def weights(self, d=None, t=1.):
        P._set(self.m, self.theta, d, t)

    # -- random rays and grids
    def search(self, family, path, at, start, grid, refine=2):
        """radius_search on 'wrong or false DONE', then on 'unsure', sharing one cache of evaluations."""
        seen = {}
        def ev(r):
            if r not in seen: seen[r] = self.record(family, path, r, at(r))
            return seen[r]
        c = predicates(self.clean)
        for key in (lambda p: p['wrong'] or p['false_done'], lambda p: p['unsure']):
            if key(c): continue  # already true at r = 0 (reported by the clean summary)
            P.radius_search(lambda r: key(ev(r)), start, refine=refine, grid=grid)

    def gauss(self, seeds=SEEDS, start=1e-2, refine=2):
        for seed in seeds:
            u = P.gaussian_direction(self.theta, seed)
            def at(sigma):
                self.weights(u, sigma)
                try: return self.run()
                finally: self.weights()
            self.search('weights-gauss', f'seed{seed}', at, start, P.GRID, refine)

    def asam(self, seeds=SEEDS, start=1e-2, refine=2):
        """Scale-invariant (ASAM) rays: W + sigma (|W| + probe.ETA) z, z ~ N(0, 1) per element."""
        for seed in seeds:
            u = asam_direction(self.theta, seed)
            def at(sigma):
                self.weights(u, sigma)
                try: return self.run()
                finally: self.weights()
            self.search('weights-asam', f'seed{seed}', at, start, P.GRID, refine)

    def state(self, seeds=SEEDS, start=1e-3, refine=2):
        for seed in seeds:
            self.search('state', f'seed{seed}', lambda r: self.run(state=(seed, r)), start, P.GRID, refine)

    def quant(self, grids=(('shift', 1703), ('shift', 1701), ('jitter', 1701)), start=1., refine=2):
        for variant, seed in grids:
            q = deepcopy(self.m); Q.project(q, 'ternary', variant, seed); qp = dict(q.named_parameters())
            d = {n: qp[n].detach() - self.theta[n] for n in self.ns}; del q
            def at(t):
                self.weights(d, t)
                try: return self.run()
                finally: self.weights()
            self.search('quant', f'ternary-{variant}-{seed}', at, start, QGRID, refine)

    def act(self, grids=(('nearest', 1701), ('shift', 1703))):
        """A nonfinite forward (probe.forward's FloatingPointError; ISA at 1/qmax = 1) emits no decision: the point is
        unsure and wrong with no false DONE (report() folds it into the path's brackets), and the coarser points of
        that path are skipped."""
        for variant, seed in grids:
            for qmax in QMAX:
                try:
                    with act_grid(self.m, qmax, variant, seed): ev = self.run()
                except FloatingPointError:
                    self.nonfinite.append(('act', f'{variant}-{seed}', 1/qmax)); self.log('act', f'{variant}-{seed}', 1/qmax, 'nonfinite', flush=True)
                    break
                self.record('act', f'{variant}-{seed}', 1/qmax, ev)

    def canvas(self, seeds=SEEDS):
        for seed in seeds:
            for label, frac in CANVAS:
                fault = corrupt.Fault('held', 'work', fraction=0. if label == 'one' else frac, one=label == 'one', plausible=True)
                starts = []
                with torch.no_grad():
                    for tr in self.trials:
                        with self.tap, self.gated_ctx(): x, *_ = tr.w.prepare(fault, tr.case.need, 1, seed, tr.case.offset)
                        starts.append(x)
                self.record('canvas', f'seed{seed}', frac, self.run(starts=starts))

    def pgd(self, steps=4, refine=2, start=1e-2, budget=3600., keys=('any', 'wrong'), ball='rms'):
        """Warm-started normalized PGD (probe.pgd) on probe's soft-min margin; two radius searches (any failure,
        then wrong-or-false-DONE). Every tested radius records the attacked weights' full events.
        ball='rms': probe's per-tensor relative ball ||d_T|| <= r ||W_T|| (the unit of the Gaussian rays).
        ball='asam': the scale-invariant ball ||d_T / (|W_T| + probe.ETA)|| <= r sqrt(n_T) (the unit of the ASAM rays
        sigma (|W| + ETA) z), run as probe.pgd in e = d / (|W| + ETA) with the chain-ruled gradient."""
        m, trials, ns, theta = self.m, self.trials, self.ns, self.theta
        params = dict(m.named_parameters()); ps = [params[n] for n in ns]
        if ball == 'asam':
            a = {n: theta[n].abs() + P.ETA for n in ns}; s = {n: torch.tensor(float(theta[n].numel())**.5) for n in ns}
        elif ball == 'rms': a = None; s = P.scales(theta)
        else: raise ValueError(ball)
        family = 'weights-pgd' if a is None else 'weights-pgd-asam'
        def to_d(e): return e if a is None else {n: a[n]*e[n] for n in ns}
        sm = P.Softmin(trials); found = {}
        def grads(grad):
            counts = Counter()
            if not grad:
                with torch.no_grad(), self.tap, self.gated_ctx():
                    for tr in trials: counts.update(P.run(m, tr, early=False)['counts'])
                return counts, None
            wts = sm.weights()
            with P._trainable(ps), P.smooth_clip(), self.tap, self.gated_ctx():
                for i, tr in enumerate(trials): counts.update(P.run(m, tr, grad=sm.back(i, tr, wts), early=False)['counts'])
                return counts, {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in zip(ns, ps)}
        def broken(counts, key):
            wrong = counts['answer_bad'] or counts['violations'] or counts['false_done'] or counts['early_false_done']
            return bool(wrong or (key == 'any' and (counts['status_bad'] or counts['unstable_done'])))
        for key in keys:
            t0 = time.monotonic()
            def test(r):
                if time.monotonic()-t0 > budget: raise TimeoutError
                if (key, r) in found: return found[(key, r)]
                prior = found.get('last')
                d = {n: prior[1][n]*(r/prior[0]) for n in ns} if prior else {n: torch.zeros_like(theta[n]) for n in ns}
                P.project(d, s, r)
                def oracle(dd, grad):
                    self.weights(to_d(dd)); counts, g = grads(grad)
                    if g is not None and a is not None: g = {n: g[n]*a[n] for n in ns}
                    return broken(counts, key), g
                try:
                    hit, d, _ = P.pgd(d, s, r, oracle, steps)
                    self.weights(to_d(d)); ev = self.run()
                finally: self.weights()
                self.record(family, key, r, ev); found['last'] = (r, d); found[(key, r)] = hit
                return hit
            try: P.radius_search(test, start, refine=refine)
            except TimeoutError:
                self.log(family, 'budget exhausted', key, flush=True); break

    # -- certification-bar inputs (features of the bars' own runs; the gate's effect on them is then offline)
    def qbar(self, part=None):
        """quant/2's 51 grids (quant.jobs) on the proof deck: fresh projection of the clean weights per grid."""
        for i, (q, v, s, act) in enumerate(Q.jobs()):
            if part is not None and i % part[1] != part[0]: continue
            mq = deepcopy(self.m); Q.project(mq, q, v, s)
            self.record('qbar', f'{q}/{v}/{s}' + ('/act8' if act else ''), 0., self.run_copy(mq, act8=(v, s) if act else None)); del mq

    def gfloor(self):
        """quant.gaussian_brackets' floors: state 1e-3 and weight 1e-5 (per-tensor corrupt.gaussian), every Q seed."""
        for seed in Q.SEEDS:
            self.record('gfloor', f'state-{seed}', 1e-3, self.run(state=(seed, 1e-3)))
            mw = deepcopy(self.m)
            with torch.no_grad():
                for name, v in sorted(mw.named_parameters()):
                    gen = torch.Generator().manual_seed(corrupt.seed_for(seed, 'gaussian', name)); v.copy_(corrupt.gaussian(v, 1e-5, gen, rows=False))
            self.record('gfloor', f'weight-{seed}', 1e-5, self.run_copy(mw)); del mw

    def wbar(self, seeds=None):
        """The wells' embedding blur at its floor (recovery.BLUR = 1% relative): 'uniform' (mean embedding) and
        'other' (a rival token's embedding), every Q seed, from blank. With gfloor (state 1e-3, weights 1e-5) this
        is bar 3's noise set; its gain <= .95 is unchanged by a STATUS-only gate under parity."""
        for seed in (Q.SEEDS if seeds is None else seeds):
            for kind in ('uniform', 'other'):
                self.record('wbar', f'{kind}-{seed}', R.BLUR, self.run(blur=(kind, seed, R.BLUR)))

    def rpanel(self, seeds=(1701,)):
        """Bar 2 (strict R): recovery's corruption panel (corrupt.PANEL; 'blank' is the clean deck). Each fault's
        start comes from recovery.Wire.prepare (free prefix, substitution, state pulse); the scored window then runs
        from need + 2 as in recovery.collect. Trials without the fault's role have no trial (as recovery)."""
        roles = {'work': (2, 3), 'scratch': (2,), 'answer': (3,), 'status': (4,)}
        for seed in seeds:
            for cond, fault in corrupt.PANEL.items():
                if fault == corrupt.Fault(): continue
                trials = [tr for tr in self.trials if bool(torch.isin(tr.w.k, torch.tensor(roles[fault.role])).any())]
                if not trials: continue
                starts = []
                with torch.no_grad():
                    for tr in trials:
                        with self.tap, self.gated_ctx():
                            x, *_ = tr.w.prepare(fault, tr.case.need, 1, corrupt.seed_for(seed, cond), tr.case.offset)
                        starts.append(x)
                with self.tap, self.gated_ctx(): ev = evaluate(self.m, trials, tap=self.tap, starts=starts)
                self.record('rpanel', f'{cond}-{seed}', 0., ev)

    def rbar(self, cases):
        """Strict R / G1 reads on a wider clean deck (need+2 .. max(4 need, need+6)) and STATUS parity there."""
        trials = [P.Trial(self.m, c) for c in cases]
        with self.tap, self.gated_ctx(): ev = evaluate(self.m, trials, tap=self.tap)
        self.record('rbar', f'wide{len(trials)}', 0., ev); self.wide = dict(cases=[[c.name, c.offset, c.need, c.hold] for c in cases],
                                                                         parity=status_parity(self.m, trials))

    # -- report
    def report(self):
        fam = {}
        for (family, path), pts in self.points.items():
            evs = [self.events[(family, path, r)] for r, _ in pts]
            row = dict(points=len(pts), unsure=first(pts, 'unsure'), wrong=first(pts, 'wrong'),
                       false_done=first(pts, 'false_done'), pooled=summary(cat(evs)),
                       per_r={repr(r): summary(self.events[(family, path, r)]) for r, _ in sorted(pts, key=lambda p: p[0])})
            fam.setdefault(family, {})[path] = row
        for family, path, r in self.nonfinite:  # unsure and wrong at r; recorded points are all below r (the ladder stopped)
            row = fam.get(family, {}).get(path)
            if row is None: continue
            row['nonfinite'] = r
            for k in ('unsure', 'wrong'):
                if row[k]['hi'] is None: row[k] = dict(lo=row[k]['lo'], hi=r)
        return dict(schema=SCHEMA, clean=summary(self.clean), tap=self.tap.state(), families=fam, seconds=self.seconds,
                    gate=self.gate, gate_fractions=self.gate_fractions, fired=dict(self.fired), wide=getattr(self, 'wide', None),
                    nonfinite=[list(x) for x in self.nonfinite])


GRID_FRACTIONS = dict(readout=(None, .25, .5, .75, .9), hinge=(None, .1, .25, .5, .75, .9), status=(None, .5))
# Fine grid for the pick (opus-lfc1b-confidence-v1 wave 2): no STATUS test (the net's self-reported confidence never
# gates); valid=True is the external local-checker veto, reported as a reference bound only.
FINE_GRID = dict(readout=(None, .25, .5, .75, .9, .95, .99), hinge=(None, .25, .5, .55, .6, .65, .7, .75, .9),
                 status=(None,), valid=(None, True))
BARS = ('qbar', 'gfloor', 'rbar', 'rpanel', 'wbar')  # bar 4 quant/2; bar 3 wells (gfloor + wbar); bar 1 G1 (rbar); bar 2 strict R (rpanel)
# Bar regions inside the perturbation families: canvas = every fraction (strict R's panel includes held100), state 1e-3
# and weights 1e-5 (wells floors), quant t <= 1 (the ternary grid itself), act 1/127 (INT8 activations).
FLOORS = {'canvas': 1., 'state': 1e-3, 'weights-gauss': 1e-5, 'quant': 1., 'act': 1/127}


def clean_minima(ev):
    """Clean scales for gate fractions: min g_canvas and min STATUS gap over held DONE row-ticks."""
    held = _np(ev['done_top']) & _np(ev['done_code'])
    if not held.any(): return dict(g_canvas=None, s=None)
    return dict(g_canvas=float(_np(ev['g_canvas'])[held].min()), s=float(_np(ev['s'])[held].min()))


def sweep(lab, grid=GRID_FRACTIONS):
    """Offline margin gates over the recorded events (valid while `status_parity` holds): per gate (fractions of
    the clean minima), the clean abstention and, per family path, the first unsure / wrong / false-DONE radius and
    the false-DONE row-ticks pooled over every tested radius. `lab` needs clean, points and events."""
    mins = clean_minima(lab.clean); out = []
    axes = ('readout', 'hinge', 'status', 'valid')
    for combo in itertools.product(*(grid.get(k, (None,)) for k in axes)):
        f = dict(zip(axes, combo)); fo, fr, fs, fv = combo
        if fo is not None and mins['g_canvas'] is None or fs is not None and mins['s'] is None: continue
        kw = dict(readout=None if fo is None else fo*mins['g_canvas'], hinge=fr, status=None if fs is None else fs*mins['s'])
        if 'valid' in grid: kw['valid'] = fv
        else: f.pop('valid')
        c = predicates(gated(lab.clean, **kw)); cc = confusion(gated(lab.clean, **kw))
        fam = {}; bars = dict(paths=0, unsure=[], wrong=[], false_done=[], abstain=0)
        for (family, path), pts in lab.points.items():
            if family in BARS:
                for r, _ in pts:
                    g = gated(lab.events[(family, path, r)], **kw); pr = predicates(g); bars['paths'] += 1
                    bars['abstain'] += confusion(g)['abstain_on_correct']
                    for k in ('unsure', 'wrong', 'false_done'):
                        if pr[k]: bars[k].append(f'{family}|{path}')
                continue
            gp = [(r, predicates(gated(lab.events[(family, path, r)], **kw))) for r, _ in pts]
            fd = sum(confusion(gated(lab.events[(family, path, r)], **kw))['false_done'] for r, _ in pts)
            fam[f'{family}|{path}'] = dict(unsure=first(gp, 'unsure')['hi'], wrong=first(gp, 'wrong')['hi'],
                                           false_done=first(gp, 'false_done')['hi'], fd_ticks=fd)
        out.append(dict(fractions=f, thresholds=kw, clean_unsure=c['unsure'],
                        clean_abstain=cc['abstain_on_correct'], clean_false_done=cc['false_done'], paths=fam, bars=bars))
    return dict(minima=mins, gates=out)


def _mn(xs):
    xs = [x for x in xs if x is not None]
    return min(xs) if xs else None


def floor_loss(g, off):
    """Paths where gate g adds a failure inside a bar region (FLOORS): its first failure (unsure, wrong or false
    DONE) lies at or below the family's floor and before the ungated entry's first failure."""
    out = []
    for key, p in g['paths'].items():
        fl = FLOORS.get(key.split('|')[0])
        if fl is None: continue
        o = (off or {}).get('paths', {}).get(key, {})
        fg = _mn([p['unsure'], p['wrong'], p['false_done']]); fo = _mn([o.get('unsure'), o.get('wrong'), o.get('false_done')])
        if fg is not None and fg <= fl*(1+1e-9) and (fo is None or fg < fo): out.append(key)
    return out


def choose(gates, valid=None):
    """The pick rule (opus-lfc1b-confidence-v1): among gates with this `valid` setting that keep every bar (no new
    clean abstention, no bar-run failure beyond the ungated entry, no failure inside a family's bar region), the
    fewest paths where unsure is not strictly before wrong or a false DONE remains; then the fewest false-DONE
    row-ticks; then the weakest gate (smallest fraction sum). Returns (pick or None, status)."""
    gates = [g for g in gates if g['fractions'].get('valid') == valid]
    off = next((g for g in gates if all(g['fractions'].get(k) is None for k in ('readout', 'hinge', 'status'))), None)
    keys = ('unsure', 'wrong', 'false_done')
    base = {k: set(off['bars'][k]) if off else set() for k in keys}
    cu, ca = (off['clean_unsure'], off['clean_abstain']) if off else (False, 0)
    def keep(g): return not ((g['clean_unsure'] and not cu) or g['clean_abstain'] > ca or any(set(g['bars'][k]) - base[k] for k in keys)
                             or floor_loss(g, off))
    def fd(g): return sum(p['fd_ticks'] for p in g['paths'].values())
    def lt_bad(p): return p['wrong'] is not None and not (p['unsure'] is not None and p['unsure'] < p['wrong'])
    def lt_fail(g): return sum(1 for p in g['paths'].values() if lt_bad(p))
    def bad(g): return sum(1 for p in g['paths'].values() if lt_bad(p) or p['fd_ticks'] > 0)
    def strength(g): return sum(v for k, v in g['fractions'].items() if k != 'valid' and v is not None)
    ok = [g for g in gates if keep(g)]
    if not ok: return None, 'no gate keeps the bars'
    best = min(ok, key=lambda g: (bad(g), fd(g), lt_fail(g), strength(g)))
    rejected = {json.dumps(g['fractions'], sort_keys=True): dict(floor=floor_loss(g, off), bars={k: sorted(set(g['bars'][k]) - base[k]) for k in keys},
                clean_abstain=g['clean_abstain']) for g in gates if not keep(g)}
    return dict(best, fd_ticks=fd(best), lt_fail=lt_fail(best), bad_paths=bad(best), base_bars={k: sorted(v) for k, v in base.items()},
                kept=len(ok), rejected=rejected, off=dict(fd_ticks=fd(off), lt_fail=lt_fail(off), bad_paths=bad(off)) if off else None), 'ok'


class Recorded:
    """A Lab stand-in over recorded events (read_events dicts, merged): clean, points and events for `sweep`."""
    def __init__(self, *tables):
        self.events, self.points, self.clean = {}, {}, None
        for t in tables:
            for (family, path, r), ev in t.items():
                if family == 'clean':
                    if self.clean is None: self.clean = ev
                    continue
                if (family, path, r) in self.events: raise ValueError(f'duplicate event table {family}|{path}|{r}')
                self.events[(family, path, r)] = ev; self.points.setdefault((family, path), []).append((r, predicates(ev)))
        for pts in self.points.values(): pts.sort(key=lambda x: x[0])


def status_parity(m, trials):
    """Does STATUS feed back into the canvas? Clean rollouts with STATUS's soft feedback forced to EMPTY at every
    tick against the normal ones: equal non-STATUS decisions and codes at every tick => the gate (which only edits
    STATUS) cannot move the canvas."""
    bad = Counter()
    with torch.no_grad():
        for tr in trials:
            x = y = None; E = m.ends.embed.weight; c0 = tr.cols[0]
            for t, rt in enumerate(tr.routes, 1):
                x, lp = P.tick(m, tr.w, x, rt); y, lq = P.tick(m, tr.w, y, rt)
                y = y.clone(); y[:, c0] = E[V.EMPTY] + m.ends.position(tr.w.k)[:, c0]
                a, b = R.observe(lp[:, tr.cols[1:]]), R.observe(lq[:, tr.cols[1:]])
                bad['top'] += int((a[0] != b[0]).sum()); bad['code'] += int((a[1] != b[1]).sum()); bad['ticks'] += 1
    return dict(bad)


class Ref:
    """A calibrated hinge reference (Tap.ref, Tap.live) detached from its model, for gating a fresh copy."""
    def __init__(self, ref, live): self.ref, self.live = ref, live


def install(m, gate, ref, fired=None):
    """Gate a fresh model for good (bars: projected or noised copies). gate = absolute thresholds."""
    g = Gate(m, tap=ref, **gate)
    if fired is not None: g.fired = fired
    g.__enter__(); return g


def save_gate(lab, path, meta):
    """The fix arm's only new artifact: thresholds + hinge reference as safetensors (weights are the certified file)."""
    from safetensors.torch import save_file
    th = torch.tensor([math.nan if lab.gate[k] is None else lab.gate[k] for k in ('readout', 'hinge', 'status')], dtype=torch.float64)
    save_file(dict(ref=lab.tap.ref.contiguous(), live=lab.tap.live.to(torch.uint8).contiguous(), thresholds=th), str(path),
              metadata=dict(schema=SCHEMA, fractions=json.dumps(lab.gate_fractions), **{k: str(v) for k, v in meta.items()}))


def load_gate(path):
    from safetensors import safe_open
    from safetensors.torch import load_file
    t = load_file(str(path))
    with safe_open(str(path), 'pt') as f: meta = f.metadata()
    gate = {k: (None if math.isnan(v) else float(v)) for k, v in zip(('readout', 'hinge', 'status'), t['thresholds'].tolist())}
    return gate, Ref(t['ref'], t['live'].bool()), meta


def offline(events, gate):
    """Offline gated report from recorded events {(family, path, r): ev} (valid while STATUS parity holds): the
    same per-path brackets and pooled summaries as Lab.report, with the gate's DONE suppression applied."""
    pts, evs = {}, {}
    for (family, path, r), ev in events.items():
        if family == 'clean': continue
        g = gated(ev, **gate); evs[(family, path, r)] = g; pts.setdefault((family, path), []).append((r, predicates(g)))
    fam = {}
    for (family, path), p in pts.items():
        p.sort(key=lambda x: x[0])
        fam.setdefault(family, {})[path] = dict(points=len(p), unsure=first(p, 'unsure'), wrong=first(p, 'wrong'),
                                                false_done=first(p, 'false_done'), pooled=summary(cat([evs[(family, path, r)] for r, _ in p])))
    clean = [ev for (family, _, _), ev in events.items() if family == 'clean']
    return dict(families=fam, clean=summary(gated(clean[0], **gate)) if clean else None, gate=gate)


def describe(m, cases, trials):
    """Description length (params, nonzero, unique, bits after per-row ternary with 32-bit row scales) and FLOPs
    per pass (torch FlopCounterMode on one clean tick, per row) x passes at need+2, 2 need and 4 need, per bin."""
    from torch.utils.flop_counter import FlopCounterMode
    ps = dict(m.named_parameters()); flat = torch.cat([p.detach().flatten() for p in ps.values()])
    tern = 0.
    for n, p in ps.items():
        rows = p.shape[0] if p.ndim >= 2 else 1; tern += p.numel()*math.log2(3) + 32*rows
    flops = {}
    for c, tr in zip(cases, trials):
        with torch.no_grad(), FlopCounterMode(display=False) as fc: P.tick(m, tr.w, None, tr.routes[0])
        per = fc.get_total_flops()/len(tr.target)
        flops[f'{c.name}@{c.offset}'] = dict(per_pass=per, need=c.need, deadline=per*(c.need+2), x2=per*2*c.need, x4=per*4*c.need)
    return dict(parameters=int(flat.numel()), nonzero=int((flat != 0).sum()), unique=int(torch.unique(flat).numel()),
                ternary_bits=round(tern), flops=flops)


def write_events(lab, path):
    """Event tables as one safetensors file (key family|path|r|field)."""
    from safetensors.torch import save_file
    out = {}
    for (family, p, r), ev in list(lab.events.items()) + [(('clean', '-', 0.), lab.clean)]:
        for k, v in ev.items():
            a = torch.from_numpy(np.ascontiguousarray(v)); a = a.to(torch.uint8) if a.dtype == torch.bool else a
            out[f'{family}|{p}|{r!r}|{k}'] = a.contiguous()
    save_file(out, str(path), metadata=dict(schema=SCHEMA))


def read_events(path):
    from safetensors.torch import load_file
    out = {}
    for key, v in load_file(str(path)).items():
        family, p, r, k = key.split('|'); a = v.numpy()
        if k in BOOLS: a = a.astype(bool)
        out.setdefault((family, p, float(r)), {})[k] = a
    return out


def dump(rep, path):
    with Path(path).open('x') as f: json.dump(rep, f, allow_nan=False, indent=1, default=lambda x: None)
