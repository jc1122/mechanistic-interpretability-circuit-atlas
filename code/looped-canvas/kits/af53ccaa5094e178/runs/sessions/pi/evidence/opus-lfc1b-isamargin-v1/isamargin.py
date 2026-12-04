"""opus-lfc1b-isamargin-v1 (row 211): lift the ISA writer's act8 margin on the merged block. Condor CPU only, never on
the laptop. Inputs (SHA-pinned, staged by remote_run from the args):
  block  switch_final f6ef927b (scaletie-v2 cert_sw2_b3: tie `shared`, fix vo4, chart chips+replica; 83 stored tensors)
  part   the ISA standalone the veto was certified on (79e74457), doneveto.load's template
  veto   vetoint's frame-bound ISA veto frameveto_isa.safetensors (3c1a86d6; frameveto.py 451ca67c)
  cand   (opt) the fixed block written by `fix`; every job re-derives it from block and asserts it bitwise
Kit: scaletie-v2's overlay family switch2, booted as vetoint.py / cert_sw2.py do.

The fix 'g2': the ISA LevelWriter gain blocks.0.frames.isa.mlp.2.gain (one stored scalar of the 83) x2.
  Why: act8's late seam rounds the ISA FF-output row [levels, bit(selector)] to 127 steps of its lower-p99 nonzero
  magnitude and clamps to it. The levels are gain * {0, -1/8, -7/8, -1}, so that peak is the projected gain. Under
  ternary/shift/1701 the gain's draw is |w|(1-u) = .577, below the selector's 1.0, so the selector is clamped to
  .577, UnionNorm gates the ISA norm by bit(.577) = .81 and every ISA logit shrinks by .81: gap .81 ln 8 = 1.68 <
  1.87 (gate), 2-companion cell top mass .73 < .75 (MASK). The Dyck mid-seam clamp fixed by vo4 is the same class.
  Why x2 is exact in FP32: VoltageNorm reads level/|pilot| and the pilot is the row's minimum level, so a power of two
  cancels bit for bit. Why it suffices: every grid maps the scalar to [.5, 1.5) x |w| (ternary shift; jitter .9-1.1;
  nearest/stochastic/row8 ~1), so with |w| = 2 the peak is > 1 and the selector is never clamped.
Actions (one Condor job each; items run in worker.pool children):
  fix     write out/isamargin_isa_g2.safetensors; checks: strict reload round trip; stored, expand and per_wire views
          equal the block's except the gain (exactly x2); all 51 quant.jobs() projections likewise (and the projected
          gain values); bitwise clean log-prob parity vs the block on the 2 cheapest cases of every frame; the ISA
          standalone (the veto twin) with its gain x2: bitwise rollouts on the ISA deck at FP32, grids 9 and 10
  q       ISA Q with the frame veto (vetoint's q_item protocol, twin opt 'twin', default mirror) on opt 'net' (block |
          cand); read-only recorders per grid: every scored row-tick's smallest non-STATUS top-2 gap and smallest
          writable top mass (counts under 2.0 / 1.8715 and .80 / .75, argmin location), the projected gain, and per
          ISA dispatch under act8 the selector after the mid seam, the FF row's late-seam peak and the selector after
          the late seam (s = bit of it gates the ISA norm)
  frames  the other 7 frames: quant.evaluate full on block and cand with the veto on, compared as JSON, with a call
          counter on frames.isa; opt 'grids' (default FP32, ternary/shift/1701/act8, row8/stochastic/1702/act8)
  events  vetoint's events_item on cand: per grid the ISA deck's free rollouts veto off/on, false DONE at any tick
          opt 'chunks' splits each frame's grids over pool items; opt 'nets' ['block'] = Q of the block alone (step 4)
  b1      doneveto's 8 families (FrameVLab: doneveto.VLab on the frame, the veto file's gate/hinge/twin) on opt 'net';
          opt 'shards': family[@seed | @grid index] items; one b1-<net>-<shard>.json (+ .partial.json per part) each
  long    isa_long's protocol (s80 keys, need 320) on opt 'net' with the veto in deployment (twin = the file's
          tensors), FP32; opt 'units' [[key, cond, lo, hi], ...]; exact = strict rows == rows
  q1build kit 'q1' only: Q1 from code -> tie shared -> vo4 + g2 -> chips+replica, with checks (q1build docstring)
Usage (via submit.sh): isamargin.py ACTION --block B --part P --veto V [--cand C] [--kit q1 --block-sha S] [--opt JSON]
"""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, '.')
E = Path('runs/sessions/pi/evidence/opus-lfc1b-isamargin-v1'); E2 = E.parent/'opus-lfc1b-scaletie-v2'
V4 = E.parent/'opus-lfc1b-integrate-v4'
PINS = json.loads((E2/'pins/integrate-v4.json').read_text())
SHA = dict(block='f6ef927b6cac43df417de6e875c004906d7f1b830239c3384443b6e87825d2f3',
           part='79e74457aeb266320f61b8023e6c2d59f0d263f0979d7c9f00df3e5caf76ee60',
           veto='3c1a86d62061e1b0c6d7b49a42c85e46536037715d687a512c1badf3980b16ef')
FRAME = 'isa'
GAIN = 'blocks.0.frames.isa.mlp.2.gain'  # the ISA LevelWriter's gain in the merged block (stored, untied)
TGAIN = 'blocks.0.mlp.2.gain'            # the same tensor in the ISA standalone / twin
GAP, GATE, MASS, FLOOR = 2.0, 1.871497392654419, .80, .75
# Step 4 (kit 'q1'): ladder-v1 bq1.py EDITS, verbatim (the ladder_chart field and its loader dispatch), applied to the
# switch2 overlay's model.py; ladder-v1's Q1 export identity (bq1-b707829c); scaletie-v2's vo4 frames.
LADDER_EDITS = [
    ("    switch_chart: str = ''  # switch/1: every stage-1b frame in ONE bank block (integrate-v4)\n",
     "    switch_chart: str = ''  # switch/1: every stage-1b frame in ONE bank block (integrate-v4)\n"
     "    ladder_chart: str = ''  # ladder-v1: switch/2 on a narrower residual (opt-in, ladder.py)\n"),
    ("        if not self.switch_chart:\n            del fields['switch_chart']\n",
     "        if not self.switch_chart:\n            del fields['switch_chart']\n"
     "        if not self.ladder_chart:\n            del fields['ladder_chart']\n"),
    ("            from .stage1b.integrate4 import install\n            install(self)\n",
     "            from .stage1b.integrate4 import install\n            if c.ladder_chart:\n"
     "                from .stage1b.ladder import install\n            install(self)\n"),
]
Q1 = dict(payload_sha256='e7446bd4a0752cb33f446ab71cf2f373458dcac6d85170b685c8d1c95ed201cf',
          semantic_header_sha256='eadcee036b046dd6c3db90e7069303fed4b435ec71d60ff703ef68c1904f2771', layout='0a2c27c7057f')
LADDER_SHA = '2b64628b'
GUARD = ('bind', 'countsort', 'dyck')
NET = {}
OPT = {}
W = None


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_worker():
    for path, digest in PINS['files'].items():
        if sha(path) != digest: raise SystemExit(f'{path}: not the pinned integrate-v4 file')
    spec = importlib.util.spec_from_file_location('worker', V4/'worker.py'); w = importlib.util.module_from_spec(spec)
    sys.modules['worker'] = w; spec.loader.exec_module(w)
    return w


def boot(kit):
    """scaletie-v2 kit.boot('switch2'). Kit 'q1' also applies LADDER_EDITS (each anchor exactly once) to the overlay's
    model.py, so one process-private kit loads the Q1 rung with tie/chips; with ladder_chart empty, fields() drops it and
    switch_final loads unchanged. Returns (kit root, model.py SHA-256)."""
    sys.path.insert(0, str(E2.resolve())); import kit as K
    if kit == 'switch2': return K.boot('switch2', extra_paths=(V4,))
    if kit != 'q1': raise SystemExit('unknown kit ' + kit)
    over = K.overlay

    def overlay(family):
        root, _ = over(family); f = root/'lfc/model.py'; text = f.read_text()
        for a, b in LADDER_EDITS:
            if text.count(a) != 1: raise SystemExit('ladder edit anchor not found exactly once: ' + a[:40])
            text = text.replace(a, b)
        f.write_text(text); return root, hashlib.sha256(text.encode()).hexdigest()
    K.overlay = overlay
    try:
        return K.boot('switch2', extra_paths=(V4,))
    finally:
        K.overlay = over


def gkey(job):
    q, var, sd, act = job
    return f'{q}/{var}/{sd}' + ('/act8' if act else '')


def js(x):
    """JSON-safe copy (W.save refuses NaN/inf)."""
    if isinstance(x, dict): return {str(k): js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [js(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x): return repr(x)
    if hasattr(x, 'item') and getattr(x, 'ndim', 1) == 0: return js(x.item())
    return x


def raw(x):
    return x.detach().contiguous().reshape(-1).view(__import__('torch').uint8)


def bitwise(a, b):
    import torch
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(raw(a), raw(b)))


def diff_state(a, b):
    """Names whose tensors differ bitwise (keys must match)."""
    sa, sb = (dict(x.state_dict()) if hasattr(x, 'state_dict') else x for x in (a, b))
    if sa.keys() != sb.keys(): raise ValueError('state keys differ')
    return sorted(k for k in sa if not bitwise(sa[k], sb[k]))


def fixed(m, factor=None):
    """m with the fix applied in place (the ISA LevelWriter gain x factor)."""
    import torch
    with torch.no_grad(): dict(m.named_parameters())[GAIN].mul_(float(factor or OPT.get('factor', 2.)))
    return m


def load(net):
    """A fresh CPU load of 'block' or 'cand'. 'cand' is the file `fix` wrote if given, asserted bitwise equal to the
    block with the fix re-derived here; without --cand it is that re-derivation."""
    from lfc.stage1b import recovery as R
    if net == 'block': return R.load(NET['block'], 'cpu')
    if net != 'cand': raise ValueError(net)
    if 'cand' not in NET: return fixed(R.load(NET['block'], 'cpu'))
    return R.load(NET['cand'], 'cpu')


def check_cand():
    """The given cand file is the block with the fix, bit for bit (and the same config)."""
    from lfc.stage1b import recovery as R
    a, b = fixed(R.load(NET['block'], 'cpu')), R.load(NET['cand'], 'cpu')
    d = diff_state(a, b)
    if d or a.config != b.config: raise SystemExit(f'cand is not block+fix: {d[:4]}')
    return dict(cand_is_block_plus_fix=True, factor=float(OPT.get('factor', 2.)))


# ---------------------------------------------------------------- veto plumbing (vetoint.py, copied: twin act8, tracking)
@contextmanager
def twin_act8(mon, writer, variant, seed, cur):
    """While active, quant.activation8 on the writer also puts the twin on its own act8 grid for the current case
    (doneveto.VLab's seed: seed_for(twin_seed(seed), case, offset)); never twice on the twin."""
    from lfc.stage1b import corrupt, doneveto as D, quant as Q
    orig = Q.activation8

    @contextmanager
    def act8(model, enabled, *a, **k):
        with ExitStack() as st:
            st.enter_context(orig(model, enabled, *a, **k))
            tb = mon.twin.blocks[0]; c = cur.get('case')
            if enabled and model is writer and c is not None and 'feedforward' not in vars(tb):
                st.enter_context(orig(mon.twin, True, variant, corrupt.seed_for(D.twin_seed(seed), c.name, c.offset)))
                cur['twin_act8'] = cur.get('twin_act8', 0) + 1
            yield
    Q.activation8 = act8
    try:
        yield
    finally:
        Q.activation8 = orig


def track(cases, mon, cur, tag):
    def deck():
        for i, c in enumerate(cases):
            cur['case'] = c
            if mon is not None: mon.ctx = (tag, i); mon.noise = None
            yield c
        cur['case'] = None
    return deck


@contextmanager
def vetoed(m, job, twin, fired, gfired, cur):
    """The frame veto (the frame-bound file) on m for one grid: install, autobind, twin per `twin`, twin act8."""
    from lfc.stage1b import frameveto as FV, quant as Q, recovery as R
    q, var, sd, act = job
    st, mon = FV.install(m, NET['veto'], R.load(NET['part'], 'cpu'), frame=FRAME, fired=fired, gate_fired=gfired,
                         mirror=twin == 'mirror')
    with st:
        if twin == 'own': Q.project(mon.twin, q, var, sd)
        with FV.autobind(mon), twin_act8(mon, m, var, sd, cur):
            yield mon


# ---------------------------------------------------------------- read-only recorders
def new_rec():
    part = lambda: dict(n=0, gap_min=math.inf, gap_at=None, mass_min=math.inf, mass_at=None, mass_ns_min=math.inf,
                        gap_lt_2=0, gap_lt_gate=0, mass_lt_80=0, mass_lt_75=0, gap_cols=Counter(), mass_cols=Counter())
    sel = lambda: dict(n=0, min=math.inf, max=-math.inf)
    return dict(scored=part(), all=part(), mid=sel(), peak=sel(), late=sel(), s=sel(), calls=0, _tick=False)


def _upd(d, x):
    d['n'] += int(x.numel()); d['min'] = min(d['min'], float(x.min())); d['max'] = max(d['max'], float(x.max()))


def _margins(w, lp, case, rec):
    """One tick of a free rollout on the recorded block: per row, the smallest top-2 gap over the non-STATUS writable
    cells and the smallest top mass over all writable cells (STATUS included) and over the non-STATUS ones."""
    import torch
    t = getattr(w, '_im_t', 0) + 1; w._im_t = t
    cols = torch.where(w.wr[0])[0]; lw = lp.detach()[:, cols].float()
    top2 = lw.topk(2, -1).values; mass = top2[..., 0].exp(); gap = top2[:, 1:, 0] - top2[:, 1:, 1]
    gmin, gcol = gap.min(1); mmin, mcol = mass.min(1); mns = mass[:, 1:].min(1).values
    for part in ('all', 'scored') if t >= case.need + 2 else ('all',):
        d = rec[part]
        for b in range(lw.shape[0]):
            g, mm = float(gmin[b]), float(mmin[b]); d['n'] += 1
            loc = dict(case=f'{case.name}@{case.offset}', row=b, t=t)
            if g < d['gap_min']: d['gap_min'] = g; d['gap_at'] = dict(loc, col=int(gcol[b]) + 1)
            if mm < d['mass_min']: d['mass_min'] = mm; d['mass_at'] = dict(loc, col=int(mcol[b]))
            d['mass_ns_min'] = min(d['mass_ns_min'], float(mns[b]))
            d['gap_lt_2'] += g < GAP; d['gap_lt_gate'] += g < GATE; d['mass_lt_80'] += mm < MASS; d['mass_lt_75'] += mm < FLOOR
            if g < GATE: d['gap_cols'][int(gcol[b]) + 1] += 1
            if mm < FLOOR: d['mass_cols'][int(mcol[b])] += 1


@contextmanager
def recorders(m, cur, rec):
    """Read-only (every returned tensor is the original): margins on m's free-rollout ticks (recovery.Wire.tick on a wire
    built on m; quant.evaluate's matched replay calls the block directly and is not recorded), and per ISA dispatch
    inside those ticks under act8: selector after the mid seam (Switch.feedforward's input lane), the FF row's late-
    seam peak (quant.row_peak of Switch.feedforward's output) and the selector after the late seam (activation8's
    feedforward output lane); s = bit(late) is UnionNorm's ISA gate."""
    from lfc.stage1b import integrate4 as I, quant as Q, recovery as R
    from lfc.stage1b.rules import contract as C
    b = m.blocks[0]; cls = type(b)  # integrate4.Switch, or ladder.Rung (its class attribute is Switch.feedforward)
    tick0, ff0, act0 = R.Wire.tick, cls.feedforward, Q.activation8

    def tick(w, *a, **k):
        on = w.model is m and cur.get('case') is not None
        rec['_tick'] = on
        try:
            out = tick0(w, *a, **k)
        finally:
            rec['_tick'] = False
        if on: _margins(w, out[1], cur['case'], rec)
        return out

    def ff(self, y):
        out = ff0(self, y)
        if self is b and self._frame == FRAME and rec['_tick'] and rec.get('_act'):
            _upd(rec['mid'], y[:, -1]); _upd(rec['peak'], Q.row_peak(out)); rec['calls'] += 1
        return out

    @contextmanager
    def act(model, enabled, *a, **k):
        with act0(model, enabled, *a, **k):
            if not (enabled and model is m):
                yield; return
            lam = vars(b)['feedforward']

            def late(y):
                out = lam(y)
                if b._frame == FRAME and rec['_tick']: _upd(rec['late'], out[:, -1]); _upd(rec['s'], C.bit(out[:, -1]))
                return out
            b.feedforward = late; rec['_act'] = True  # act0's cleanup deletes it
            try:
                yield
            finally:
                rec['_act'] = False

    R.Wire.tick, cls.feedforward, Q.activation8 = tick, ff, act
    try:
        yield rec
    finally:
        R.Wire.tick, cls.feedforward, Q.activation8 = tick0, ff0, act0


def rec_out(rec):
    out = {k: v for k, v in rec.items() if not k.startswith('_')}
    for p in ('all', 'scored'):
        out[p] = dict(out[p], gap_cols=dict(out[p]['gap_cols'].most_common(8)), mass_cols=dict(out[p]['mass_cols'].most_common(8)))
    return out


# ---------------------------------------------------------------- actions
def fix_action():
    import torch
    import panels4 as P4
    from lfc import checkpoint, chipgen as G
    from lfc.stage1b import integrate4 as I, quant as Q, recovery as R, scale_tie as S, scale_tie2 as T
    t0 = time.monotonic(); factor = float(OPT.get('factor', 2.)); rep = dict(fix=f'isa LevelWriter gain x{factor:g}', name=GAIN)
    dst = W.OUT/f'isamargin_isa_g{factor:g}.safetensors'
    base = R.load(NET['block'], 'cpu'); m = fixed(R.load(NET['block'], 'cpu'), factor)
    checkpoint.save(dst, m); back = R.load(dst, 'cpu')
    rep['file'] = dict(path=str(dst), sha256=sha(dst), identity=Q.file_identity(dst), block=Q.file_identity(NET['block']))
    rep['roundtrip'] = dict(config=back.config == m.config, state=T.same_state(m, back))
    ga, gb = dict(base.named_parameters())[GAIN].detach(), dict(back.named_parameters())[GAIN].detach()
    rep['stored'] = dict(params=len(list(back.named_parameters())), entries=sum(p.numel() for p in back.parameters()),
                         differ=diff_state(base, back), gain=[float(ga), float(gb)], exact=bitwise(gb, ga*factor))
    rep['views'] = {}
    for tag, fn in (('expand', G.expand), ('per_wire', G.per_wire)):
        va, vb = fn(base), fn(back); d = diff_state(va, vb); sa, sb = va.state_dict(), vb.state_dict()
        rep['views'][tag] = dict(differ=d, tensors=len(sa), exact=all(bitwise(sb[k], sa[k]*factor) for k in d))
    print('FIX', json.dumps(js(dict(file=rep['file']['sha256'], rt=rep['roundtrip'], stored=rep['stored'], views=rep['views']))), flush=True)
    proj = {}
    for i, job in enumerate(Q.jobs()):
        a, b = copy.deepcopy(base), copy.deepcopy(back)
        with torch.no_grad(): Q.project(a, *job[:3]); Q.project(b, *job[:3])
        d = diff_state(a, b); pa, pb = dict(a.named_parameters())[GAIN].detach(), dict(b.named_parameters())[GAIN].detach()
        va, vb = G.per_wire(a), G.per_wire(b); dw = diff_state(va, vb)
        proj[gkey(job)] = dict(i=i, stored_differ=d, per_wire_differ=dw, exact=bitwise(pb, pa*factor),
                               gain=[float(pa), float(pb)], ok=d == [GAIN] and dw == [GAIN] and bitwise(pb, pa*factor))
    rep['projections'] = dict(settings=len(proj), ok=sum(v['ok'] for v in proj.values()),
                              gain_min=[min(v['gain'][0] for v in proj.values()), min(v['gain'][1] for v in proj.values())],
                              under_625=[k for k, v in proj.items() if v['gain'][0] < .625], each=proj)
    print('PROJ', rep['projections']['ok'], '/', len(proj), rep['projections']['gain_min'], rep['projections']['under_625'], flush=True)
    deck = [c for fr in I.ORDER for c in sorted(P4.deck_of(fr)(), key=lambda c: c.hold * c.b['tokens'].shape[1])[:2]]
    rep['parity'] = S.parity(base, back, deck)
    print('PARITY', json.dumps(js(rep['parity'])), flush=True)
    # the veto twin (the ISA standalone) with its gain x factor: bitwise free rollouts on the ISA deck
    tw = {}; cases = list(P4.deck_of(FRAME)()); jobs = list(Q.jobs())
    for i in OPT.get('twin_grids', [0, 9, 10]):
        job = jobs[i]; a = R.load(NET['part'], 'cpu'); b = R.load(NET['part'], 'cpu')
        with torch.no_grad():
            dict(b.named_parameters())[TGAIN].mul_(factor); Q.project(a, *job[:3]); Q.project(b, *job[:3])
            try:
                same = ticks = 0
                for c in cases:
                    la, lb = roll_ticks(a, c, job), roll_ticks(b, c, job)
                    ticks += len(la); same += sum(bitwise(x, y) for x, y in zip(la, lb)) if len(la) == len(lb) else 0
                tw[gkey(job)] = dict(ticks=ticks, bitwise=same, ok=same == ticks)
            except Exception as e:  # noqa: BLE001 - recorded, not fatal
                tw[gkey(job)] = dict(error=f'{type(e).__name__}: {e}', ok=False)
        print('TWIN', gkey(job), json.dumps(tw[gkey(job)]), flush=True)
    rep['twin'] = tw; rep['seconds'] = round(time.monotonic() - t0, 1)
    ok = (all(rep['roundtrip'].values()) and rep['stored']['differ'] == [GAIN] and rep['stored']['exact']
          and all(v['differ'] == [GAIN] and v['exact'] for v in rep['views'].values()) and rep['projections']['ok'] == 51
          and rep['parity']['identical'])
    rep['ok'] = ok
    W.save(W.OUT/'fix.json', js(rep))
    print('FIXOK', ok, rep['file']['sha256'], flush=True)
    return 0 if ok else 1


def roll_ticks(m, case, job, cur=None):
    """quant.evaluate's free rollout of one case (route seed 1, act8 per-case seed): writable log-probs per tick."""
    import torch
    from lfc import gate as G
    from lfc.stage1b import corrupt, quant as Q, recovery as R
    q, var, sd, act = job
    x, k, _ = G.tensors(case.b, m.config, 'cpu'); w = R.Wire(m, x, k); cols = torch.where(w.wr[0])[0]
    cs = corrupt.seed_for(sd, case.name, case.offset); out = []
    if cur is not None: cur['case'] = case
    with Q.activation8(m, act, var, cs):
        z = w.x0
        for rt in w.routes(case.hold, 1):
            z, lp = w.tick(z, rt); out.append(lp[:, cols])
    return out


def q_item(item):
    import torch
    import panels4 as P4
    from lfc.stage1b import quant as Q, recovery as R
    _, net, twin, grids = item; jobs = list(Q.jobs()); t0 = time.monotonic()
    assert len(jobs) == 51 and jobs[0] == ('fp32', 'nearest', 1701, False)
    cases = list(P4.deck_of(FRAME)()); base = R.load(NET['block'], 'cpu'); plan = {}; res = {}; veto = {}; recs = {}
    with torch.no_grad(), P4.frame_observer(FRAME):
        cur = {}; f0, g0 = Counter(), Counter(); m0 = load(net); rec = new_rec()
        with vetoed(m0, jobs[0], twin, f0, g0, cur) as mon, recorders(m0, cur, rec):
            ref = Q.evaluate(m0, track(cases, mon, cur, 'ref'), plan=plan, baseline=True)
        Q.compare(ref, ref); k0 = gkey(jobs[0]); res[k0] = ref; veto[k0] = dict(fired=dict(f0), gate=dict(g0))
        recs[k0] = dict(rec_out(rec), gain=float(dict(m0.named_parameters())[GAIN]))
        print('Q', net, k0, ref.get('exact'), ref.get('bad'), dict(f0), dict(g0), json.dumps(js(summary(recs[k0]))), flush=True)
        for i in grids:
            if i == 0: continue
            job = jobs[i]; q, var, sd, act = job; k = gkey(job); fired, gf = Counter(), Counter(); cur = {}; rec = new_rec()
            m = load(net); Q.project(m, q, var, sd)
            try:
                with vetoed(m, job, twin, fired, gf, cur) as mon, recorders(m, cur, rec):
                    x = Q.evaluate(m, track(cases, mon, cur, k), variant=var, seed=sd, act=act, plan=plan, clean=base)
                Q.compare(x, ref)
            except (ValueError, FloatingPointError) as e:
                x = dict(error=f'{type(e).__name__}: {e}', exact=False)
            res[k] = x; veto[k] = dict(fired=dict(fired), gate=dict(gf), twin_act8=cur.get('twin_act8', 0))
            recs[k] = dict(rec_out(rec), gain=float(dict(m.named_parameters())[GAIN]))
            print('Q', net, k, x.get('exact'), x.get('bad'), dict(fired), dict(gf), json.dumps(js(summary(recs[k]))), x.get('error', ''), flush=True)
    name = f'q-{net}-{twin}-' + hashlib.sha1(json.dumps(item).encode()).hexdigest()[:12] + '.json'
    W.save(W.OUT/name, js(dict(key=list(item), version=Q.VERSION, scorer=Q.digest(Q.__file__), grids=res, veto=veto, margins=recs,
                               seconds=time.monotonic() - t0)))


def summary(r):
    s = r['scored']
    return dict(n=s['n'], gap_min=round(s['gap_min'], 4), mass_min=round(s['mass_min'], 5), gap_lt_2=s['gap_lt_2'],
                gap_lt_gate=s['gap_lt_gate'], mass_lt_80=s['mass_lt_80'], mass_lt_75=s['mass_lt_75'], gain=round(r['gain'], 4),
                s_min=r['s']['min'], late_min=r['late']['min'], peak_min=r['peak']['min'], mid_min=r['mid']['min'], calls=r['calls'])


def frames_item(item):
    import torch
    import panels4 as P4
    from lfc.stage1b import quant as Q, recovery as R
    _, fr, grids = item; jobs = list(Q.jobs()); t0 = time.monotonic(); deck = P4.deck_of(fr)
    nets = tuple(OPT.get('nets', ('block', 'cand')))  # step 4: ('block',) = Q of the Q1 candidate itself, no comparison
    base = R.load(NET['block'], 'cpu'); out = {}; res = {}
    with torch.no_grad(), P4.frame_observer(fr):
        for net in nets:
            plan = {}; res[net] = {}; ref = None
            for i in (0, *[g for g in grids if g != 0]):
                job = jobs[i]; k = gkey(job); fired, gf, cur = Counter(), Counter(), {}
                m = load(net)
                if i: Q.project(m, *job[:3])
                calls = Counter(); h = m.blocks[0].frames[FRAME].register_forward_pre_hook(lambda _, a: calls.update(calls=1, rows=int(len(a[2]))))
                kw = dict(plan=plan, baseline=True) if i == 0 else dict(variant=job[1], seed=job[2], act=job[3], plan=plan, clean=base)
                try:
                    with vetoed(m, job, 'mirror', fired, gf, cur):
                        x = Q.evaluate(m, deck, **kw)
                    Q.compare(x, ref if i else x); ref = x if i == 0 else ref
                except (ValueError, FloatingPointError) as e:
                    x = dict(error=f'{type(e).__name__}: {e}', exact=False)
                finally:
                    h.remove()
                res[net][k] = dict(result=x, fired=dict(fired), gate=dict(gf), isa_calls=dict(calls))
        for k in res[nets[0]]:
            a = json.dumps(js(res[nets[0]][k]['result']), sort_keys=True); b = json.dumps(js(res[nets[-1]][k]['result']), sort_keys=True)
            r = res[nets[-1]][k]['result']
            out[k] = dict(identical=a == b if len(nets) > 1 else None, exact=r.get('exact'), bad=r.get('bad'),
                          retained=r.get('min_bin_reader_retained'), error=r.get('error'),
                          veto={n: dict(fired=res[n][k]['fired'], gate=res[n][k]['gate']) for n in res},
                          isa_calls={n: res[n][k]['isa_calls'] for n in res}, sha_block=hashlib.sha256(a.encode()).hexdigest(),
                          sha_cand=hashlib.sha256(b.encode()).hexdigest())
            print('F', fr, k, out[k]['identical'], out[k]['exact'], out[k]['bad'], out[k]['retained'], out[k]['isa_calls'], out[k]['veto'],
                  out[k]['error'] or '', flush=True)
    legacy = nets == ('block', 'cand') and 'grids' not in OPT and OPT.get('chunks', 1) == 1  # im_f1's names; chunks never collide
    name = f'frames-{fr}.json' if legacy else \
        f'frames-{fr}-{"+".join(nets)}-' + hashlib.sha1(json.dumps(list(item)).encode()).hexdigest()[:12] + '.json'
    W.save(W.OUT/name, js(dict(key=list(item), nets=list(nets), grids=out, results={n: {k: v['result'] for k, v in res[n].items()} for n in res}
                               if len(nets) == 1 else None, seconds=time.monotonic() - t0)))


def judge(case, lws):
    """vetoint.judge: per tick claim, held, exact answers, valid canvas, scored (t >= need + 2)."""
    import numpy as np
    import torch
    from lfc import status_wire
    from lfc.stage1b import recovery as R
    na = case.floors[0].na; gold = torch.as_tensor(case.b['target'][case.b['kind'] == 3].reshape(len(case.floors), na))
    cache = {}; rows = []
    for t, lw in enumerate(lws, 1):
        top, code = R.observe(lw)
        exact = (top[:, -na:] == gold).all(1)
        valid = torch.zeros(len(top), dtype=torch.bool)
        for i, f in enumerate(case.floors):
            p = tuple(code[i, 1:].tolist())
            if (i, p) not in cache: cache[i, p] = f.check(list(p)).violations == 0
            valid[i] = cache[i, p]
        claim = top[:, 0] == status_wire.DONE; held = claim & (code[:, 0] == status_wire.DONE)
        rows.append(dict(t=t, claim=claim.numpy(), held=held.numpy(), exact=exact.numpy(), valid=valid.numpy(),
                         scored=np.full(len(top), t >= case.need + 2)))
    return rows


def events_item(item):
    import torch
    import panels4 as P4
    from lfc.stage1b import quant as Q
    _, net, twin, i = item; jobs = list(Q.jobs()); job = jobs[i]; k = gkey(job); t0 = time.monotonic()
    cases = list(P4.deck_of(FRAME)()); m = load(net); Q.project(m, *job[:3])
    agg = {'off': Counter(), 'on': Counter()}; diff = []; fired, gf, cur = Counter(), Counter(), {}
    with torch.no_grad():
        for j, c in enumerate(cases):
            ticks = {'off': roll_ticks(m, c, job)}
            with vetoed(m, job, twin, fired, gf, cur) as mon:
                mon.ctx = ('ev', k, j); mon.noise = None; ticks['on'] = roll_ticks(m, c, job, cur)
            cur['case'] = None
            for run, lws in ticks.items():
                for r in judge(c, lws):
                    y = r['exact'] & r['valid']; fd = r['claim'] & ~y; sc = r['scored']
                    agg[run].update(row_ticks=len(y), claims=int(r['claim'].sum()), false_done=int(fd.sum()),
                                    false_done_scored=int((fd & sc).sum()), held_scored=int((r['held'] & sc).sum()),
                                    scored=int(sc.sum()), invalid_scored=int((~r['valid'] & sc).sum()),
                                    wrong_scored=int((~y & sc).sum()))
            for t, (x, y) in enumerate(zip(ticks['off'], ticks['on']), 1):
                if not bitwise(x[:, 1:], y[:, 1:]): diff.append((c.name, t))
    rec = dict(key=list(item), grid=k, runs={r: dict(v) for r, v in agg.items()}, veto=dict(fired=dict(fired), gate=dict(gf)),
               non_status_identical=not diff, first_diff=diff[:3], seconds=time.monotonic() - t0)
    W.save(W.OUT/f'events-{net}-{twin}-{i:02d}.json', js(rec))
    print('EV', net, k, twin, json.dumps(js(rec['runs'])), rec['non_status_identical'], json.dumps(js(rec['veto'])), flush=True)


# ---------------------------------------------------------------- B1: doneveto's 8 families on the merged block
B1_SHARDS = ('gauss', 'asam', 'state', 'quant', 'act', 'canvas', 'pgd-any', 'pgd-wrong', 'pgda-wrong')  # doneveto-v1 ISA set


def frame_lab():
    """FrameVLab = doneveto.VLab on one frame of a Switch block (classes built after the kit boots)."""
    from lfc.stage1b import confidence as C, doneveto as D, frameveto as FV, probe as P

    class FrameTap(C.Tap):
        """confidence.Tap with the veto file's fixed hinge reference: rows = the frame's kept rows (its forward pre-hook),
        z = the input of blocks.0.frames.<frame>.mlp[1] (rho is a feature only; B1 does not read it)."""
        def __init__(self, m, frame, ref):
            super().__init__(m); self.frame = frame; self.ref, self.live = ref.ref, ref.live; self.pos = self.ref > 0

        def __enter__(self):
            self.depth = getattr(self, 'depth', 0) + 1
            if self.depth == 1:
                b = self.m.blocks[0]; f = b.frames[self.frame]
                self.h = [b.register_forward_pre_hook(self._clear), f.register_forward_pre_hook(self._rows),
                          f.mlp[1].register_forward_pre_hook(self._gelu)]
            return self

        def _clear(self, _, args):
            self.rows = None; self.z = None

        def _rows(self, _, args):
            self.rows = args[2].detach()

        def state(self):
            return dict(units=int(self.ref.numel()), live=int(self.live.sum()), positive=int(self.pos.sum()), frame=self.frame,
                        source='veto file')

    class FrameVLab(D.VLab):
        """doneveto.VLab on the merged block. The veto is the frame-bound file's (twin, absolute gate thresholds, hinge
        reference, KAT, look, rules), installed as frameveto.install does but with doneveto's per-family twin
        handling: mirror (common mode: the twin copies the frame's per-wire view of the perturbed block) for state,
        quant, act, canvas and both PGDs; own independent draws (twin_seed, on the twin's clean tensors) for gauss and
        asam. The families perturb the block's stored parameters (probe.names: the 83 stored tensors), as the Q grids.
        Lab calibration is skipped: the gate and hinge reference are the file's."""
        def __init__(self, m, cases, path, part, *, frame, log=print):
            tw, gate, ref, kat, snap, meta = D.load(path, part)
            if meta.get('frame', frame) != frame: raise ValueError('veto file bound to another frame')
            self.frame, self.ref, self.snap, self.mirror = frame, ref, snap, True
            self.rules = D.load_rules(path); self.twin = tw; self.veto = True; self.look = int(meta.get('look', '1'))
            self.tw_own = None; self.wires = {}; self.vfired = Counter(); self.vrec = {}; self.mon = None; self.calls = 0
            self._mark = Counter(); self.kat = list(kat); self.tw_theta = {n: p.detach().clone() for n, p in tw.named_parameters()}
            self.m, self.log, self.gate = m, log, gate; self.fired = Counter(); self.gate_fractions = json.loads(meta.get('fractions', 'null'))
            t0 = time.monotonic(); self.trials = [P.Trial(m, c) for c in cases]
            self.ns = P.names(m); params = dict(m.named_parameters()); self.theta = {n: params[n].detach().clone() for n in self.ns}
            self.tap = FrameTap(m, frame, ref)
            self.clean = self.run(); self.events, self.points, self.nonfinite = {}, {}, []
            self.seconds = dict(clean=round(time.monotonic() - t0, 1))
            self.vclean = {k: self.vfired[k] for k in D.TERMS}; self._mark = Counter(self.vfired)

        def gated_ctx(self, m=None, tap=None):
            st = ExitStack(); mm = self.m if m is None else m
            if self.gate is not None:
                g = FV.FrameGate(mm, frame=self.frame, tap=self.ref, **self.gate); g.fired = self.fired; st.enter_context(g)
            if self.veto:
                self.bind(self.trials)
                self.mon = st.enter_context(FV.FrameMonitor(mm, self.twin, frame=self.frame, kat=self.kat, snap=self.snap,
                                                            own=self.tw_own, theta=self.tw_theta, wires=self.wires, fired=self.vfired,
                                                            mirror=self.mirror, look=self.look, rules=self.rules))
            return st

        def tap_for(self, mq):
            return FrameTap(mq, self.frame, self.ref)

        def _rays(self, family, direction, seeds, start, refine):
            for seed in seeds:
                u, ut = direction(self.theta, seed), direction(self.tw_theta, D.twin_seed(seed))
                def at(sigma, u=u, ut=ut):
                    self.weights(u, sigma); self.own(ut, sigma)
                    try: return self.run()
                    finally: self.weights(); self.own(None, 0.)
                self.search(family, f'seed{seed}', at, start, P.GRID, refine)

        def gauss(self, seeds=C.SEEDS, start=1e-2, refine=2):
            self._rays('weights-gauss', P.gaussian_direction, seeds, start, refine)

        def asam(self, seeds=C.SEEDS, start=1e-2, refine=2):
            self._rays('weights-asam', C.asam_direction, seeds, start, refine)

    return FrameVLab


def b1_tally(lab):
    """Per family: points, false-DONE row-ticks (claim & ~(exact & valid), any tick; doneveto's B1), first point with one."""
    from lfc.stage1b import confidence as C
    out = {}
    for (fam, path, r), ev in lab.events.items():
        c = C.confusion(ev); d = out.setdefault(fam, dict(points=0, false_done_ticks=0, first=None, wrong_scored=0))
        d['points'] += 1; d['false_done_ticks'] += c['false_done']; d['wrong_scored'] += c['wrong_scored']
        if c['false_done'] and d['first'] is None: d['first'] = [path, r]
    return out


def b1_item(item):
    import torch
    import panels4 as P4
    from lfc.stage1b import confidence as C, doneveto as D, recovery as R
    _, net, shard = item; t0 = time.monotonic(); torch.set_num_threads(1)
    m = load(net); cases = list(P4.deck_of(FRAME)()); FrameVLab = frame_lab()
    lab = FrameVLab(m, cases, NET['veto'], R.load(NET['part'], 'cpu'), frame=FRAME)
    print('LAB', net, shard, 'clean', json.dumps(C.predicates(lab.clean)), 'veto', json.dumps(lab.vclean), 'gate', json.dumps(lab.gate),
          f'{time.monotonic() - t0:.0f}s', flush=True)
    stem = f'b1-{net}-{shard.replace(",", "+")}'
    for part in shard.split(','):
        t = time.monotonic(); part, _, sub = part.partition('@'); o = dict(OPT.get(part.split('-')[0], {}))
        if sub:  # one seed (gauss, asam, state, canvas) or one grid of the family's default list (quant, act)
            if part in ('quant', 'act'):
                grids = (('shift', 1703), ('shift', 1701), ('jitter', 1701)) if part == 'quant' else (('nearest', 1701), ('shift', 1703))
                o['grids'] = (grids[int(sub)],)
            else: o['seeds'] = (int(sub),)
        if part == 'gauss': lab.gauss(**o)
        elif part == 'asam': lab.asam(**o)
        elif part == 'state': lab.state(**o)
        elif part == 'quant': lab.quant(**o)
        elif part == 'act': lab.act(**o)
        elif part == 'canvas': lab.canvas(**o)
        elif part.startswith('pgd-'): lab.pgd(keys=(part[4:],), **OPT.get('pgd', {'budget': 1200}))
        elif part.startswith('pgda-'): lab.pgd(keys=(part[5:],), ball='asam', **OPT.get('pgd', {'budget': 1200}))
        else: raise SystemExit('unknown B1 part ' + part)
        lab.seconds[part] = round(time.monotonic() - t, 1)
        print('PART', part, lab.seconds[part], json.dumps(dict(lab.vfired)), json.dumps(js(b1_tally(lab))), flush=True)
        tmp = W.OUT/f'{stem}.partial.tmp'; tmp.unlink(missing_ok=True)
        C.dump(dict(b1=b1_tally(lab), fired=dict(lab.vfired), gate_fired=dict(lab.fired), seconds=lab.seconds, partial=True), tmp)
        tmp.replace(W.OUT/f'{stem}.partial.json')
    rep = lab.report(); tal = b1_tally(lab)
    rep.update(b1=tal, b1_false_done_ticks=sum(v['false_done_ticks'] for v in tal.values()), clean_fired=lab.vclean, net=net, shard=shard,
               deck=[[c.name, c.offset, c.need, c.hold] for c in cases], kat=[k.name for k in lab.kat], options=OPT)
    C.dump(rep, W.OUT/f'{stem}.json')
    print('B1', net, shard, rep['b1_false_done_ticks'], json.dumps(js(tal)), f'{time.monotonic() - t0:.0f}s', flush=True)


# ---------------------------------------------------------------- long-panel spot check (isalong's protocol, merged block)
LONG = ('isa/v1/long/s80', 'isa/v2/long/s80')
LONG_DECK = {}


def long_deck(key):
    """isa_long.deck for an s80 key: drawn once at N = 1024 (absolute row counters), then sliced."""
    from lfc.stage1b import recovery as R
    if key not in LONG_DECK:
        saved = R.LONG
        try:
            R.LONG = (key,); (case,) = R.long_cases('stage1-long', 1024, 'deciding')
        finally:
            R.LONG = saved
        k, b, need, ds = case
        assert k == key and need == 320 and list(b['meta']['row_counters']) == list(range(1, 1025))
        LONG_DECK[key] = (b, need, ds)
    return LONG_DECK[key]


def long_item(item):
    """isa_long.part's normal arm (route seed lo+1, fault seed seed_for(1701, key, cond), absolute offset lo) on the
    merged block with the frame veto in deployment (twin = the file's tensors), FP32. Exact = strict_rows == rows."""
    import torch
    from lfc import gate
    from lfc.stage1b import corrupt as F, frameveto as FV, recovery as R
    _, net, key, cond, lo, hi = item; t0 = time.monotonic(); torch.set_num_threads(1)
    m = load(net); data, need, ds = long_deck(key)
    x, kind, gold = (data[s][lo:hi] for s in ('tokens', 'kind', 'target'))
    specs = [R.checkers.compile_row('isa', xx, kk, abi='proof') for xx, kk in zip(x, kind, strict=True)]
    fired, gf = Counter(), Counter(); ticks = [0]
    st, mon = FV.install(m, NET['veto'], R.load(NET['part'], 'cpu'), frame=FRAME, fired=fired, gate_fired=gf, mirror=False)
    tick0 = R.Wire.tick

    def tick(w, *a, **k):
        out = tick0(w, *a, **k)
        if w.model is m:
            ticks[0] += 1
            if ticks[0] % 256 == 0: print('TICK', key, cond, lo, ticks[0], f'{time.monotonic() - t0:.0f}s', flush=True)
        return out
    res0 = R.Judge.result

    def result(self):  # contract-v3 final_panel.reports: the owner's strict row counter, as isa_long reads it
        c, t, first = res0(self); c['strict_rows'] = int(((self.last['ready'] < self.deadline) & ~self.faults['false_done']).sum())
        return c, t, first
    R.Wire.tick, R.Judge.result = tick, result
    try:
        with torch.no_grad(), st, FV.autobind(mon):
            tw, kw, _ = gate.tensors(dict(tokens=x, kind=kind, target=gold), m.config, 'cpu'); wire = R.Wire(m, tw, kw)
            cs = F.seed_for(1701, key, cond); f = F.PANEL[cond]
            z, ids, codes, mask = wire.prepare(f, need, lo + 1, cs, lo)
            counts, latest, witness = R.collect(wire, specs, kind, gold, z, ids, codes, need, lo + 1, F.seed_for(cs, lo), False)
    finally:
        R.Wire.tick, R.Judge.result = tick0, res0
    rec = dict(key=list(item), bin=key, condition=cond, offset=lo, stop=hi, rows=hi - lo, need=need, data_seed=int(ds), fault_seed=cs,
               edits=int(mask.sum()), counts=counts, worst_suffix_from=latest, witness=witness, exact=counts['strict_rows'] == hi - lo,
               veto=dict(fired=dict(fired), gate=dict(gf)), ticks=ticks[0], seconds=time.monotonic() - t0)
    W.save(W.OUT/f'long-{net}-{key.split("/")[1]}-{cond}-{lo}.json', js(rec))
    print('LONG', net, key, cond, lo, hi, rec['exact'], counts.get('strict_rows'), json.dumps(js(rec['veto'])), ticks[0],
          f'{rec["seconds"]:.0f}s', flush=True)


# ---------------------------------------------------------------- step 4: Q1 (ladder-v1, D3456) + tie/chips + vo4 + g2
def q1build():
    """Kit 'q1'. The scaletie-v2 chain (cert_sw2.chain/build) on ladder-v1's Q1 instead of switch/2, plus the fix:
    Q1 from code (ladder.build, as bq1.rung) -> content identity = ladder-v1's Q1 export -> tie `shared`
    (scale_tie2.convert_file, clean parity) -> vo4 (kv.value x4 in bind, count/sort, Dyck) + g2 (ISA LevelWriter
    gain x2) on the tied block -> chips+replica (chipgen.convert_file, clean parity) -> checks: strict reload round
    trips, per_wire(final) == expand(fixed) bitwise, expand(fixed) differs from Q1 only in the four fixed tensors,
    clean log-prob parity final vs Q1 on the 2 cheapest cases of every frame (recorded; bitwise expected), D2 sizes."""
    import torch
    import panels4 as P4
    from lfc import checkpoint, chipgen as G
    from lfc.model import Config
    from lfc.stage1b import integrate4 as I, ladder as LD, quant as Q, recovery as R, scale_tie as S, scale_tie2 as T
    t0 = time.time(); out = W.OUT; lfc = Path(os.environ['LFC1B_LFC'])
    rep = dict(ladder=sha(lfc/'stage1b/ladder.py'), chipgen=sha(E2/'chipgen.py'), scale_tie2=sha(lfc/'stage1b/scale_tie2.py'))
    if not rep['ladder'].startswith(LADDER_SHA): raise SystemExit('ladder.py is not ' + LADDER_SHA)
    charts = tuple(PINS['charts'])
    m = LD.build(Config(**W.PARENT), 'Q1', charts); m.train_streams = json.loads(json.dumps(W.STREAMS)); m.temperature = 1.
    wide = out/'q1_wide.safetensors'; checkpoint.save(wide, m); o = R.load(wide, 'cpu'); ident = Q.file_identity(wide)
    if not (o.config == m.config and T.same_state(m, o) and o.ladder_plan.digest() == m.ladder_plan.digest()):
        raise SystemExit('Q1: lossless round trip failed')
    got = dict(payload_sha256=ident['payload_sha256'], semantic_header_sha256=ident['semantic_header_sha256'], layout=o.ladder_plan.digest()[:12])
    rep['q1'] = dict(identity=ident, layout=o.ladder_plan.digest(), D=o.config.width, is_ladder_v1_q1=got == Q1, stats=o.ladder_plan.stats())
    if got != Q1: raise SystemExit('the code build is not ladder-v1 Q1: ' + json.dumps(got))
    print('Q1', json.dumps(got), o.config.width, flush=True)
    deck = [c for fr in I.ORDER for c in sorted(P4.deck_of(fr)(), key=lambda c: c.hold * c.b['tokens'].shape[1])[:2]]
    tied = out/'q1_tied.safetensors'; rep['tie'] = T.convert_file(wide, tied, 'shared', deck=deck)
    print('TIE', json.dumps(rep['tie'].get('parameters')), rep['tie'].get('parity', {}).get('identical'), flush=True)
    f = R.load(tied, 'cpu'); before = {k: v.clone() for k, v in f.state_dict().items()}
    with torch.no_grad():
        for fr in GUARD: f.blocks[0].frames[fr].kv.value.mul_(4.)
        dict(f.named_parameters())[GAIN].mul_(2.)
    fixed_p = out/'q1_fixed.safetensors'; checkpoint.save(fixed_p, f); back = R.load(fixed_p, 'cpu')
    if not (back.config == f.config and T.same_state(f, back)): raise SystemExit('fixed: round trip failed')
    rep['fix'] = dict(fixes=['vo4', 'g2'], changed=diff_state(before, dict(f.state_dict())), identity=Q.file_identity(fixed_p),
                      values={k: sorted({float(x) for x in v.reshape(-1)}) for k, v in f.state_dict().items() if k in diff_state(before, dict(f.state_dict()))})
    final = out/'q1_final.safetensors'; rep['chips'] = G.convert_file(fixed_p, final, 'chips+replica', deck=deck)
    print('CHIPS', json.dumps(rep['chips'].get('parameters')), rep['chips'].get('parity', {}).get('identical'), flush=True)
    fm = R.load(final, 'cpu'); full = G.per_wire(fm); base = T.expand(R.load(fixed_p, 'cpu')); w = R.load(wide, 'cpu')
    rep['per_wire_equals_fixed'] = T.same_state(base, full)
    rep['fixed_differs_from_q1'] = diff_state(w, base)
    want = sorted([f'blocks.0.frames.{fr}.kv.value' for fr in GUARD] + [GAIN])
    rep['fix_only'] = rep['fixed_differs_from_q1'] == want
    rep['parity_vs_q1'] = S.parity(w, fm, deck)
    rep['identities'] = {k: Q.file_identity(v) for k, v in dict(wide=wide, tied=tied, fixed=fixed_p, final=final).items()}
    rep['final_sha256'] = sha(final)
    rep['sizes'] = {k: W.sizes(v) for k, v in dict(stored=fm, tied=R.load(tied, 'cpu'), per_wire=full, q1=w).items()}
    rep['stored'] = {n: list(p.shape) for n, p in fm.named_parameters()}; rep['generated'] = G.generated(fm)
    rep['seconds'] = round(time.time() - t0, 1)
    W.save(out/'q1build.json', js(rep))
    ok = rep['per_wire_equals_fixed'] and rep['fix_only'] and rep['parity_vs_q1'].get('identical')
    print('Q1BUILD', rep['final_sha256'], 'stored', len(rep['stored']), 'per_wire==fixed', rep['per_wire_equals_fixed'], 'fix_only',
          rep['fix_only'], 'parity', rep['parity_vs_q1'].get('identical'), json.dumps(rep['parity_vs_q1'].get('first')), flush=True)
    return 0 if ok else 3


def main():
    global W
    p = argparse.ArgumentParser(); p.add_argument('action'); p.add_argument('--block'); p.add_argument('--part')
    p.add_argument('--veto'); p.add_argument('--cand'); p.add_argument('--opt', default='{}'); p.add_argument('--ship', nargs='*')
    p.add_argument('--kit', default='switch2', choices=('switch2', 'q1')); p.add_argument('--block-sha')
    a = p.parse_args(); OPT.update(json.loads(a.opt))
    W = load_worker()
    _, ksha = boot(a.kit)
    import torch
    from lfc.stage1b import quant as Q
    if a.block_sha: SHA['block'] = a.block_sha  # step 4: the Q1 candidate built by q1build (its SHA from q1build.json)
    for k in ('block', 'part', 'veto'):
        NET[k] = getattr(a, k)
        if sha(NET[k]) != SHA[k]: raise SystemExit(f'{k}: {NET[k]} is not {SHA[k]}')
    if a.cand: NET['cand'] = a.cand
    if sha(W.G) != W.G_SHA: raise SystemExit('bad bars')
    out = W.OUT = Path(os.environ['PROBE_OUT']); out.mkdir(parents=True, exist_ok=True)
    import panels4  # noqa: F401 - binds panels4's `import worker as W` to this W
    W.NET = NET['block']
    lfc = Path(os.environ['LFC1B_LFC'])
    stamp = dict(action=a.action, opt=OPT, inputs={k: sha(v) for k, v in NET.items()}, torch=torch.__version__,
                 backend=torch.backends.cpu.get_cpu_capability(), kit_model=ksha, isamargin=sha(__file__),
                 frameveto=sha(lfc/'stage1b/frameveto.py'), doneveto=sha(lfc/'stage1b/doneveto.py'), quant=sha(lfc/'stage1b/quant.py'),
                 kit=a.kit, block_pin=SHA['block'])
    if a.kit == 'q1': stamp['ladder'] = sha(lfc/'stage1b/ladder.py')
    if 'cand' in NET: stamp.update(check_cand())
    W.save(out/f'receipt-{a.action}.json', stamp)
    jobs = list(Q.jobs())
    if a.action == 'fix':
        rc = fix_action()
    elif a.action == 'q':
        grids = OPT.get('grids', list(range(1, 51))); n = OPT.get('chunks', 6); twin = OPT.get('twin', 'mirror'); net = OPT.get('net', 'cand')
        items = [('q', net, twin, tuple(grids[j::n])) for j in range(n) if grids[j::n]]
        W.pool(q_item, items, per=OPT.get('per', 1000)); rc = 0
    elif a.action == 'frames':
        default = [0, jobs.index(('ternary', 'shift', 1701, True)), jobs.index(('row8', 'stochastic', 1702, True))]
        grids = tuple(OPT.get('grids', default)); frames = OPT.get('frames', [f for f in panels4.I.ORDER if f != FRAME])
        n = OPT.get('chunks', 1); gs = [g for g in grids if g != 0]  # each item runs grid 0 (its reference) first
        items = [('frames', fr, grids) for fr in frames] if n == 1 else [('frames', fr, tuple(gs[j::n])) for fr in frames for j in range(n) if gs[j::n]]
        W.pool(frames_item, items, per=OPT.get('per', 1000)); rc = 0
    elif a.action == 'q1build':
        if a.kit != 'q1': raise SystemExit('q1build needs --kit q1')
        rc = q1build()
    elif a.action == 'events':
        twin = OPT.get('twin', 'mirror'); net = OPT.get('net', 'cand')
        W.pool(events_item, [('events', net, twin, i) for i in OPT.get('grids', [9, 10])], per=OPT.get('per', 1000)); rc = 0
    elif a.action == 'b1':
        net = OPT.get('net', 'cand')
        W.pool(b1_item, [('b1', net, s) for s in OPT.get('shards', B1_SHARDS)], per=OPT.get('per', 1500)); rc = 0
    elif a.action == 'long':
        net = OPT.get('net', 'cand')  # units: [[key, cond, lo, hi], ...]
        W.pool(long_item, [('long', net, *u) for u in OPT['units']], per=OPT.get('per', 1500)); rc = 0
    else:
        raise SystemExit('unknown action ' + a.action)
    print('DONE', a.action, flush=True)
    return rc


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc(); raise
