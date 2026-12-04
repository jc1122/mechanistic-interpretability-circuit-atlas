"""opus-lfc1b-certfinal-v1 kit 5 (row 211): the deciding read (1,024 rows per bin) of the Q1 deployment stack plus
segveto (opus-lfc1b-segveto-v1's single-segment-canvas veto), built beside kit 4 (../certfinal.py, unchanged).
Kit 5 vs kit 4 (reviewer 12-03 13:50):
  * stack: --sv adds segveto.install(m, sv, stack=st) + segveto.autobind after the kit-4 stack, on the same ExitStack
    (as segveto-v1's sv.py install_new); its counters are journaled as 'segveto';
  * r and w units are row tiles r|panel|bin|cond|draw|lo: stock recovery.evaluate unchanged, its batch loop limited to the
    one batch at absolute offset lo (the module's `range` shadowed for that one call), so every seed (route+i,
    seed_for(cs, i), substitute offset) equals the whole unit's; the join sums the tiles (join.rw_merged);
  * par is shorter (every tile held to need + K + 4, past the R deadline, not 4 x need), adds a segveto firing tile
    (copy rows split into two COPY-headed prompt segments) and runs in the pool beside the units: a cell whose par fails
    stops, and its units are not gated (join.load, cert_submit.landed_units);
  * h units (common-rules metrics 5/6, A5 doubling curve to 128 x need and A6 hold at 10x/100x): one deck case each,
    h|frame|j (the hold.py protocol: stacked block, no noise, route 1, quant.ProofRead every tick from need + 2).

Stack (isamargin-v1 step 4, promptveto-v1): block = Q1 final 0e29533b (D3456; tie shared, vo4, g2, chips+replica; kit 'q1'),
then the frame veto frameveto_isa 3c1a86d6 (doneveto.load's template = the ISA standalone 79e74457, mirror off: the twin
keeps the file's tensors), then promptveto eea5accd on the same ExitStack (LIFO). Run from the stage root (the
repository-relative tree isamargin-v1's submit.sh ships, plus this file and promptveto.py):
    python -B certfinal.py run --block B --part P --veto V --pv PV --device cuda --deadline EPOCH --draw-key K --out DIR
FP32 only: TF32 and reduced-precision reductions off, never bf16/AMP. Measurement code is stock and imported unchanged
(recovery.evaluate, quant, integrate-v2 blank_one, integrate-v4 panels4.frame_observer). This file only
  * puts models and inputs on the device. The vetoes create index tensors without a device (torch.arange(B), torch.full,
    torch.zeros), so their logp entry points run inside `torch.device(h.device)` (a no-op on CPU) and the stored
    tensors they index (twin, KAT, hinge reference, rules) are moved to the device; promptveto's prompt table, a pure
    integer function of the prompt, is computed on CPU and moved. `par` gates every cell on this (CPU vs device);
  * caches the stacked block per worker (wire registry and counters reset per unit) and the decks per panel;
  * runs a manifest of units in a spawn pool sharing one card and journals one JSON line per finished unit.
Units:
  par  gate, first in every cell: model state equal; zero routes; with both vetoes on, CPU vs device rollouts
       (blank start to hold) on clean tiles (isa/v1/val/s8, count/ood/n32, copy/ood/n64) and three firing tiles (copy rows
       with an op token in the prompt: promptveto; ISA with the twin's readout zeroed: frame monitor; ISA with the
       readout-gap threshold at +inf: frame gate): argmax ids at every cell and tick, and every veto counter, equal
  g1   G1 v4 from blank: stock integrate-v2 blank_one on the device, both seeds (seed 2 on tile 0, carried if equal),
       2x/4x need, bypass. Bare block (the stock
       G1 readers build no recovery.Wire, so the vetoes cannot bind); observers: the Switch scope selector on every
       dispatched row and promptveto's prompt table on every row of the tile
  r    stock recovery.evaluate, suite recovery, one (panel, bin, condition, draw), deciding stream, route 1 (a one-block
       bank draws only zero routes; asserted), vetoes on, strict_rows (contract-v3 final_panel.reports) added
  w    stock recovery.evaluate, suite wells, factor 1 (the floors: state 1e-3, weight 1e-5, blur 1%, gain <= .95), vetoes on
  q    guarded quant/2: one grid of quant.jobs() (51) on one frame's deck (1,024 rows per bin, deciding stream, fresh
       key; QPARTS frames: one case part of the deck, q|frame|grid|part, merged exactly by the join), stock quant.evaluate with the device fixes of isafinal-v1 and panels4.frame_observer; bare block
  qg   quant.gaussian_brackets' floors on one frame deck (early exit): origin, or one of 3 state (1e-3) / weight (1e-5)
       directions; weight directions drawn on CPU as stock does
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import functools
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

sys.path.insert(0, '.')
H = Path('runs/sessions/pi/evidence/opus-lfc1b-certfinal-v1')
IMP = H.parent/'opus-lfc1b-isamargin-v1/isamargin.py'
SHA = dict(block='0e29533b0baf9c4fb3b4649d9c98676a4bb6de68d69787a43b63d3674a9b9e5e',
           part='79e74457aeb266320f61b8023e6c2d59f0d263f0979d7c9f00df3e5caf76ee60',
           veto='3c1a86d62061e1b0c6d7b49a42c85e46536037715d687a512c1badf3980b16ef',
           pv='eea5accd3210fa0776be79a97b25315390b98f4a4e3f6a7e1704b089ab5d80af',
           sv='1ed9fc8fb6fb4c940afe8744324cbdd891cd6a718b14b99c2998bb4de7524bc3')   # segveto-v1's posted stack (mailbox
# 12-03 14:25 CET; export sv_ex1 14:04, parked beside q1_final). None = unpinned, smoke rows only
ROWS, G1_TILE, G1_CHUNK, RBATCH, QCHUNK = 1024, 256, 128, 256, 128
HOLD_MULT, HOLD_DOUBLINGS, HOLD_AT = 128, (8, 16, 32, 64, 128), (10, 100)   # h units: metrics 5/6 (hold.py)
FLOORS = dict(state=1e-3, weight=1e-5)
FRAME = 'isa'
NET = {}
DEV = 'cpu'
DRAW_KEY = None
THREADS = 1
W = IM = None
BOOTED = False
R_CASES = None   # stock recovery.cases (r_unit patches the module attribute)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def cpus():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return os.cpu_count() or 1


# ------------------------------------------------------------------ boot

def boot():
    """isamargin-v1's boot, kit 'q1' (scaletie-v2 switch2 overlay + ladder-v1 EDITS), its pinned integrate-v4 worker, then
    the device patches below. Idempotent."""
    global BOOTED, W, IM, R_CASES
    if BOOTED:
        return
    BOOTED = True
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    spec = importlib.util.spec_from_file_location('isamargin', IMP); IM = importlib.util.module_from_spec(spec)
    sys.modules['isamargin'] = IM; spec.loader.exec_module(IM)
    W = IM.W = IM.load_worker()
    IM.boot('q1')
    if sha(W.G) != W.G_SHA:
        raise SystemExit('bad G1 bars')
    W.OUT = Path(os.environ.get('PROBE_OUT', 'out'))
    import panels4  # noqa: F401 - binds panels4's `import worker as W` to this W
    from lfc.stage1b import recovery as R
    R_CASES = R.cases
    device_patches()


def torch_setup(dev, threads=1):
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    if dev.startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_flush_denormal(False)


def device_patches():
    """Run the vetoes' logp entry points with factory functions on the readout's device (no-op on CPU); promptveto's
    verdict table on CPU (integer lookups on the prompt), moved to the wire's device. Idempotent."""
    import torch
    from lfc.stage1b import frameveto as FV, promptveto as PV
    if getattr(PV.PromptVeto.verdict, '_certfinal', False):
        return

    def ondev(fn):
        @functools.wraps(fn)
        def logp(self, h, temperature):
            if h.device.type == 'cpu':
                return fn(self, h, temperature)
            with torch.device(h.device):
                return fn(self, h, temperature)
        return logp
    for cls in (FV.FrameMonitor, FV.FrameGate, PV.PromptVeto):
        cls.logp = ondev(cls.logp)

    def verdict(self, valid):
        e = self.wires.get(id(valid))
        if e is None or e[0]() is not valid:
            raise KeyError('promptveto: unbound wire (use autobind or bind)')
        if e[3] is None:
            with torch.device('cpu'):
                a, o = self.rules.table(e[1].cpu(), e[2].cpu())
            e[3] = (a.to(valid.device), o.to(valid.device))
        return e[3]
    verdict._certfinal = True
    PV.PromptVeto.verdict = verdict


def init_worker(nets, dev, threads, draw_key, rows, tile, rbatch=None):
    global DEV, DRAW_KEY, ROWS, G1_TILE, THREADS, RBATCH
    NET.update({k: p for k, p in nets.items() if p is not None})
    boot()
    torch_setup(dev, threads)
    DEV, DRAW_KEY, ROWS, G1_TILE, THREADS = dev, draw_key, rows, tile, threads
    RBATCH = rbatch or RBATCH
    if ROWS % RBATCH:
        raise SystemExit('rows must be a multiple of the R batch (row tiles)')
    for k, p in NET.items():
        if SHA[k] is None and ROWS < 1024:   # an unpinned segveto file: smokes only, never a deciding read
            continue
        if sha(p) != SHA[k]:
            raise SystemExit(f'{k}: {p} is not {SHA[k]}')


# ------------------------------------------------------------------ models and the deployed stack

_BARE, _STACK = {}, {}


def zero_routes(m):
    import torch
    from lfc.stage1b import recovery as R
    assert len(m.blocks) == 1 and m.config.bank_size == 1, 'not a one-block bank'
    for seed in (1, 2, 17, 1025):
        for rt in m.routes(8, (4, 64), 'cpu', R.generator(seed, 'cpu'), 0., None)[1]:
            assert not torch.any(rt)
    return True


def bare(dev):
    """The block alone on dev (read-only; cached)."""
    from lfc.stage1b import recovery as R
    if dev not in _BARE:
        m = R.load(Path(NET['block']), dev); zero_routes(m); _BARE[dev] = m
    return _BARE[dev]


@contextmanager
def autobind_latest(mon):
    """frameveto.autobind, keeping only the newest wire built on mon.m (its registry holds strong references, and every
    stock reader here uses one wire at a time: recovery.evaluate per batch, quant.evaluate per case; the matched replay's
    wire is built on the clean model). Chains to the Wire.__init__ it finds."""
    from lfc.stage1b import recovery as R
    init = R.Wire.__init__

    def wrapped(w, model, *a, **k):
        init(w, model, *a, **k)
        if model is mon.m:
            mon.wires.clear(); mon.wires[id(w.valid)] = (w.valid, w)
    R.Wire.__init__ = wrapped
    try:
        yield mon
    finally:
        R.Wire.__init__ = init


def install(m, fired=None, gfired=None, pfired=None, mirror=False, sfired=None):
    """frameveto.install(m, veto, part, frame='isa', mirror=mirror) then promptveto.install(m, pv, stack=st), with the
    stored tensors on m's device, plus both autobinds. mirror=False: deployment (the twin keeps the file's tensors);
    mirror=True: isamargin-v1's Q-grid protocol (the twin copies the writer's ISA frame). With NET['sv'] (kit 5):
    segveto.install(m, sv, stack=st) + segveto.autobind last, as segveto-v1's install_new (its monitor at m._segveto;
    a pure function of the wire's kinds, built on the kinds' device). -> (ExitStack, frame monitor, frame gate or None,
    prompt veto)."""
    from lfc.stage1b import confidence as C, doneveto as D, frameveto as FV, promptveto as PV, recovery as R
    dev = next(m.parameters()).device
    tw, gate, ref, kat, snap, meta = D.load(NET['veto'], R.load(Path(NET['part']), 'cpu'))
    if meta.get('frame', FRAME) != FRAME:
        raise ValueError('frame veto bound to ' + meta['frame'])
    rules = D.load_rules(NET['veto'])
    if dev.type != 'cpu':   # the twin and the KAT built on a part loaded on dev (stock load path), the file's tensors copied in
        import torch
        pd = R.load(Path(NET['part']), dev); twd = D.Twin(pd)
        with torch.no_grad():
            for get in ('named_parameters', 'named_buffers'):
                src = dict(getattr(tw, get)()); dst = dict(getattr(twd, get)())
                assert src.keys() == dst.keys(), 'twin layout'
                for n, t in dst.items():
                    t.copy_(src[n])
        tw = twd
        if ref is not None:
            ref = C.Ref(ref.ref.to(dev), ref.live.to(dev))
        if kat:
            kat = [D.Known(pd, k.tokens.to(dev), k.kind.to(dev), k.soft.to(dev), k.codes.to(dev), name=k.name) for k in kat]
        if rules is not None:
            rules = D.Rules(rules.digit.to(dev), rules.task.to(dev), rules.mark.to(dev))
    st = ExitStack(); g = None
    if gate is not None:
        g = FV.FrameGate(m, frame=FRAME, tap=ref, **gate)
        if gfired is not None:
            g.fired = gfired
        st.enter_context(g)
    mon = FV.FrameMonitor(m, tw, frame=FRAME, kat=kat, snap=snap, fired=fired, mirror=mirror, look=int(meta.get('look', '1')),
                          rules=rules)
    st.enter_context(mon)
    st, pmon = PV.install(m, NET['pv'], stack=st, fired=pfired)
    st.enter_context(autobind_latest(mon)); st.enter_context(PV.autobind(pmon))
    pmon.bypass_fired = Counter(); st.enter_context(bypass_guard(m, pmon))
    if NET.get('sv'):
        from lfc.stage1b import segveto as SV
        st, smon = SV.install(m, NET['sv'], fired=Counter() if sfired is None else sfired, stack=st)
        st.enter_context(SV.autobind(smon)); m._segveto = smon
    return st, mon, g, pmon


@contextmanager
def bypass_guard(m, pmon):
    """Outermost readout on the stack. A readout with no block call since the last one (recovery's paired skip arm: the
    loop bank bypassed) goes to the raw readout: no frame ran, so there is nothing to veto. The stock FrameMonitor raises
    there ('readout without a block call') and FrameGate would read the previous tick's scope. Counted per readout in
    pmon.bypass_fired['ticks']; a tick with a block call runs the full veto chain unchanged."""
    b = m.blocks[0]; called = [False]
    hook = b.register_forward_pre_hook(lambda *_: called.__setitem__(0, True))
    chained = m.ends.logp; raw = type(m.ends).logp.__get__(m.ends)
    had = 'logp' in vars(m.ends); prev = vars(m.ends).get('logp')

    def logp(h, temperature):
        if called[0]:
            called[0] = False
            return chained(h, temperature)
        pmon.bypass_fired['ticks'] += 1
        return raw(h, temperature)
    m.ends.logp = logp
    try:
        yield
    finally:
        hook.remove()
        if had:
            m.ends.logp = prev
        else:
            del m.ends.logp


def stacked(dev):
    """A cached second load of the block on dev with the deployed stack installed for good."""
    from lfc.stage1b import recovery as R
    if dev not in _STACK:
        m = R.load(Path(NET['block']), dev); zero_routes(m)
        _STACK[dev] = (m, *install(m, Counter(), Counter(), Counter()))
    return _STACK[dev]


def fresh_counters(s):
    """New counters on a cached stack; empty its wire registries. -> dict of the counters."""
    m, _, mon, g, pmon = s
    c = dict(monitor=Counter(), gate=Counter(), prompt=Counter(), bypass=Counter())
    mon.fired = c['monitor']; pmon.fired = c['prompt']; pmon.bypass_fired = c['bypass']
    if g is not None:
        g.fired = c['gate']
    mon.wires.clear(); pmon.wires.clear()
    sm = getattr(m, '_segveto', None)
    if sm is not None:
        c['segveto'] = sm.fired = Counter(); sm.wires.clear()
    return c


# ------------------------------------------------------------------ decks

_BARS = None
_CASES = {}


def bars():
    global _BARS
    from lfc.stage1b import recovery as R
    if _BARS is None:
        _BARS = R.gate2.pinned_json(R.gate2.default_bars(), R.gate2.BARS_SHA)
    return _BARS


def rcases(panel, rows):
    """recovery.cases(panel, rows, 'deciding', bars), drawn once per worker (stock stream and packers)."""
    if (panel, rows) not in _CASES:
        _CASES[panel, rows] = {t[0]: t for t in R_CASES(panel, rows, 'deciding', bars())}
    return _CASES[panel, rows]


def panel_keys(panel):
    from lfc.stage1b import recovery as R
    if panel == 'stage1':
        return list(R.OLD)
    if panel == 'stage1-long':
        return [k for k in R.LONG if not k.startswith('isa/')]   # ISA long s80: isalong-v3 transfer (README)
    if panel == 'editdist-long':
        return list(R.DP_LONG)
    if panel == 'pilot':
        return list(R.PILOT)
    if panel == 'editdist':
        return [f'editdist/{s}/{b}' for s, bs in bars()['new_bins']['editdist'].items() for b in bs] + list(R.AXES)
    raise ValueError(panel)


def frame_of(key):
    from lfc.stage1b import integrate4 as I
    t = key.split('/')[0]
    return I.FRAME_OF['isa' if t in ('recast', 't64') else t]


# ------------------------------------------------------------------ par: CPU vs device with the deployed stack

PAR_THREADS = 4   # without par-ref.json the CPU side runs in the cell: give it the cell's 4 CPUs (smokes)
PAR_CLEAN = (('stage1', 'isa/v1/val/s8', 8), ('stage1', 'count/ood/n32', 64), ('stage1', 'copy/ood/n64', 64))


def roll(s, b, need, forge=None):
    """Blank start to need + K + 4 ticks (kit 5: past the R deadline need + K, where DONE claims and every veto act;
    kit 4 held to max(4 need, need + K + 4)) with stock Wire.tick, route 1, on the stacked model s. forge(tok, kind) ->
    (tok, kind). -> (argmax ids [ticks, B, T] on CPU, counters)."""
    import torch
    from lfc import gate
    from lfc.stage1b import recovery as R
    m = s[0]; c = fresh_counters(s); dev = next(m.parameters()).device
    tok, kind, _ = gate.tensors(b, m.config, dev)
    if forge is not None:
        tok, kind = forge(tok, kind)
    w = R.Wire(m, tok, kind); x = w.x0; ids = []
    hold = need + R.K + 4
    with torch.inference_mode():
        for rt in w.routes(hold, 1):
            x, lp = w.tick(x, rt); ids.append(lp.argmax(-1).cpu())
    return torch.stack(ids), {k: dict(v) for k, v in c.items() if k != 'bypass'}


def op_token(tok, kind):
    """Put REVERSE (an op token, not copy data) at the first body cell of each row's prompt (segment index >= 2): the copy
    frame's one_op (header COPY + body REVERSE) and alphabet terms both fail. Not SORT/COUNT/DYCK/BIND: those alias the
    letters a..d, which are copy data, so promptveto rightly passes them (scfq3, q732: 0 fires)."""
    from lfc import vocab as V
    from lfc.positions import segment_index
    t = tok.clone(); k = kind.to(t.device)
    sidx = segment_index(k, k.shape[1])
    for r in range(len(t)):
        cols = ((k[r] == 1) & (sidx[r] >= 2)).nonzero().flatten()
        if len(cols):
            t[r, cols[0]] = V.REVERSE
    return t


def seg_split(tok, kind):
    """Split each row's copy prompt (BOS COPY w EQ) in two segments as an E4 copy+copy canvas: the middle body cell
    becomes PAD (kind 0) and the next two cells the row's own lead and head (BOS COPY), so the canvas reads
    [BOS COPY w1][PAD][BOS COPY w2 EQ]. Each segment passes promptveto's per-segment copy rule (lead BOS, head COPY, body
    letters and marks; smoke9: a headerless split failed alphabet), and segveto (one prompt run) fails every row."""
    from lfc import vocab as V
    from lfc.positions import segment_index
    t, k = tok.clone(), kind.clone()
    sidx = segment_index(k, k.shape[1])
    for r in range(len(t)):
        fixed = (k[r] == 1).nonzero().flatten(); cols = ((k[r] == 1) & (sidx[r] >= 2)).nonzero().flatten()
        if len(cols) < 8 or int(fixed[1]) != int(fixed[0]) + 1:
            raise ValueError('par: prompt too short to split')
        j = int(cols[len(cols)//2])
        k[r, j] = 0; t[r, j] = V.PAD; t[r, j+1] = t[r, fixed[0]]; t[r, j+2] = t[r, fixed[1]]
    return t, k


@contextmanager
def twin_blind(s):
    """The frame monitor's twin with its readout zeroed (it never agrees): every DONE claim in scope fires."""
    import torch
    ps = list(s[2].twin.ends.readout.parameters()); keep = [p.detach().clone() for p in ps]
    with torch.no_grad():
        for p in ps:
            p.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for p, k in zip(ps, keep):
                p.copy_(k)


@contextmanager
def gate_open(s):
    """The frame gate's readout-gap threshold at +inf: every in-scope row is gated."""
    g = s[3]; keep = g.readout; g.readout = math.inf
    try:
        yield
    finally:
        g.readout = keep


PAR_REF = Path(__file__).with_name('par-ref.json')   # certfinal.py parref (Condor CPU, once): the CPU side of par, shipped


FIRE = dict(prompt='prompt', twin='monitor', gate='gate', seg='segveto')   # firing tile mode -> its counter


def par_tiles():
    return [*((p, k, n, None) for p, k, n in PAR_CLEAN), ('stage1', 'copy/ood/n64', 32, 'prompt'),
            ('stage1', 'isa/v1/val/s8', 8, 'twin'), ('stage1', 'isa/v2/val/s8', 8, 'gate'),
            *([('stage1', 'copy/ood/n64', 32, 'seg')] if NET.get('sv') else [])]


def par_case(cpu, panel, key, n, mode):
    """The tile's rows (deciding R stream, first n of 64) and need; a prompt tile's forge must fail the copy rule on every
    row before any rollout, or the tile tests nothing."""
    _, b, need, _ = rcases(panel, 64)[key]
    b = {q: b[q][:n] for q in ('tokens', 'kind', 'target')}
    if mode == 'prompt':
        from lfc import gate as G
        from lfc.stage1b import integrate4 as I
        tok, kind, _ = G.tensors(b, cpu[0].config, 'cpu')
        alph, one = cpu[4].rules.table(op_token(tok, kind), kind); f = I.ORDER.index('copy')
        if not bool((alph[:, f] | one[:, f]).all()):
            raise ValueError('par: the prompt forge passes the copy rule')
    if mode == 'seg':
        from lfc import gate as G, status_wire
        from lfc.stage1b import segveto as SV
        tok, kind = seg_split(*G.tensors(b, cpu[0].config, 'cpu')[:2])
        if not bool(SV.load(NET['sv'])[0].table(status_wire.attach(tok.long(), kind.long())[1]).all()):
            raise ValueError('par: the segment forge passes segveto')
    return b, need


def par_roll(s, b, need, mode):
    ctx = twin_blind(s) if mode == 'twin' else gate_open(s) if mode == 'gate' else ExitStack()
    if mode == 'gate' and s[3] is None:
        raise ValueError('veto file has no gate')
    with ctx:
        ids, c = roll(s, b, need, (lambda t, k: (op_token(t, k), k)) if mode == 'prompt' else seg_split if mode == 'seg' else None)
    return ids, json.loads(json.dumps(c))


def digest(ids, b):
    import numpy as np
    h = lambda x: hashlib.sha256(np.ascontiguousarray(x.numpy()).tobytes()).hexdigest()
    return dict(shape=list(ids.shape), sha=h(ids), ticks=[h(t)[:16] for t in ids], tokens=h(b['tokens'].detach().cpu()
                if hasattr(b['tokens'], 'detach') else __import__('torch').as_tensor(b['tokens'])))


def parref():
    """The CPU side of par, once: per tile the argmax-id digests (whole and per tick), the rows' token digest and the veto
    counters on the CPU stack."""
    import torch
    cpu = stacked('cpu'); out = dict(schema='certfinal.parref/1', threads=torch.get_num_threads(), nets=SHA, tiles=[])
    for panel, key, n, mode in par_tiles():
        t0 = time.monotonic(); b, need = par_case(cpu, panel, key, n, mode); ids, c = par_roll(cpu, b, need, mode)
        out['tiles'].append(dict(panel=panel, bin=key, rows=n, mode=mode or 'clean', counters=c, wall=time.monotonic()-t0,
                                 **digest(ids, b)))
    return out


def par():
    """CPU vs device with the deployed stack. With the shipped par-ref.json (same nets, tiles and row tokens) the cell runs
    only the device rollouts and compares digests; without it both sides run here."""
    import torch
    cpu, dev = stacked('cpu'), stacked(DEV)
    sc, sd = cpu[0].state_dict(), dev[0].state_dict()
    state = sc.keys() == sd.keys() and all(torch.equal(sc[k], sd[k].cpu()) for k in sc)
    ref = json.loads(PAR_REF.read_text()) if PAR_REF.exists() else None
    if ref is not None and (ref.get('nets') != SHA or [(t['panel'], t['bin'], t['rows'], t['mode']) for t in ref['tiles']]
                            != [(p, k, n, m or 'clean') for p, k, n, m in par_tiles()]):
        raise ValueError('par-ref.json does not match these nets and tiles')
    out = dict(device=DEV, gpu=gpu_name(), state_equal=bool(state), threads=torch.get_num_threads(), tiles=[],
               ref=None if ref is None else hashlib.sha256(PAR_REF.read_bytes()).hexdigest())
    for i, (panel, key, n, mode) in enumerate(par_tiles()):
        t0 = time.monotonic(); b, need = par_case(cpu, panel, key, n, mode)
        d_ids, d_c = par_roll(dev, b, need, mode)
        if ref is None:
            c_ids, c_c = par_roll(cpu, b, need, mode)
            row = dict(ids_equal=torch.equal(c_ids, d_ids), ids_diff=int((c_ids != d_ids).sum()), cpu=c_c, tokens_equal=True)
        else:
            r = ref['tiles'][i]; dg = digest(d_ids, b)
            row = dict(ids_equal=dg['shape'] == r['shape'] and dg['sha'] == r['sha'],
                       ids_diff_ticks=sum(x != y for x, y in zip(dg['ticks'], r['ticks'])) + abs(len(dg['ticks']) - len(r['ticks'])),
                       cpu=r['counters'], tokens_equal=dg['tokens'] == r['tokens'])
        out['tiles'].append(dict(panel=panel, bin=key, rows=n, mode=mode or 'clean', ticks=int(d_ids.shape[0]),
                                 counters_equal=row['cpu'] == d_c, dev=d_c, wall=time.monotonic()-t0, **row))
    fires = {t['mode']: sum(v for k, v in t['cpu'].get(FIRE[t['mode']], {}).items() if k in ('vetoed', 'swaps'))
             for t in out['tiles'] if t['mode'] != 'clean'}
    out['fires'] = fires   # each firing tile must fire, or it tests nothing
    out['ok'] = bool(state and all(t['ids_equal'] and t['counters_equal'] and t['tokens_equal'] for t in out['tiles'])
                     and len(fires) == 3 + bool(NET.get('sv')) and all(v > 0 for v in fires.values()))
    return out


# ------------------------------------------------------------------ G1 (stock blank_one on the device, bare block)

@contextmanager
def g1_device(v2):
    """integrate-v2 blank_one names 'cpu' in two places (g1_args --device, gate.tensors); point both at DEV."""
    core0, gate0 = v2.core, v2.gate

    def g1_args(argv):
        argv = list(argv); i = argv.index('--device'); argv[i+1] = DEV
        return core0.g1_args(argv)

    class Gate:
        def __getattr__(self, k):
            return getattr(gate0, k)

        @staticmethod
        def tensors(b, cfg, device):
            return gate0.tensors(b, cfg, DEV if device == 'cpu' else device)
    v2.core = SimpleNamespace(g1_args=g1_args); v2.gate = Gate()
    try:
        yield
    finally:
        v2.core, v2.gate = core0, gate0


@contextmanager
def scope_watch(m):
    """Observer on Switch.scope: rows whose selector does not have exactly one nonzero entry (what promptveto's guard and
    its unscoped term act on)."""
    b = m.blocks[0]; base = b.scope; c = Counter()

    def scope(z, valid):
        g = base(z, valid); n = (g != 0).sum(-1)
        c['calls'] += 1; c['rows'] += int(n.numel()); c['multi'] += int((n > 1).sum()); c['none'] += int((n == 0).sum())
        return g
    b.scope = scope
    try:
        yield c
    finally:
        del b.scope


def prompt_cover(key, batch):
    """promptveto's prompt table (pv file rules) on every row: rows failing alphabet or one_op for the key's frame."""
    import torch
    from lfc import status_wire
    from lfc.stage1b import promptveto as PV
    rules = PV.load(NET['pv'])[0]; f = PV.ORDER.index(frame_of(key))   # every G1 task has a frame (integrate4.SKILLS)
    ids, kind = status_wire.attach(torch.as_tensor(batch['tokens']).long(), torch.as_tensor(batch['kind']).long())
    alph, one = rules.table(ids, kind)
    return dict(rows=int(len(ids)), alphabet=int(alph[:, f].sum()), one_op=int(one[:, f].sum()))


def g1(key, lo, seeds):
    import numpy as np  # noqa: F401
    from lfc import isa
    v2 = W.v2panels(); m = bare(DEV); hi = min(ROWS, lo + G1_TILE); a = SimpleNamespace(net=NET['block'])
    t0 = time.monotonic(); rec = {}
    with g1_device(v2), scope_watch(m) as sc:
        for s in seeds:
            rec[str(s)] = v2.blank_one(m, a, key, s, ROWS, G1_CHUNK, lo, hi)
    whole, _, _, q = v2.gcase(key, ROWS, isa.trained_config(m.train_streams))
    part = {k: whole[k][lo*q:hi*q] for k in ('tokens', 'kind')}
    return dict(bin=key, offset=lo, rows=hi-lo, seeds=rec, scope=dict(sc), prompt=prompt_cover(key, part), chunk=G1_CHUNK,
                wall=time.monotonic()-t0)


# ------------------------------------------------------------------ R and W: stock recovery.evaluate with the stack

def r_unit(panel, key, suite, cond, draw, lo=None):
    """recovery.evaluate unchanged on one bin (a.bin), one condition and draw, the deciding stream (R.cases forced and
    cached), route 1, grade 'diagnostic' (the deciding grade needs every condition and both routes in one call; the
    join applies the stock verdict per trial). R.load returns the cached stacked block on its first call and a fresh,
    stacked load after (the weight well's perturbed copy, closed after the unit).
    Kit 5 row tile (lo = a batch offset): evaluate's one batch loop `range(0, a.rows, a.batch_size)` is served by a
    module-level `range` that yields only lo (absolute, so route + i, seed_for(cs, i) and the substitute offset are the
    whole unit's) and then sets a.rows to the tile's rows for the loop's own checks (n, pass_rows, skip floor) on the
    tile. Cases, specs, applicability and the weight draw still see all ROWS rows. The join sums the tiles."""
    import builtins
    from lfc.stage1b import corrupt, recovery as R
    s = stacked(DEV); c = fresh_counters(s); extra = []
    tile = None if lo is None else (lo, min(ROWS, lo + RBATCH)); served = []
    if tile is not None and (lo % RBATCH or not 0 <= lo < ROWS):
        raise ValueError(f'row tile {lo}: not a batch offset')
    saved = R.cases, R.load, R.Judge.result
    calls = [0]

    def load(path, device):
        calls[0] += 1
        if calls[0] == 1:
            return s[0]
        m = saved[1](path, device)
        R.load = saved[1]   # install() loads the veto's template part through R.load: the stock loader, not this one
        try:
            st, _, _, pm = install(m, c['monitor'], c['gate'], c['prompt'], sfired=c.get('segveto'))
        finally:
            R.load = load
        extra.append(st); pm.bypass_fired = c['bypass']
        return m

    def cases(p, n, stream, bars_):
        assert p == panel and n == ROWS
        return iter(rcases(p, n).values())

    def result(self):  # contract-v3 final_panel.reports: the owner's strict row counter
        cc, t, first = saved[2](self)
        cc['strict_rows'] = int(((self.last['ready'] < self.deadline) & ~self.faults['false_done']).sum())
        return cc, t, first
    a = SimpleNamespace(checkpoint=Path(NET['block']), sha=SHA['block'], baseline=False, suite=suite, panel=panel,
                        grade='diagnostic', abi='proof', bin=[key], precision='fp32', factor=1., conditions=[cond],
                        rows=ROWS, batch_size=RBATCH, route_seeds=[1], draws=[draw], threads=1, device=DEV, out=None,
                        bars=R.gate2.default_bars())

    def tiled(*args):
        if tile is not None and args == (0, ROWS, RBATCH) and not served:
            served.append(args); a.rows = tile[1] - tile[0]
            return builtins.range(tile[0], tile[1], RBATCH)
        return builtins.range(*args)
    R.cases, R.load, R.Judge.result = cases, load, result
    if tile is not None:
        assert 'range' not in vars(R), 'recovery defines range'
        R.range = tiled
    t0 = time.monotonic()
    try:
        try:
            rep = R.evaluate(a)
        except ValueError as e:   # every trial of this (bin, condition) is not applicable (e.g. scratch1 on a bin with no scratch)
            if str(e) != 'no eligible trials':
                raise
            rep = dict(not_applicable=True, bin=key, cond=cond, draw=draw)
    finally:
        R.cases, R.load, R.Judge.result = saved
        if 'range' in vars(R):
            del R.range
        for st in reversed(extra):
            st.close()
        fresh_counters(s)
    if tile is not None:
        if not rep.get('not_applicable') and len(served) != 1:
            raise RuntimeError(f'row tile: the batch loop was served {len(served)} times')
        rep['tile'] = dict(lo=tile[0], hi=tile[1], rows=ROWS, batch=RBATCH)
    rep['clean'] = corrupt.PANEL.get(cond, corrupt.Fault()) == corrupt.Fault()   # evaluate's blank-start test (join)
    rep['stream'] = 'deciding'; rep['veto'] = {k: dict(v) for k, v in c.items()}; rep['wall'] = time.monotonic()-t0
    return rep


# ------------------------------------------------------------------ Q and floors: quant.evaluate on the device (bare block)

QBASE = {}
_QDECK = {}


def q_deck(fr):
    """The frame's deck as panels4.deck_of, at ROWS rows per bin, the deciding stream with this read's fresh key."""
    from lfc.stage1b import quant as Q
    if fr not in _QDECK:
        panels = ('pilot',) if fr == 'editdist' else ('stage1',) if fr == FRAME else ('stage1', 'stage1-long')
        deck = []
        for p in panels:
            for key in panel_keys(p):
                if frame_of(key) == fr:
                    deck += list(Q.cases(p, ROWS, 'deciding', QCHUNK, bars(), selected=key, draw_key=DRAW_KEY))
        if not deck:
            raise ValueError('empty deck ' + fr)
        _QDECK[fr] = deck
    return _QDECK[fr]


def proxy(m, fr):
    from lfc.stage1b import integrate4 as I
    b = m.blocks[0]
    return SimpleNamespace(blocks=[b.frames[fr]], config=SimpleNamespace(heads=I.frame_heads(b.tags[fr])))


def upstream_dev(m, w, case, t, d, rec, plan, baseline):
    """quant.upstream, proof-ABI branch, with its sign tensor on the device (isafinal-v1's one device fix); m = proxy."""
    import torch
    from lfc.model import rotate
    from lfc.stage1b import quant as Q
    if case.labels is not None:
        raise ValueError('proof ABI only')
    if t not in (1, case.need+2):
        return
    _, valid, r, c, rope = d['args']; key = (case.name, case.offset, t); b = m.blocks[0]; H_ = m.config.heads
    if len(r) != len(d['q']) or w.k.shape[0] != len(valid) or rope is None:
        raise ValueError('not the probed eager block')
    co, si = rope; q = rotate(d['q'].view(-1, H_, 16), co[c], si[c]).double()
    k, v = d['kv'].reshape(*w.k.shape, 2, H_, 16).unbind(2); k = rotate(k, co, si).double(); pool = d['a'][0].view(-1, H_, 16)

    def record_q(row, j, h, keep, tag):
        val, g, o = Q.address(q[j, h], k[row, :, h], valid[row], keep)
        gap = float(q[j, h] @ (k[row, g, h]-k[row, o, h]))/4
        rec.put(tag, val.reshape(1), lambda _: dict(bin=case.name, t=t, row=case.offset+row, col=int(c[j]), head=h, required_key=g,
                                                    outsider_key=o, gap_nats=gap))

    def record_z(row, j, units, sign, tag):
        a = b.mlp[0].weight[units].double().norm(dim=-1)*d['u'][0][j].double().norm()
        z = d['z'][j, units].double()*sign
        z = (z/a.masked_fill(a == 0, 1.)).masked_fill(a == 0, 0.)
        rec.put(tag, z, lambda i: dict(bin=case.name, t=t, row=case.offset+row, col=int(c[j]), unit=int(units[i]),
                                       desired_sign=int(sign[i]), pre_gelu=float(d['z'][j, units[i]])))
    for row in range(len(valid)):
        j = int(torch.where((r == row) & (w.k[r, c] == 3))[0][0]); pk = (*key, row)
        if baseline:
            z = d['z'][j]; effect = torch.nn.functional.gelu(z).abs()*b.mlp[2].weight.norm(dim=0)
            active = (z > 0) & (b.mlp[0].weight.norm(dim=1) > 0) & (effect > 0)
            unit = int(effect.masked_fill(~active, -1).argmax()) if active.any() else None
            score = torch.einsum('hd,lhd->hl', q[j], k[row])/4
            keep = ((score >= score[:, valid[row]].amax(1, keepdim=True)-1.) & valid[row]); viable = (valid[row] & ~keep).any(-1)
            values = pool[j]-v[row, valid[row]].mean(0)
            strength = torch.einsum('ohd,hd->ho', b.out.weight.view(-1, H_, 16), values).norm(dim=1)
            viable &= strength > 0; head = int(strength.masked_fill(~viable, -1.).argmax()) if viable.any() else None
            plan[pk] = (unit, head, keep[head].clone() if head is not None else None)
        unit, head, keep = plan[pk]
        if unit is not None:
            record_z(row, j, [unit], torch.ones(1, dtype=torch.float64, device=d['z'].device), 'mlp/live')
        if head is not None:
            record_q(row, j, head, keep, 'qk/live')


def q_evaluate(m, fr, deck_, *, variant='nearest', seed=1701, act=False, plan=None, baseline=False, clean=None):
    """quant.evaluate (proof ABI, no early exit, no noise) with tensors on m's device; ProofRead on CPU log-probs; the
    frame_observer's tapped/Planes (patched into quant by the caller's context)."""
    import torch
    from lfc import gate
    from lfc.stage1b import corrupt, quant as Q, recovery as R
    dev = next(m.parameters()).device
    bins_ = {}; agg = Counter(); minima = Q.Minimum(); planes = Q.Planes(m); px = proxy(m, fr)
    for case in deck_:
        if case.labels is not None:
            raise ValueError('proof ABI only')
        x, k, _ = gate.tensors(case.b, m.config, dev); w = R.Wire(m, x, k); cols = torch.where(w.wr[0])[0]
        if not (w.k == w.k[:1]).all():
            raise ValueError('nonuniform geometry')
        p = Q.ProofRead(case, cols.cpu()); z = w.x0; trial = Counter(); local = Q.Minimum()
        cs = corrupt.seed_for(seed, case.name, case.offset)
        with Q.activation8(m, act, variant, cs), Q.tapped(m) as tap:
            for t, rt in enumerate(w.routes(case.hold, 1), 1):
                z, lp = w.tick(z, rt)
                upstream_dev(px, w, case, t, tap, local, plan, baseline)
                if t < case.need+2:
                    continue
                lp = lp[:, cols]; loc = dict(bin=case.name, t=t, offset=case.offset)
                counts, allow = p.inspect(lp.cpu(), True)
                trial.update(counts)
                planes.measure(local, tap['end'][:, cols], cols, loc, y=None, allow=allow.to(dev))
        times = [1, case.need+2]
        if baseline:
            match = {kk: vv.copy() for kk, vv in local.fields.items() if kk != 'readout'}
        else:
            matched = Q.Minimum(); wc = R.Wire(clean, x, k); zc = wc.x0
            rows, columns = torch.where(wc.wr)
            for t, rt in enumerate(wc.routes(max(times), 1), 1):
                if t in times:
                    with Q.activation8(m, act, variant, corrupt.seed_for(cs, 'matched', t)), Q.tapped(m) as d:
                        m.blocks[0](zc, wc.valid, rows, columns, wc.rope)
                        upstream_dev(px, wc, case, t, d, matched, plan, False)
                if t < max(times):
                    zc, _ = wc.tick(zc, rt)
            match = matched.fields
        local.fields.update({'matched/'+kk: vv for kk, vv in match.items()})
        agg.update(trial)
        row = bins_.setdefault(case.name, dict(data_key=case.key, rows=0, need=case.need, hold=case.hold, counts=Counter(), margins={}))
        row['rows'] += len(k); row['counts'].update(trial)
        for dest in (row['margins'], minima.fields):
            for field, rec in local.fields.items():
                zz = dest.setdefault(field, dict(n=0, min=None, worst=None)); zz['n'] += rec['n']
                if zz['min'] is None or rec['min'] < zz['min']:
                    zz.update(min=rec['min'], worst=rec['worst'])
    exact = not (agg['bad'] or agg['status_bad'] or agg['answer_bad'] or agg['unstable_done'])
    fs = minima.fields
    if 'readout' not in fs:
        raise ValueError('missing readout probe')
    worst = min(fs, key=lambda f: fs[f]['min'])
    return dict(**agg, exact=exact, min_readout_margin=fs['readout']['min'], min_margin=fs[worst]['min'],
                worst=dict(reader=worst, **fs[worst]['worst']), margins=fs, bins=bins_)


def on_device(cpu_model):
    """A fresh DEV load of the block with cpu_model's (projected or perturbed) parameters copied in by name."""
    import torch
    from lfc.stage1b import recovery as R
    if DEV == 'cpu':
        return cpu_model
    m = R.load(Path(NET['block']), DEV); src = dict(cpu_model.named_parameters())
    assert set(src) == {n for n, _ in m.named_parameters()}
    with torch.no_grad():
        for n, q in m.named_parameters():
            q.copy_(src[n])
    return m


def q_unit(fr, k, part=None):
    """Grid k of quant.jobs() on the frame's deck, guarded: each grid's projected block (CPU-drawn, copied to DEV) carries
    the stack with isamargin-v1's Q-grid protocol (frame monitor mirror=True, the twin on its own act8 grid on act8
    settings; prompt veto on top). The FP32 baseline (grid 0, guarded the same way) runs first in this worker and gives the
    plan and the reference, as panels4.q_item does per frame. The matched replay reads the bare clean block (stock)."""
    import panels4
    import torch
    from lfc.stage1b import quant as Q, recovery as R
    jobs = list(Q.jobs()); assert len(jobs) == 51 and jobs[0] == ('fp32', 'nearest', 1701, False)
    t0 = time.monotonic(); base = bare(DEV)
    deck = q_deck(fr) if part is None else q_deck(fr)[part::QPARTS[fr]]
    if not deck:
        raise ValueError(f'empty part {part} of {fr}')
    qb = fr if part is None else (fr, part)

    def guarded(m, job, tag, **kw):
        c = dict(monitor=Counter(), gate=Counter(), prompt=Counter()); cur = {}
        st, mon, _, _ = install(m, c['monitor'], c['gate'], c['prompt'], mirror=True)
        with st, IM.twin_act8(mon, m, job[1], job[2], cur), torch.inference_mode():
            r = q_evaluate(m, fr, IM.track(deck, mon, cur, tag)(), **kw)
        return r, dict({n: dict(v) for n, v in c.items()}, twin_act8=cur.get('twin_act8', 0))
    with panels4.frame_observer(fr):
        if qb not in QBASE:
            plan = {}
            ref, v0 = guarded(R.load(Path(NET['block']), DEV), jobs[0], 'ref', plan=plan, baseline=True, clean=base)
            QBASE[qb] = (plan, ref, v0, time.monotonic()-t0)
        plan, ref, v0, base_wall = QBASE[qb]
        mode, var, seed, act = jobs[k]; veto = v0
        if k == 0:
            r = deepcopy(ref)
        else:
            mc = R.load(Path(NET['block']), 'cpu'); Q.project(mc, mode, var, seed); mm = on_device(mc)
            try:
                r, veto = guarded(mm, jobs[k], f'{fr}/{k}', variant=var, seed=seed, act=act, plan=plan, clean=base)
            except (ValueError, FloatingPointError) as e:   # a failed grid is a result (panels4.q_item)
                r = dict(error=f'{type(e).__name__}: {e}', exact=False); veto = None
            del mm, mc
        if 'error' not in r:
            Q.compare(r, ref)
    return dict(frame=fr, grid=k, setting='/'.join([mode, var, str(seed)]+(['act8'] if act else [])), draw_key=DRAW_KEY,
                rows=ROWS, chunk=QCHUNK, bins=sorted({c.name for c in deck}), part=part, parts=QPARTS.get(fr) if part is not None else None,
                cases=[[c.name, c.offset] for c in deck], result=jsonable(r), veto=veto,
                baseline_wall=base_wall, wall=time.monotonic()-t0)


def qg_evaluate(m, deck_, *, noise=None, seed=1701, scale=0.):
    """quant.evaluate(early=True) on m's device; ProofRead on CPU log-probs; state draws from R.noise_gens(cs, DEV)."""
    import torch
    from lfc import gate
    from lfc.stage1b import corrupt, quant as Q, recovery as R
    dev = next(m.parameters()).device; agg = Counter(); seen = set()
    for case in deck_:
        x, k, _ = gate.tensors(case.b, m.config, dev); w = R.Wire(m, x, k); cols = torch.where(w.wr[0])[0]
        p = Q.ProofRead(case, cols.cpu()); z = w.x0; seen.add(case.name)
        # the state draw's seed only when there is a state draw (origin and weight pass seed None; q742 qg|chase|origin)
        gs = R.noise_gens(corrupt.seed_for(seed, case.name, case.offset), DEV) if noise == 'state' else None
        for t, rt in enumerate(w.routes(case.hold, 1), 1):
            z, lp = w.tick(z, rt, noise='state' if gs else None, gens=gs, factor=scale/R.STATE if gs else 1.)
            if t < case.need+2:
                continue
            counts, _ = p.inspect(lp[:, cols].cpu(), False)
            if counts['bad'] or counts['status_bad'] or counts['answer_bad'] or counts['unstable_done']:
                return {'exact': False, 'first_failure': dict(bin=case.name, t=t, offset=case.offset, **counts)}
            agg.update(counts)
    if not agg or not seen:
        raise ValueError('empty panel')
    return dict(exact=not (agg['bad'] or agg['status_bad'] or agg['answer_bad'] or agg['unstable_done']), counts=agg)


def qg_unit(fr, what):
    """One Gaussian floor (quant.gaussian_brackets' first points, early exit) on the frame's deck with the deployed stack
    (mirror=False; the twin draws no noise): origin and state on the cached stacked block, weight on a CPU-drawn copy."""
    import torch
    from lfc.stage1b import corrupt, quant as Q, recovery as R
    t0 = time.monotonic(); d = q_deck(fr); axis = seed = scale = None; extra = None
    s = stacked(DEV); c = fresh_counters(s); m = s[0]
    try:
        if what != 'origin':
            axis, seed = what.split('/'); seed = int(seed); scale = FLOORS[axis]
            assert seed in Q.SEEDS
            if axis == 'weight':
                mc = R.load(Path(NET['block']), 'cpu')
                with torch.no_grad():
                    for name, v in sorted(mc.named_parameters()):
                        gen = torch.Generator().manual_seed(corrupt.seed_for(seed, 'gaussian', name))
                        v.copy_(corrupt.gaussian(v, scale, gen, rows=False))
                m = on_device(mc); extra, *_ = install(m, c['monitor'], c['gate'], c['prompt'], sfired=c.get('segveto'))
        with torch.inference_mode():
            r = qg_evaluate(m, d, noise=axis, seed=seed, scale=scale or 0.)
    finally:
        if extra is not None:
            extra.close()
        fresh_counters(s)
    return dict(frame=fr, test=what, axis=axis, seed=seed, scale=scale, chunk=QCHUNK, rows=ROWS, draw_key=DRAW_KEY,
                device=DEV, exact=bool(r['exact']), result=jsonable(r), veto={n: dict(v) for n, v in c.items()},
                wall=time.monotonic()-t0)


# ------------------------------------------------------------------ H: common-rules metrics 5 and 6 (hold.py protocol)

def h_cases(fr):
    """The frame's Q deck cases at offset 0: the first QCHUNK rows of every bin (one h unit each)."""
    return [c for c in q_deck(fr) if c.offset == 0]


def h_bins(fr):
    """The frame's Q-deck bins in q_deck order, without drawing the deck (manifest)."""
    panels = ('pilot',) if fr == 'editdist' else ('stage1',) if fr == FRAME else ('stage1', 'stage1-long')
    return [k for p in panels for k in panel_keys(p) if frame_of(k) == fr]


def h_unit(fr, j):
    """One deck case (bin j's first QCHUNK rows) on the stacked block, no noise, route 1, held to HOLD_MULT x need ticks,
    read by qg_evaluate (quant.ProofRead every tick from need + 2: wrong answer, STATUS other than DONE, checker floor,
    unstable DONE; the case stops at its first failing tick). The join derives A5 (exact through k x need, k doubling
    from 8 to HOLD_MULT: the first failing doubling) and A6 (exact and stable DONE through 10x and 100x need)."""
    import torch
    from dataclasses import replace
    t0 = time.monotonic(); cs = h_cases(fr)
    if len(cs) != len(h_bins(fr)):
        raise ValueError(f'h {fr}: {len(cs)} offset-0 cases for {len(h_bins(fr))} bins')
    case = cs[j]; s = stacked(DEV); c = fresh_counters(s)
    try:
        with torch.inference_mode():
            r = qg_evaluate(s[0], [replace(case, hold=HOLD_MULT*case.need)], noise=None, seed=None, scale=0.)
    finally:
        fresh_counters(s)
    f = r.get('first_failure')
    return dict(frame=fr, j=j, bin=case.name, offset=case.offset, rows=ROWS, case_rows=len(case.floors), need=case.need,
                mult=HOLD_MULT, hold=HOLD_MULT*case.need, draw_key=DRAW_KEY, device=DEV, first_failure=jsonable(f),
                first_x_need=f['t']/case.need if f else None, veto={n: dict(v) for n, v in c.items()},
                wall=time.monotonic()-t0)


# ------------------------------------------------------------------ manifest and pool

R_PANELS = ('stage1', 'stage1-long', 'editdist', 'editdist-long')
W_PANELS = ('stage1', 'pilot')
# relative cost per unit for ordering (largest first) and the first deadline estimate. Kit 4, from kit 2/3 cells: q countsort
# ~500 s and qg chase ~170 s on a 5070 (3 workers); a whole ISA q unit (FP32 baseline + 1 grid) did not finish in 1,262 s
# on a 3090 (q750), so ISA q units are split by deck case (QPARTS)
FRAME_COST = dict(isa=10., chase=3., editdist=2., countsort=3., dyck=2., tables=1., copy=.5, bind=.5)
# q units split into P parts of the frame's deck, cases j::P (case = one 128-row chunk of one bin). Exact: quant's plan,
# seeds and minima are per case, so the join recovers the whole grid by summing counts and taking minima over parts, and
# recomputes every retained ratio from the merged absolute minima (grid 0's parts merged the same way). ISA's deck at
# 1,024 rows: 2 bins x 8 cases = 16 cases, 2 per part.
QPARTS = dict(isa=8)


def manifest():
    from lfc.stage1b import corrupt as F, integrate4 as I, quant as Q, recovery as R
    us = []
    tiles = range(0, ROWS, RBATCH)   # kit 5: r and w by row tile (one batch each)
    for p in R_PANELS:
        us += [f'r|{p}|{k}|{c}|{d}|{i}' for k in panel_keys(p) for c in F.PANEL for d in R.DRAWS for i in tiles]
    for p in W_PANELS:
        us += [f'w|{p}|{k}|{a}|{d}|{i}' for k in panel_keys(p) for a in R.WELLS for d in R.DRAWS for i in tiles]
    us += [f'h|{fr}|{j}' for fr in I.ORDER for j in range(len(h_bins(fr)))]
    us += [f'q|{fr}|{g}' + (f'|{j}' if fr in QPARTS else '') for fr in I.ORDER for g in range(len(list(Q.jobs())))
           for j in range(QPARTS.get(fr, 1))]
    us += [f'qg|{fr}|{t}' for fr in I.ORDER for t in ['origin'] + [f'{ax}/{sd}' for ax in FLOORS for sd in Q.SEEDS]]
    v2 = W.v2panels(); cost = v2.gmanifest(bare('cpu'))
    for key in sorted(cost, key=lambda k: -cost[k]):
        for lo in range(0, ROWS, G1_TILE):
            # seed 2 on tile 0 only, every bin (kit 4; kits 2-3: ISA and recast only): a one-block bank draws zero routes for
            # any seed, so the seeds are identical by construction; the join carries seed 1 to seed 2 on the other tiles only
            # if every bin's tile-0 seed-2 record equals its seed-1 record
            seeds = '1' if lo else '1,2'
            us.append(f'g1|{key}|{lo}|{seeds}')
    return sorted(us, key=lambda u: -unit_cost(u, cost))


def unit_cost(u, g1cost=None):
    kind, *a = u.split('|')
    if kind == 'g1':
        return (g1cost or {}).get(a[0], 1.)*G1_TILE/256*len(a[2].split(','))/10.
    fr = a[0] if kind in ('q', 'qg', 'h') else frame_of(a[1])
    base = dict(r=4., w=3., q=6., qg=8., h=16.)[kind]
    return base*FRAME_COST[fr]/(QPARTS[fr] if kind == 'q' and len(a) > 2 else ROWS//RBATCH if kind in ('r', 'w') and len(a) > 4
                                else 1)


def shard(units, j, P):
    """Shard j of P, deterministic. Q and floors: contiguous runs in frame order (ISA first), cut at equal estimated cost, so
    each worker builds few frame baselines; other kinds: round robin over the given order (the manifest's, largest first:
    deterministic, since the G1 cost table is a closed formula)."""
    from lfc.stage1b import integrate4 as I
    if not 0 <= j < P:
        raise ValueError('shard')
    if all(u.split('|')[0] in ('q', 'qg') for u in units):
        rank = {f: i for i, f in enumerate(sorted(I.ORDER, key=lambda f: (-FRAME_COST[f], f)))}
        def key(u):
            k, f, *r = u.split('|')
            return (rank[f], k, int(r[1]) if len(r) > 1 else 0, int(r[0])) if k == 'q' else (rank[f], k, 0, r[0])
        order = sorted(units, key=key); total = sum(unit_cost(u) for u in order); out, cum = [], 0.
        for u in order:
            if min(P-1, int(P*cum/total)) == j:
                out.append(u)
            cum += unit_cost(u)
        return out
    return units[j::P]


def perform(unit):
    import torch
    t0 = time.monotonic(); kind, *a = unit.split('|')
    if kind == 'par':
        torch.set_num_threads(THREADS if PAR_REF.exists() else PAR_THREADS); r = par()
    elif kind == 'g1':
        r = g1(a[0], int(a[1]), [int(s) for s in a[2].split(',')])
    elif kind == 'r':
        r = r_unit(a[0], a[1], 'recovery', a[2], int(a[3]), int(a[4]) if len(a) > 4 else None)
    elif kind == 'w':
        r = r_unit(a[0], a[1], 'wells', a[2], int(a[3]), int(a[4]) if len(a) > 4 else None)
    elif kind == 'h':
        r = h_unit(a[0], int(a[1]))
    elif kind == 'q':
        r = q_unit(a[0], int(a[1]), int(a[2]) if len(a) > 2 else None)
    elif kind == 'qg':
        r = qg_unit(a[0], a[1])
    else:
        raise ValueError(unit)
    torch.set_num_threads(THREADS)
    peak = None
    if DEV.startswith('cuda'):
        peak = torch.cuda.max_memory_allocated()/2**30; torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()
    return dict(unit=unit, ok=True, wall=time.monotonic()-t0, pid=os.getpid(), peak_gib=peak, result=jsonable(r))


OOM_WAIT = 60   # q752 scfg1: long ISA G1 tiles hit CUDA OOM while peer workers peaked; one retry after their peak passes


def safe(unit):
    for attempt in (0, 1):
        try:
            return perform(unit)
        except Exception as e:
            err = traceback.format_exc()[-4000:]
            try:
                import torch
                if DEV.startswith('cuda'):
                    torch.cuda.empty_cache()
            except Exception:
                pass
            if attempt or type(e).__name__ != 'OutOfMemoryError':
                return dict(unit=unit, ok=False, pid=os.getpid(), error=err, attempts=attempt+1)
            time.sleep(OOM_WAIT)   # same unit, same keyed draws; every context manager restored on the way out


def jsonable(x):
    import numpy as np
    import torch
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    if isinstance(x, torch.Tensor):
        return jsonable(x.tolist())
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x); return x if math.isfinite(x) else repr(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return x


def gpu_name():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


EST = dict(par=900, g1=300, r=300, w=300, q=600, qg=900, h=1800)


def run(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    nets = dict(block=a.block, part=a.part, veto=a.veto, pv=a.pv, sv=a.sv)
    journal = out/'journal.jsonl'; done = set()
    if journal.exists():
        for line in journal.read_text().splitlines():
            rec = json.loads(line)
            if rec.get('ok') and (rec['unit'] != 'par' or rec['result'].get('ok')):
                done.add(rec['unit'])
    init_worker(nets, 'cpu', 1, a.draw_key, a.rows, a.tile, a.rbatch)   # parent: pins, manifest (CPU only)
    units = json.loads(Path(a.units).read_text()) if a.units else manifest()
    if a.kinds:
        units = [u for u in units if u.split('|')[0] in a.kinds.split(',')]
    if a.only:
        units = [u for u in units if any(s in u for s in a.only.split(','))]
    if a.shard:
        units = shard(units, *map(int, a.shard.split('/')))
    if a.skip:
        done |= set(json.loads(Path(a.skip).read_text())) - {'par'}
    done |= {u.rsplit('|', 1)[0] + '|1' for u in done if u.startswith('g1|') and u.endswith('|1,2')}
    (out/'manifest.json').write_text(json.dumps(dict(units=len(units), skipped=len(done & set(units)))) + '\n')
    ctx = multiprocessing.get_context('spawn')
    pool = ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=init_worker,
                               initargs=(nets, a.device, a.threads, a.draw_key, a.rows, a.tile, a.rbatch))
    t0 = time.monotonic(); deadline = a.deadline or time.time() + a.budget; log = journal.open('a'); walls = {}

    def key(u):
        kind, *r = u.split('|')
        return kind, (r[0] if kind in ('q', 'qg', 'h') else frame_of(r[1]) if kind in ('r', 'w') else
                      frame_of(r[0]) if kind == 'g1' else '')

    def est(u):
        w = walls.get(key(u))
        if w:
            return max(w)
        return EST[key(u)[0]]   # first of its (kind, frame): the base guess; the walls of its kind's landed units after

    def put(rec):
        log.write(json.dumps(rec, separators=(',', ':'), allow_nan=False) + '\n'); log.flush()
        print('UNIT', rec['unit'], 'ok' if rec['ok'] else 'FAIL', round(rec.get('wall', 0)), flush=True)
        if not rec['ok']:
            print(rec['error'], flush=True)
    todo = [u for u in units if u not in done]
    left = []; failed = None
    try:
        # kit 5: par runs in the pool beside the units (one worker). A failed par stops the cell; units journaled before
        # that are kept as text but are not gated (join.load, cert_submit.landed_units need this journal's par ok)
        fs = {pool.submit(safe, 'par'): 'par'} if a.device != 'cpu' or a.par else {}
        while todo or fs:
            now = time.time()
            while todo and len(fs) < a.workers:
                u = next((u for u in todo if now + est(u) < deadline - 120), None)
                if u is None:
                    break
                todo.remove(u); fs[pool.submit(safe, u)] = u
            if not fs:
                break
            rest = deadline - 60 - time.time()
            if rest <= 0:
                break
            fin, _ = wait(fs, timeout=min(30, rest), return_when=FIRST_COMPLETED)
            for f in fin:
                u = fs.pop(f); rec = f.result(); put(rec)
                if u == 'par':
                    if not (rec['ok'] and rec['result']['ok']):
                        failed = 'par: the device stack differs from the CPU reference'
                    continue
                if rec['ok']:
                    walls.setdefault(key(u), []).append(rec['wall'])
            if failed:
                break
        left = todo + [u for u in fs.values() if u != 'par']
    finally:
        for p in list(getattr(pool, '_processes', {}).values()):
            p.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        log.close()
    summary = dict(started=t0, wall=time.monotonic()-t0, deadline=deadline, workers=a.workers, rows=a.rows, tile=a.tile, shard=a.shard,
                   units=len(units),
                   device=a.device, draw_key=a.draw_key, kinds=a.kinds, only=a.only, skipped=len(done), not_done=left,
                   par_failed=failed, rbatch=RBATCH, sv=NET.get('sv') and sha(NET['sv']),
                   journal=hashlib.sha256(journal.read_bytes()).hexdigest())
    (out/'cell-summary.json').write_text(json.dumps(summary) + '\n')
    print('DONE left', len(left), flush=True)
    if failed:
        raise SystemExit(failed)


def main():
    global ROWS, G1_TILE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('run', 'manifest', 'parref'))
    for k in ('block', 'part', 'veto', 'pv'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--sv', help='segveto file (kit 5 stack); pinned by SHA["sv"] at 1,024 rows')
    p.add_argument('--rbatch', type=int, default=RBATCH, help='R/W batch = row tile (smokes: rows/4)')
    p.add_argument('--units', help='JSON list of units (default: the full manifest)')
    p.add_argument('--kinds', help='comma list of unit kinds')
    p.add_argument('--only', help='comma list of substrings: keep matching units')
    p.add_argument('--skip', help='JSON list of units already landed')
    p.add_argument('--shard', help='J/P: keep shard J (0-based) of P of the selected units')
    p.add_argument('--deadline', type=float, help='absolute epoch (cells); default now + --budget')
    p.add_argument('--budget', type=float, default=3000)
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--rows', type=int, default=ROWS, help='rows per bin; < 1024 is a smoke, never a deciding read')
    p.add_argument('--tile', type=int, default=G1_TILE)
    p.add_argument('--par', action='store_true', help='run the par gate on CPU too (smoke)')
    p.add_argument('--draw-key', required=True)
    p.add_argument('--out', default=os.environ.get('PROBE_OUT', 'out'))
    p.add_argument('--ship', nargs='*', help='remote_run ship list (ignored)')
    a = p.parse_args()
    ROWS, G1_TILE = a.rows, a.tile
    nets = dict(block=a.block, part=a.part, veto=a.veto, pv=a.pv, sv=a.sv)
    if a.action == 'parref':
        import torch
        init_worker(nets, 'cpu', 1, a.draw_key, a.rows, a.tile, a.rbatch)
        torch.set_num_threads(1); r = parref(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        (out/'par-ref.json').write_text(json.dumps(r, sort_keys=True) + '\n')
        print('parref', [(t['bin'], t['mode'], round(t['wall'])) for t in r['tiles']]); return
    if a.action == 'manifest':
        init_worker(nets, 'cpu', 1, a.draw_key, a.rows, a.tile, a.rbatch)
        us = manifest(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        (out/'manifest-units.json').write_text(json.dumps(us) + '\n')
        print(len(us), Counter(u.split('|')[0] for u in us)); return
    run(a)


if __name__ == '__main__':
    main()
