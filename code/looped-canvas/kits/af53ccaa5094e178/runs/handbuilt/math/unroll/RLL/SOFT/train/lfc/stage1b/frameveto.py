"""Frame-scoped DONE veto on a merged switch block (opus-lfc1b-vetoint-v1, row 211). CPU FP32; no optimizer.

doneveto.py certifies one veto file per standalone part. Its Monitor pairs the twin with the model by parameter name,
its margin gate taps blocks[0].mlp[1] and it claims on every row. integrate4.Switch serves 8 frames from one block, so
none of that holds there (scaletie-v2 README, Task 4, blockers 1-3). This module scopes one part's certified file to
its frame. doneveto.py and the file's tensors are unchanged.

  FrameMonitor  doneveto.Monitor. The twin is the part's twin, loaded by doneveto.load on the standalone part (the file's
                own template), with mirror off: the twin keeps the file's tensors. A row is in scope iff the block
                dispatched it to the frame in this call: the frame's own forward pre-hook sees rows[keep], keep =
                Switch.scope's selector for the frame, so it is the forward's own g (act8's entry rounding included).
                Only rows in scope can claim DONE. Every other row passes untouched; when no row in scope claims DONE,
                logp returns the readout's own tensor.
  FrameGate     confidence.Gate (margin gate) with its hinge tap on blocks.0.frames.<frame>.mlp[1] (z rows = the frame's
                kept cells, from the same pre-hook) and both tests applied only to rows in scope. fired['rows'] counts
                gated rows as Gate does; fired['swaps'] counts the STATUS cells it changed (DONE above EMPTY).
  mirror=True   (common-mode families only) the twin copies the writer's tensors of the frame through the name map of
                frame_view: twin blocks.0.X <- blocks.0.frames.<frame>.X, ends.<e>.X <- ends.<e>.part.<frame>.X, read
                from the writer's per-wire view (chipgen.per_wire for a generated chart, scale_tie2.expand for a tied
                one), so a tied or generated tensor reaches the twin as the writer's forward reads it.
  install       the exported veto on a fresh merged block: (ExitStack, monitor).
  autobind      binds every recovery.Wire built on the monitored block while it is active (quant.evaluate builds its
                own wires per case).
  export        writes a frame-bound veto file: the part's file, tensor for tensor, plus metadata naming the frame and
                the block (schema stays doneveto's, so doneveto.load reads it unchanged).
"""
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from .. import vocab as V
from . import confidence as C, doneveto as D, recovery as R

SCHEMA = 'lfc.frameveto/1'  # metadata tag added by export(); the tensors stay doneveto's
DONE = D.DONE
ENDS = ('embed', 'pos', 'norm', 'readout')


def per_wire(m):
    """The writer's per-wire view: chipgen.per_wire (generated chart), scale_tie2.expand (tied chart), else m itself."""
    c = m.config
    if getattr(c, 'chip_chart', ''):
        from lfc import chipgen as G
        return G.per_wire(m)
    if getattr(c, 'scale_tie', ''):
        from . import scale_tie2 as T
        return T.expand(m)
    return m


def frame_view(m, frame, wide=None):
    """{twin name: tensor} for every parameter and buffer of `frame` in the per-wire view of m (wide: that view, if
    already built). Names map blocks.0.frames.<frame>.X -> blocks.0.X and ends.<e>.part.<frame>.X -> ends.<e>.X."""
    wide = per_wire(m) if wide is None else wide; out = {}
    pre = {f'blocks.0.frames.{frame}.': 'blocks.0.', **{f'ends.{e}.part.{frame}.': f'ends.{e}.' for e in ENDS}}
    for n, t in (*wide.named_parameters(), *wide.named_buffers()):
        for p, q in pre.items():
            if n.startswith(p): out[q + n[len(p):]] = t.detach(); break
    return out


class FrameMonitor(D.Monitor):
    """doneveto.Monitor scoped to one frame of a Switch block (see the module docstring). Wires are looked up by their
    `valid` tensor (bind() or autobind() first). own = (d, t): the twin holds theta + t d (independent weight draw);
    else mirror=True: the twin copies the writer's tensors of the frame (common mode); mirror=False: the twin keeps its
    stored tensors (deployment)."""
    def __init__(self, m, twin, *, frame, kat=(), snap=D.SNAP, own=None, theta=None, wires=None, fired=None,
                 mirror=False, look=1, rules=None):
        if int(look) < 1: raise ValueError('look >= 1')
        self.m, self.twin, self.kat, self.own, self.theta, self.mirror = m, twin, tuple(kat), own, theta, mirror
        self.frame, self.rules, self.look = frame, rules, int(look)
        self.fb = m.blocks[0].frames[frame]  # KeyError: not a Switch block or no such frame
        self.log_snap = float(np.log(snap)); self.wires = {} if wires is None else wires
        self.fired = Counter() if fired is None else fired
        self.pairs = [(n, p, None) for n, p in twin.named_parameters()]
        self.noise = self.ctx = None; self.kat_cache = {}; self.version = 0; self.seen = None; self.rc = None
        self.frows = None

    def __enter__(self):
        self.h = [self.m.blocks[0].register_forward_pre_hook(self._block), self.fb.register_forward_pre_hook(self._frame)]
        self.had = 'logp' in vars(self.m.ends); self.orig = self.m.ends.logp; self.m.ends.logp = self.logp
        self.sync(); return self

    def __exit__(self, *exc):
        for h in self.h: h.remove()
        if self.had: self.m.ends.logp = self.orig
        else: del self.m.ends.logp

    def sync(self):
        with torch.no_grad():
            if self.own is not None:
                if self.seen != 'own':
                    d, t = self.own
                    for n, p, _ in self.pairs: p.copy_(self.theta[n] + t*d[n])
                    self.seen = 'own'; self.version += 1
                return
            if not self.mirror: return
            v = tuple(q._version for q in self.m.parameters())
            if v != self.seen:
                src = frame_view(self.m, self.frame)
                for n, p, _ in self.pairs: p.copy_(src[n])
                self.seen = v; self.version += 1

    def _block(self, _, args):
        self.rc = (args[1], args[2], args[3]); self.frows = None

    def _frame(self, _, args):
        self.frows = args[2]

    def logp(self, h, temperature):
        lp = self.orig(h, temperature)
        if self.rc is None: raise RuntimeError('monitor: readout without a block call')
        valid, rows, cols = self.rc; frows = self.frows; self.rc = self.frows = None
        if frows is None: return lp  # the block dispatched no row to this frame
        B, T = lp.shape[:2]; bi = torch.arange(B)
        scope = torch.zeros(B, dtype=torch.bool); scope[frows.long()] = True
        first = torch.full((B,), T, dtype=torch.long).scatter_reduce(0, rows.long(), cols.long(), 'amin')
        sc = first.clamp_max(T-1)
        claim = scope & (first < T) & (lp[bi, sc, DONE] > lp[bi, sc, V.EMPTY]).detach()
        if not bool(claim.any()): return lp
        fire = claim & ~self.check(lp.detach(), valid, sc, claim)
        if not bool(fire.any()): return lp
        out = lp.clone(); r, c = bi[fire], sc[fire]
        a, b = lp[r, c, DONE], lp[r, c, V.EMPTY]
        out[r, c, DONE], out[r, c, V.EMPTY] = b, a
        return out


class FrameGate(C.Gate):
    """confidence.Gate on one frame of a Switch block: hinge tap on blocks.0.frames.<frame>.mlp[1], both tests (and
    the optional status test) applied only to rows the block dispatched to the frame."""
    def __init__(self, m, *, frame, readout=None, hinge=None, status=None, tap=None):
        super().__init__(m, readout=readout, hinge=hinge, status=status, tap=tap)
        self.frame = frame; self.fb = m.blocks[0].frames[frame]

    def __enter__(self):
        b = self.m.blocks[0]; self.rc = self.frows = self.z = None
        self.h = [b.register_forward_pre_hook(self._block), self.fb.register_forward_pre_hook(self._frame)]
        if self.hinge is not None:
            if self.tap is None or self.tap.ref is None: raise ValueError('hinge gate needs a calibrated Tap')
            self.h.append(self.fb.mlp[1].register_forward_pre_hook(self._gelu))
        self.orig = self.m.ends.logp; self.m.ends.logp = self.logp
        return self

    def _block(self, _, args):
        self.rc = (args[2].detach(), args[3].detach()); self.z = None; self.frows = None

    def _frame(self, _, args):
        self.frows = args[2].detach()

    def logp(self, h, temperature):
        lp = self.orig(h, temperature); rows, cols = self.rc; frows = self.frows
        if frows is None: return lp
        B, T = lp.shape[:2]
        scope = torch.zeros(B, dtype=torch.bool); scope[frows.long()] = True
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
            if self.z is None or len(self.z) != len(frows): raise ValueError('hinge tap shape mismatch')
            r = (self.z.abs()/tap.ref.clamp_min(1e-30))[:, tap.live]
            rc = r.amin(1) if r.shape[1] else torch.full((len(frows),), math.inf)
            fire |= torch.full((B,), math.inf).scatter_reduce(0, frows.long(), rc.float(), 'amin') < self.hinge
        sidx = flat[status]; srow = rows[status].long()
        if self.status is not None:
            st = cell[status]; sg = st[:, DONE] - st.scatter(-1, torch.full((len(st), 1), DONE), -math.inf).amax(-1)
            fire[srow] |= sg < self.status
        fire &= scope
        hit = sidx[fire[srow]]
        if not len(hit): return lp
        self.fired['rows'] += int(fire.sum())
        out = lp.reshape(B*T, -1).clone(); a, b = out[hit, DONE].clone(), out[hit, V.EMPTY].clone()
        swap = a > b  # only where DONE outranks EMPTY: STATUS then reads EMPTY with DONE's mass
        self.fired['swaps'] += int(swap.sum())  # rows the gate changed ('rows' also counts gated rows already EMPTY)
        out[hit[swap], DONE], out[hit[swap], V.EMPTY] = b[swap], a[swap]
        return out.view_as(lp)


@contextmanager
def autobind(mon):
    """Bind every recovery.Wire built on mon.m while active (quant.evaluate builds one per case)."""
    init = R.Wire.__init__

    def wrapped(w, model, *a, **k):
        init(w, model, *a, **k)
        if model is mon.m: mon.wires[id(w.valid)] = (w.valid, w)
    R.Wire.__init__ = wrapped
    try:
        yield mon
    finally:
        R.Wire.__init__ = init


def install(m, path, part, *, frame=None, trials=(), fired=None, gate_fired=None, mirror=False):
    """The exported veto on a fresh merged block m, for good (an ExitStack: close() removes it). part: a fresh load of the
    standalone part the file was certified on (doneveto.load's template). frame: the file's own 'frame' field if None."""
    tw, gate, ref, kat, snap, meta = D.load(path, part)
    frame = frame or meta.get('frame')
    if frame is None: raise ValueError('frame veto: no frame given and none in the file')
    if meta.get('frame', frame) != frame: raise ValueError(f'frame veto: file is bound to {meta["frame"]}, not {frame}')
    st = ExitStack()
    if gate is not None:
        g = FrameGate(m, frame=frame, tap=ref, **gate)
        if gate_fired is not None: g.fired = gate_fired
        st.enter_context(g)
    mon = FrameMonitor(m, tw, frame=frame, kat=kat, snap=snap, fired=fired, mirror=mirror, look=int(meta.get('look', '1')),
                       rules=D.load_rules(path)).bind(trials)
    st.enter_context(mon)
    return st, mon


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def export(src, dst, *, frame, block):
    """A frame-bound copy of a doneveto file: every tensor of src unchanged, metadata += frame, the block's identity
    (block: a dict, e.g. quant.file_identity of the merged export) and src's SHA-256. Refuses an existing dst."""
    import json
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    dst = Path(dst)
    if dst.exists(): raise FileExistsError(dst)
    t = load_file(str(src))
    with safe_open(str(src), 'pt') as f: meta = dict(f.metadata())
    if meta.get('schema') != D.SCHEMA: raise ValueError('not a doneveto file')
    meta.update(frame=frame, frame_schema=SCHEMA, source_veto_sha256=sha256(src), block=json.dumps(block, sort_keys=True))
    save_file(t, str(dst), metadata=meta)
    return dict(path=str(dst), sha256=sha256(dst), tensors=len(t), metadata=meta)


def same_file_tensors(a, b):
    """Equal keys, dtypes, shapes and bytes of two safetensors files."""
    from safetensors.torch import load_file
    ta, tb = load_file(str(a)), load_file(str(b))
    raw = lambda x: x.contiguous().reshape(-1).view(torch.uint8)  # bitwise (0-dim tensors included)
    return ta.keys() == tb.keys() and all(tb[k].dtype == v.dtype and tb[k].shape == v.shape and torch.equal(raw(tb[k]), raw(v))
                                          for k, v in ta.items())
