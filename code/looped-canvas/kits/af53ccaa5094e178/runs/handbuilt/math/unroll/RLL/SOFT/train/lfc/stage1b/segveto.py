"""Segment-count DONE veto on the merged switch block (opus-lfc1b-segveto-v1, row 211). CPU; no optimizer.

certfinal-v1 (ood/README.md): on [copy][PAD][copy] canvases the Q1 stack claims DONE from tick 1 on 1,024/1,024 rows,
both seeds. Both headers are COPY, so `Switch.scope` dispatches the copy frame alone and promptveto's one_skill guard
has nothing to zero. PAD restarts `segment_index`, so each prompt gets its own lead/head/body; promptveto's alphabet
and one_op terms read per fixed segment and pass both. The copy frame then reads both prompts at each segment index.

One gold-free check of the IMMUTABLE canvas layout (the wire's kinds, STATUS attached), no token, state or weight read:
  segments  the number of maximal runs of each kind. A stock canvas is [STATUS][prompt][scratch][answer][PAD]
            (tasks._pack): one prompt run. A row with more than sv.limit[k] runs of kind k (where sv.limit[k] >= 0)
            fails. The stored file limits the prompt (kind 1) to 1 run; every other kind is unlimited (-1).
The STATUS veto (doneveto's and promptveto's convention): at a row's STATUS cell, where DONE outranks EMPTY, DONE and
EMPTY swap when the row fails. It writes no token and re-arms DONE only; when no row fires, logp returns the incoming
tensor itself. A row that fails fails at every tick under any state or weight fault (kinds are never perturbed).
Rule file (safetensors, int64): sv.limit [5]  max runs per kind (PAD, prompt, scratch, answer, STATUS), -1 = no limit.
Compose: install after promptveto on the same ExitStack (frameveto -> promptveto -> segveto); the readout then runs
raw -> ISA gate -> ISA monitor -> prompt veto -> segment veto. A readout without a block call (bypass) passes through.
rules ABI (rules/README.md): `check(canvas)` is the judge-only adapter below; `compile(ctx)` does not apply (it
targets the D480 rail Assembly, not the Switch block).
"""
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import json
import weakref

import torch

from .. import status_wire, vocab as V
from . import recovery as R

SCHEMA = 'lfc.segveto/1'
NAME = 'segveto/1'
DONE = status_wire.DONE
KINDS = ('pad', 'prompt', 'scratch', 'answer', 'status')
TERMS = ('claims', 'vetoed')


class Rules:
    """sv.limit [len(KINDS)] int64: the most maximal runs a canvas may hold of each kind; -1 = no limit."""
    def __init__(self, limit):
        self.limit = torch.as_tensor(limit, dtype=torch.long)
        if self.limit.shape != (len(KINDS),): raise ValueError('segveto: limit must be [5]')

    @classmethod
    def build(cls):
        limit = torch.full((len(KINDS),), -1, dtype=torch.long); limit[KINDS.index('prompt')] = 1
        return cls(limit)

    def tensors(self):
        return {'sv.limit': self.limit.contiguous()}

    def runs(self, kind):
        """kind [B, T] -> [B, len(KINDS)] number of maximal runs of each kind."""
        kind = kind.long()
        if bool((kind < 0).any() | (kind >= len(KINDS)).any()): raise ValueError('segveto: kind outside 0..4')
        start = torch.ones_like(kind, dtype=torch.bool); start[:, 1:] = kind[:, 1:] != kind[:, :-1]
        return torch.zeros(len(kind), len(KINDS), dtype=torch.long, device=kind.device).scatter_add_(1, kind, start.long())

    def table(self, kind):
        """-> bool [B], True = the row's canvas holds more runs of some limited kind than allowed."""
        lim = self.limit.to(kind.device)
        return ((lim >= 0) & (self.runs(kind) > lim)).any(1)


def save(rules, path, meta=None):
    from safetensors.torch import save_file
    md = dict(schema=SCHEMA, rules=NAME, kinds=json.dumps(KINDS), terms=json.dumps(TERMS),
              **({} if meta is None else {k: str(v) for k, v in meta.items()}))
    save_file(rules.tensors(), str(path), metadata=md)
    return sha256(path)


def load(path):
    from safetensors import safe_open
    with safe_open(str(path), 'pt') as f:
        meta = dict(f.metadata())
        if meta.get('schema') != SCHEMA: raise ValueError('not a segveto file')
        if json.loads(meta['kinds']) != list(KINDS): raise ValueError('segveto: kinds differ')
        limit = f.get_tensor('sv.limit')
    return Rules(limit), meta


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


class SegVeto:
    """The STATUS veto on a Switch model m (`with SegVeto(m, rules):`, entered AFTER promptveto). Wires are looked up
    by their `valid` tensor (autobind() or bind() first); only their kinds are kept (weakly keyed)."""
    def __init__(self, m, rules, *, fired=None):
        self.m, self.rules = m, rules; self.b = m.blocks[0]
        self.fired = Counter() if fired is None else fired
        self.wires = {}; self.rc = None

    def bind(self, w):
        for k in [k for k, e in self.wires.items() if e[0]() is None]: del self.wires[k]
        self.wires[id(w.valid)] = [weakref.ref(w.valid), w.k, None]
        return self

    def __enter__(self):
        self.hook = self.b.register_forward_pre_hook(self._block)
        self.had = 'logp' in vars(self.m.ends); self.orig = self.m.ends.logp; self.m.ends.logp = self.logp
        return self

    def __exit__(self, *exc):
        self.hook.remove()
        if self.had: self.m.ends.logp = self.orig
        else: del self.m.ends.logp

    def _block(self, _, args):
        self.rc = (args[1], args[2], args[3])

    def verdict(self, valid):
        e = self.wires.get(id(valid))
        if e is None or e[0]() is not valid: raise KeyError('segveto: unbound wire (use autobind or bind)')
        if e[2] is None: e[2] = self.rules.table(e[1])
        return e[2]

    def logp(self, h, temperature):
        lp = self.orig(h, temperature)
        if self.rc is None: return lp  # no block call for this readout (bypass): nothing to veto
        valid, rows, cols = self.rc; self.rc = None
        B, T = lp.shape[:2]; dev = lp.device; bi = torch.arange(B, device=dev)
        first = torch.full((B,), T, dtype=torch.long, device=dev).scatter_reduce(0, rows.long(), cols.long(), 'amin')
        sc = first.clamp_max(T - 1)
        claim = (first < T) & (lp[bi, sc, DONE] > lp[bi, sc, V.EMPTY]).detach()
        if not bool(claim.any()): return lp
        self.fired['claims'] += int(claim.sum())
        fire = claim & self.verdict(valid).to(dev)
        if not bool(fire.any()): return lp
        self.fired['vetoed'] += int(fire.sum())
        out = lp.clone(); r, c = bi[fire], sc[fire]
        x, y = lp[r, c, DONE], lp[r, c, V.EMPTY]
        out[r, c, DONE], out[r, c, V.EMPTY] = y, x
        return out


@contextmanager
def autobind(mon):
    """Bind every recovery.Wire built on mon.m while active; chains to the Wire.__init__ it finds."""
    init = R.Wire.__init__

    def wrapped(w, model, *a, **k):
        init(w, model, *a, **k)
        if model is mon.m: mon.bind(w)
    R.Wire.__init__ = wrapped
    try:
        yield mon
    finally:
        R.Wire.__init__ = init


def install(m, path=None, *, rules=None, fired=None, stack=None):
    """The segment veto on m for good: (ExitStack, monitor). stack: push onto promptveto's ExitStack (LIFO close)."""
    if rules is None: rules = load(path)[0]
    st = ExitStack() if stack is None else stack
    mon = SegVeto(m, rules, fired=fired); st.enter_context(mon)
    return st, mon


def check(canvas, rules=None):
    """rules ABI v1 adapter (judge only): 1 if one unmarked row's canvas holds more runs of a limited kind (more than
    one prompt segment) than allowed, else 0."""
    rules = Rules.build() if rules is None else rules
    _, kind = status_wire.attach(torch.as_tensor(canvas['tokens'])[None].long(), torch.as_tensor(canvas['kind'])[None].long())
    return int(rules.table(kind)[0])
