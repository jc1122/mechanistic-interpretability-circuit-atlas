"""opus-lfc1b-readout-v1: gain-invariant readout for the code-domain standalones (countsort.cd1, dyck.cd1).

probe-v1 found the adversarial weight radius of the certified exports set by the dense readout. copy.v3 and
tables.peak.v3 already read out through contract-v3's electrode chart, so this module changes only the cd1
FieldBank ends. Chart 'electrode' reuses contract.py's v3 classes. Nothing new is fitted; every tensor it removes was
a compile-time constant of FieldBank.install.

  blocks.0.mlp.2  Linear(13 -> D) symbol-word writer (D*13)  -> ElectrodeWriter: contract.LevelWriter (one shared
                  voltage gain) + v3 mass_expand: per replica K levels, the emitted full-scale pilot, 51 guards.
  ends.norm       CodeNorm(D) (2*D)                           -> contract.VoltageNorm (no parameters): levels in the
                  replica's own pilot units, re-snapped to 0, -1/8, -1.
  ends.readout    Linear(D -> V) (V*D)                        -> contract.Electrodes(V, D, outids, reading=True):
                  one electrode per output symbol plus a shared OTHER electrode, unit-norm replica gains.

The logit gap is 8 ln 8 * cos(g, 1) per unit of snapped level, so it is invariant to the writer gain (divided out
by the pilot), to a common readout gain (normalized), and only second order in any per-replica gain error. The
entry (token/address chips), bus and hinge are untouched. Load path: the evidence kit's opt-in config field
`readout_fix` calls install() at construction (see evidence/opus-lfc1b-readout-v1/kit.py), so the export loads
strictly. convert_file() checks the round trip and clean decision parity on a deck.
"""
import math
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .rules import contract as C

CHARTS = ('electrode',)
GUARDS = 51  # zero conductors after the pilot of each replica (contract v3 mass_expand)
DROPPED = ('blocks.0.mlp.2.weight', 'ends.norm.bias', 'ends.norm.weight', 'ends.readout.weight')
ADDED = ('blocks.0.mlp.2.columns', 'blocks.0.mlp.2.gain', 'ends.readout.gain', 'ends.readout.index')


class ElectrodeWriter(C.LevelWriter):
    """contract.LevelWriter on the code bus, expanded to D as v3's mass_expand: per replica cat(levels, pilot =
    the actually emitted full-scale level amin), 51 zero guards; r = D // (K + 52) replicas, zero tail. `weight`
    stays LevelWriter's (K, n) so quant.upstream reads the per-symbol write strength by column norm."""
    def __init__(self, K, outids, D):
        super().__init__(K, outids, outids, False); self.D = D; self.r = D // (K + 1 + GUARDS)
        if self.r < 1: raise ValueError('width too small for one electrode replica')

    def forward(self, x):
        w = super().forward(x)
        wire = F.pad(torch.cat((w, w.amin(-1, True)), -1), (0, GUARDS))
        wire = wire.repeat(*([1] * (wire.dim() - 1)), self.r)
        return F.pad(wire, (0, self.D - wire.size(-1)))


def chart(V, D, outids):
    """(writer, norm, readout) of the electrode chart for output ids `outids` (sorted, long)."""
    outids = torch.as_tensor(outids, dtype=torch.long).cpu()
    if not bool((outids[1:] > outids[:-1]).all()): raise ValueError('outids must be sorted and distinct')
    K = len(outids) + int(len(outids) != V)
    return ElectrodeWriter(K, outids, D), C.VoltageNorm(K, D), C.Electrodes(V, D, outids, True)


def install(model, name):
    """Construction hook (overlay kit): swap the cd1 writer, end norm and readout for the named chart."""
    if name not in CHARTS: raise ValueError('unknown readout chart: ' + str(name))
    b = model.blocks[0]
    if not (hasattr(b, 'outids') and isinstance(b.mlp[2], nn.Linear) and isinstance(model.ends.norm, C.CodeNorm)):
        raise ValueError('the electrode chart replaces a cd1 FieldBank writer/CodeNorm/readout')
    c = model.config
    b.mlp[2], model.ends.norm, model.ends.readout = chart(c.vocab_size, c.width, b.outids)


def stock(model):
    """The cd1 FieldBank.install constants that the electrode chart drops, in model units."""
    words = C.ReaderBlock.symbol_signs(model.config.vocab_size, model.config.width, 438).float()
    D = model.config.width; outids = model.blocks[0].outids.cpu()
    return {'blocks.0.mlp.2.weight': words[outids].T, 'ends.norm.weight': torch.ones(D), 'ends.norm.bias': torch.zeros(D),
            'ends.readout.weight': 32 * words / math.sqrt(D)}


@torch.no_grad()
def transfer(parent, net):
    """Copy every shared tensor parent -> net (same name, shape and dtype). Returns the dropped/added names and the
    largest deviation of each dropped tensor from its FieldBank.install constant (0 = nothing fitted was lost)."""
    src, own = parent.state_dict(), net.state_dict()
    dropped, added = sorted(set(src) - set(own)), sorted(set(own) - set(src))
    if tuple(dropped) != DROPPED or tuple(added) != ADDED: raise ValueError(f'unexpected chart diff: -{dropped} +{added}')
    for k, v in own.items():
        if k in src:
            if src[k].shape != v.shape or src[k].dtype != v.dtype: raise ValueError('shape/dtype mismatch at ' + k)
            v.copy_(src[k])
    ref = stock(parent)
    deviation = {k: float((src[k].cpu().double() - ref[k].double()).abs().max()) for k in DROPPED}
    return dict(dropped=dropped, added=added, dropped_deviation=deviation)


def convert(parent, name):
    """A fresh LFC with config.readout_fix = name and the parent's shared state (eval, frozen)."""
    from ..model import LFC
    c = parent.config
    if getattr(c, 'readout_fix', ''): raise ValueError('already converted')
    if c.mode != 'language': raise ValueError('only language-mode standalones carry their own ends pin')
    net = LFC(replace(c, readout_fix=name)).eval().requires_grad_(False)
    net.temperature = parent.temperature; net.train_streams = list(parent.train_streams)
    return net, transfer(parent, net)


@torch.no_grad()
def parity(a, b, deck):
    """Clean free rollouts of both nets on the deck (probe.Trial): identical recovery.observe decisions on every
    writable cell and tick (the singleton code everywhere; the top token wherever that code is a singleton, since a
    MASK-coded cell's argmax is a tie or noise floor, not a decision) and the same probe verdict. Top-token changes
    under MASK are counted, not hidden."""
    from . import probe as P, recovery as R
    from .. import vocab as V
    cells = mismatches = masked_top = 0; first = None; margins = {}; exact = {}
    for case in deck:
        ta, tb = P.Trial(a, case), P.Trial(b, case)
        if len(ta.lw) != len(tb.lw): raise ValueError('different rollout lengths')
        for t, (la, lb) in enumerate(zip(ta.lw, tb.lw), 1):
            (xa, ca), (xb, cb) = R.observe(la), R.observe(lb)
            bad = (ca != cb) | ((xa != xb) & (ca != V.MASK)); cells += bad.numel(); n = int(bad.sum()); mismatches += n
            masked_top += int(((xa != xb) & (ca == V.MASK) & (cb == V.MASK)).sum())
            if n and first is None:
                i, j = (int(v) for v in bad.nonzero()[0])
                first = dict(bin=case.name, offset=case.offset, t=t, row=i, col=int(ta.cols[j]), parent=int(xa[i, j]), fixed=int(xb[i, j]))
        for tag, m, tr in (('parent', a, ta), ('fixed', b, tb)):
            v = P.verdict(m, [tr]); exact[tag] = exact.get(tag, True) and v['exact']
            if v['margin'] is not None: margins[tag] = min(margins.get(tag, math.inf), v['margin'])
    return dict(identical=mismatches == 0 and exact['parent'] == exact['fixed'], cells=cells, mismatches=mismatches,
                masked_top_changes=masked_top, first=first, exact=exact, margin=margins, cases=len(deck))


def convert_file(src, dst, name, deck=None):
    """Convert one export into a fresh safetensors file; strict reload must give the same config and bitwise state;
    with a deck, clean decisions must match the parent's exactly. Returns the identity/receipt dict."""
    from .. import checkpoint
    from . import quant as Q, recovery as R
    dst = Path(dst)
    if dst.exists(): raise FileExistsError(dst)
    parent = R.load(src, 'cpu'); net, diff = convert(parent, name)
    checkpoint.save(dst, net); back = R.load(dst, 'cpu')
    sa, sb = net.state_dict(), back.state_dict()
    same = back.config == net.config and sa.keys() == sb.keys() and all(sb[k].dtype == v.dtype and torch.equal(sb[k], v) for k, v in sa.items())
    if not same: raise ValueError('safetensors round trip changed the export')
    count = lambda m: sum(p.numel() for p in m.parameters())
    rep = dict(chart=name, source=Q.file_identity(src), fixed=Q.file_identity(dst), roundtrip=True, config=back.config.fields(),
               parameters=dict(parent=count(parent), fixed=count(back)), temperature=back.temperature, **diff)
    if deck is not None:
        rep['parity'] = parity(parent, back, deck)
        if not rep['parity']['identical']: raise ValueError('clean decision parity failed: ' + repr(rep['parity']))
    return rep
