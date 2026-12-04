"""opus-lfc1b-tablesbasin-v1: shared-scale chart for the contract-v3 reader block (tables.peak.v3).

Why tables breaks first. probe.py's weight ball is per tensor, ||d_T|| <= r ||W_T||. tables.peak.v3 stores its
analog gains as per-wire vectors of one repeated compile constant, and each entry drives its own decision. An
attacker can spend the whole tensor budget on one entry: with N equal entries and a relative tolerance rho per
decision, the tensor breaks at r = rho / sqrt(N). A random ray instead needs the largest of N draws to reach rho,
r ~ rho / sqrt(2 ln N). For the 332 per-symbol hinges (gain 1, bias -1/8, on-code 1 -> 32 * 7/8 = 28) the on level
survives the VoltageNorm snap down to a GELU input of ~3.8, so rho = .756 for gain and bias together (1 + 1/8):
r = .756 / (1.125 sqrt 332) = .037. probe-v1 found (.035, .041] with shares .888 / .111 (gain / bias), and a 6.5x
random-to-worst gap. copy, count/sort and Dyck have the same hinge with fewer symbols, so they break later.

Fix by construction: one shared physical scale per role, the contract's own rule for LevelWriter's voltage gain.
Each per-wire tensor below becomes one parameter broadcast to every wire. At the compiled point the forward is
bitwise identical (the same IEEE ops on the same values). A perturbation of a shared scale moves every wire
together, so its radius is a full decision tolerance (~.6), not rho / sqrt(N).

  name                  v3 shape       shared shape   class
  blocks.0.mlp.0.gain   (332,)         (1,)           SharedHinge      32 * (g x + b): one slope
  blocks.0.mlp.0.bias   (332,)         (1,)           SharedHinge      one threshold (-1/8)
  blocks.0.out.gain     (1392,)        (1,)           SharedBusOutput  one bus gain
  blocks.0.kv.value     (87, 16)       (1, 1)         SharedKV         one value gain
  blocks.0.kv.key       (87, 1)        (1, 1)         SharedKV         one key gain (8)
  blocks.0.q.amplitude  (87, 1)        (1, 1)         SharedQ          one query amplitude (16), expanded to H heads
  ends.pos.gain         (1028, 3, 1)   (1, 1, 1)      SharedPosition   one nibble-electrode gain

Unchanged: ends.embed.gain and ends.readout.gain (r = 2 replica gains each; the ratio and unit-norm readers
divide a common gain out) and blocks.0.mlp.2.gain (already one LevelWriter gain). Parameters 6,711 -> 12. Width
(D 1392), heads (87), GELUs (332), buffers and FLOPs are unchanged. Every `.weight` property keeps its dense v3
shape, so quant/2's observers read the same matrices.

Load path: the evidence kit's opt-in config field `scale_tie` calls install() at construction
(evidence/opus-lfc1b-tablesbasin-v1/kit.py), so a converted export loads strictly. convert() refuses a parent
whose tied tensor is not one repeated value, so nothing fitted is ever averaged away. convert_file() checks the
safetensors round trip and bitwise log-probability parity with the parent on a deck.
"""
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .rules import contract as C

CHARTS = ('shared',)
TIED = {'blocks.0.mlp.0.gain': (1,), 'blocks.0.mlp.0.bias': (1,), 'blocks.0.out.gain': (1,),
        'blocks.0.kv.value': (1, 1), 'blocks.0.kv.key': (1, 1), 'blocks.0.q.amplitude': (1, 1), 'ends.pos.gain': (1, 1, 1)}


class SharedHinge(C.SlotHinge):
    """SlotHinge with one slope and one threshold for all N symbol units. forward is SlotHinge's (broadcast);
    `weight` stays the dense (N, N) diagonal."""
    def __init__(self, N):
        super().__init__(N); self.N = N
        self.gain = nn.Parameter(torch.ones(1)); self.bias = nn.Parameter(torch.full((1,), -.125))

    @property
    def weight(self): return (32*self.gain.expand(self.N)).diag()


class SharedBusOutput(C.BusOutput):
    """BusOutput with one gain for all D wires; `weight` stays the dense (D, D) diagonal."""
    def __init__(self, D):
        super().__init__(D); self.D = D; self.gain = nn.Parameter(torch.ones(1))

    @property
    def weight(self): return self.gain.expand(self.D).diag()


class SharedQ(C.BundledQ):
    """BundledQ with one amplitude for all H heads."""
    def __init__(self, H):
        super().__init__(H); self.amplitude = nn.Parameter(torch.full((1, 1), 16.))

    def forward(self, x):
        z = x[..., :1].unsqueeze(-1)*0 + self.amplitude.expand(self.H, 1)
        return F.pad(z, (7, 8)).flatten(-2)


class SharedKV(C.BundledKV):
    """BundledKV with one key gain and one value gain for all heads and channels (forward broadcasts)."""
    def __init__(self, H):
        super().__init__(H); self.key = nn.Parameter(torch.full((1, 1), 8.)); self.value = nn.Parameter(torch.ones(1, 1))


class SharedPosition(C.NibblePosition):
    """NibblePosition with one gain for every position row and nibble field (weight broadcasts)."""
    def __init__(self, K, D, seg):
        super().__init__(K, D, seg); self.gain = nn.Parameter(torch.ones(1, 1, 1))


def install(model, name):
    """Construction hook (overlay kit): swap the per-wire v3 modules for their shared-scale charts."""
    if name not in CHARTS: raise ValueError('unknown scale chart: ' + str(name))
    b, e = model.blocks[0], model.ends
    kinds = ((b.mlp[0], C.SlotHinge), (b.out, C.BusOutput), (b.q, C.BundledQ), (b.kv, C.BundledKV), (e.pos, C.NibblePosition))
    if any(type(mod) is not cls for mod, cls in kinds):
        raise ValueError('the shared chart replaces the per-wire modules of a contract-v3 reader block')
    b.mlp[0] = SharedHinge(b.mlp[0].gain.numel()); b.out = SharedBusOutput(b.out.gain.numel())
    b.q = SharedQ(b.q.H); b.kv = SharedKV(b.kv.H); e.pos = SharedPosition(e.pos.K, e.pos.D, e.pos.seg)


@torch.no_grad()
def transfer(parent, net):
    """Copy parent -> net. Shared names must hold one repeated value in the parent (it becomes the scalar); every
    other tensor is copied with equal shape and dtype. Returns the tied tensors' parent shape, value and spread."""
    src, own = parent.state_dict(), net.state_dict()
    if src.keys() != own.keys(): raise ValueError(f'unexpected chart diff: -{sorted(src.keys()-own.keys())} +{sorted(own.keys()-src.keys())}')
    tied = {}
    for k, v in own.items():
        s = src[k]
        if s.dtype != v.dtype: raise ValueError('dtype mismatch at ' + k)
        if k in TIED:
            if tuple(v.shape) != TIED[k]: raise ValueError('shared shape mismatch at ' + k)
            c = s.reshape(-1)[0]; spread = float((s - c).abs().max())
            if spread != 0: raise ValueError(f'{k} is not one repeated value (spread {spread}); tying would change the export')
            v.copy_(c.expand_as(v)); tied[k] = dict(parent_shape=list(s.shape), value=float(c), spread=spread)
        else:
            if s.shape != v.shape: raise ValueError('shape mismatch at ' + k)
            v.copy_(s)
    if tied.keys() != TIED.keys(): raise ValueError('missing shared tensors: ' + repr(sorted(TIED.keys() - tied.keys())))
    return dict(tied=tied)


def convert(parent, name):
    """A fresh LFC with config.scale_tie = name and the parent's state (eval, frozen)."""
    from ..model import LFC
    c = parent.config
    if getattr(c, 'scale_tie', ''): raise ValueError('already converted')
    net = LFC(replace(c, scale_tie=name)).eval().requires_grad_(False)
    net.temperature = parent.temperature; net.train_streams = list(parent.train_streams)
    return net, transfer(parent, net)


@torch.no_grad()
def parity(a, b, deck):
    """Clean free rollouts of both nets on the deck (probe.Trial): every tick's writable log-probabilities must be
    bitwise equal, and the probe verdicts equal."""
    from . import probe as P
    ticks = cells = 0; first = None; verdicts = {}
    for case in deck:
        ta, tb = P.Trial(a, case), P.Trial(b, case)
        if len(ta.lw) != len(tb.lw): raise ValueError('different rollout lengths')
        for t, (la, lb) in enumerate(zip(ta.lw, tb.lw), 1):
            ticks += 1; cells += la.shape[0]*la.shape[1]
            if first is None and not torch.equal(la, lb):
                first = dict(bin=case.name, offset=case.offset, t=t, max_abs=float((la - lb).abs().max()))
        for tag, m, tr in (('parent', a, ta), ('fixed', b, tb)):
            v = P.verdict(m, [tr]); d = verdicts.setdefault(tag, dict(exact=True, margin=None))
            d['exact'] &= v['exact']
            if v['margin'] is not None: d['margin'] = v['margin'] if d['margin'] is None else min(d['margin'], v['margin'])
    return dict(identical=first is None and verdicts['parent'] == verdicts['fixed'], bitwise_logp=first is None, ticks=ticks,
                cells=cells, first=first, verdicts=verdicts, cases=len(deck))


def convert_file(src, dst, name, deck=None):
    """Convert one export into a fresh safetensors file. A strict reload must give the same config and bitwise
    state; with a deck, every clean log-probability must equal the parent's bit for bit. Returns the receipt."""
    from .. import checkpoint
    from . import quant as Q, recovery as R
    dst = Path(dst)
    if dst.exists(): raise FileExistsError(dst)
    parent = R.load(src, 'cpu'); net, diff = convert(parent, name)
    checkpoint.save(dst, net); back = R.load(dst, 'cpu')
    sa, sb = net.state_dict(), back.state_dict()
    same = back.config == net.config and sa.keys() == sb.keys() and all(
        sb[k].dtype == v.dtype and sb[k].shape == v.shape and torch.equal(sb[k].contiguous().view(torch.uint8), v.contiguous().view(torch.uint8)) for k, v in sa.items())
    if not same: raise ValueError('safetensors round trip changed the export')
    count = lambda m: sum(p.numel() for p in m.parameters())
    rep = dict(chart=name, source=Q.file_identity(src), fixed=Q.file_identity(dst), roundtrip=True, config=back.config.fields(),
               parameters=dict(parent=count(parent), fixed=count(back)), temperature=back.temperature, **diff)
    if deck is not None:
        rep['parity'] = parity(parent, back, deck)
        if not rep['parity']['identical']: raise ValueError('clean parity failed: ' + repr(rep['parity']))
    return rep
