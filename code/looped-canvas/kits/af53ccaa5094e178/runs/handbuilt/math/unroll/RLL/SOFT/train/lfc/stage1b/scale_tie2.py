"""opus-lfc1b-scaletie-v1: chart `shared` (one stored scale per role) on every certified family and on the merged
switch block. scale_tie.py (opus-lfc1b-tablesbasin-v1) covers the reader/3 standalone; this module applies the same
rule wherever a per-wire role module sits, and reports what it leaves alone.

Rule. A per-wire role tensor repeats one compile constant on every wire, head or symbol. Stored per wire, each entry is
its own decision in probe.py's per-tensor ball and breaks alone at r = rho / sqrt(N) (tables.peak.v3: .0249). Stored
once and broadcast, a perturbation moves every wire together, so the radius is a whole decision tolerance. Every op
is the same IEEE op on the same values, so the forward is bitwise identical.

install() swaps every module whose type is exactly one of these classes (a standalone's blocks.0 and ends, or each
frame of integrate-v4's switch and its union ends):

  per-wire class                    stored            shared class                 stored        families
  contract.SlotHinge  gain, bias    (N,), (N,)        scale_tie.SharedHinge        (1,), (1,)    all
  contract.BundledQ   amplitude     (H, 1)            scale_tie.SharedQ            (1, 1)        all
  contract.BundledKV  key, value    (H, 1), (H, 16)   scale_tie.SharedKV           (1, 1) each   reader/3
  contract.BusOutput  gain          (D,)              scale_tie.SharedBusOutput    (1,)          reader/3
  contract.NibblePosition gain      (4 seg, 3, 1)     scale_tie.SharedPosition     (1, 1, 1)     reader/3
  countsort_cd.PilotKV key, value   (H, 1) each       SharedPilotKV                (1, 1) each   FieldBank: count/sort, Dyck,
  countsort_cd.PilotO gain          (H, 1)            SharedPilotO                 (1, 1)        chase, ED, bind

On a reader/3 standalone this is scale_tie.install, tensor for tensor (test_scale_tie2 checks it). Every `.weight`
property keeps its dense shape, so quant/2's observers read the same matrices. untied() names every other parameter
and why it stays: sign codes (+-1 token, position and scope chips: a code word, not a scale); replica gains read
through a ratio or a unit-norm reader (Electrodes: a common gain divides out); single scalars (LevelWriter,
ElectrodeWriter, DyadicSeal, PinnedU, PacketAxes, PublicFold: already one physical scale); dense code matrices.

Load path: the evidence kit's opt-in config field `scale_tie` calls install() at construction, after readout_fix
(evidence/opus-lfc1b-scaletie-v1/kit.py), so a converted export loads strictly. transfer() refuses a parent whose
role tensor is not one repeated value, so nothing fitted is ever averaged away. expand() rebuilds the per-wire net
from a shared one; convert_file() checks that it equals the parent bit for bit (the per-wire view of the deployed
export is the parent file), the safetensors round trip and bitwise log-prob parity on a deck.
"""
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from . import scale_tie as S
from .rules import contract as C
from .rules import countsort_cd as CS

CHARTS = S.CHARTS


class SharedPilotKV(CS.PilotKV):
    """PilotKV with one key gain and one value gain for all H heads (forward broadcasts)."""
    def __init__(self, H):
        super().__init__(H); self.H = H
        self.key = nn.Parameter(torch.full((1, 1), 8.)); self.value = nn.Parameter(torch.ones(1, 1))


class SharedPilotO(CS.PilotO):
    """PilotO with one gain for all H heads (forward broadcasts); `weight` stays the dense (16H, 16H) diagonal."""
    def __init__(self, H):
        super().__init__(H); self.H = H; self.gain = nn.Parameter(torch.ones(1, 1))

    @property
    def weight(self): return self.gain.expand(self.H, 16).reshape(-1).diag()


ROLES = ((C.SlotHinge, lambda m: S.SharedHinge(m.gain.numel())),
         (C.BundledQ, lambda m: S.SharedQ(m.H)),
         (C.BundledKV, lambda m: S.SharedKV(m.H)),
         (C.BusOutput, lambda m: S.SharedBusOutput(m.gain.numel())),
         (C.NibblePosition, lambda m: S.SharedPosition(m.K, m.D, m.seg)),
         (CS.PilotKV, lambda m: SharedPilotKV(m.key.shape[0])),
         (CS.PilotO, lambda m: SharedPilotO(m.gain.shape[0])))
SHARED = (S.SharedHinge, S.SharedQ, S.SharedKV, S.SharedBusOutput, S.SharedPosition, SharedPilotKV, SharedPilotO)
REASON = {
    'Electrodes': 'replica gains: the reader divides a common gain out (embed: ratio to its own pilot; readout: unit norm, cos(g, 1))',
    'SymbolChips': 'sign code: +-1 token chips (a code word, not a scale)',
    'AddressChips': 'sign code: +-1 position chips (a code word, not a scale)',
    'ScopeChips': 'sign code: +-1 scope token flags',
    'ScopePosition': 'sign code: +-1 scope position flags',
    'Linear': 'dense code matrix (symbol words)',
}


def install(model, name):
    """Construction hook (overlay kit): swap every per-wire role module for its shared-scale chart. Returns the number
    of swapped sites. A module registered under two names is swapped once (one shared object)."""
    if name not in CHARTS: raise ValueError('unknown scale chart: ' + str(name))
    if any(isinstance(m, SHARED) for m in model.modules()): raise ValueError('already shared')
    made = {}; sites = 0
    for parent in list(model.modules()):
        for key, child in list(parent._modules.items()):
            make = next((f for cls, f in ROLES if type(child) is cls), None)
            if make is None: continue
            if id(child) not in made: made[id(child)] = make(child)
            parent._modules[key] = made[id(child)]; sites += 1
    if not made: raise ValueError('the shared chart found no per-wire role module')
    return sites


def shared_names(net):
    """State names of the shared scalars (every registration name)."""
    return {f'{mn}.{pn}' if mn else pn for mn, mod in net.named_modules(remove_duplicate=False) if isinstance(mod, SHARED)
            for pn, _ in mod.named_parameters(recurse=False)}


def untied(net, tied):
    """Every parameter left per wire, with its owner class and the reason it is not a shared role."""
    mods = dict(net.named_modules(remove_duplicate=False)); out = {}
    for n, p in net.named_parameters(remove_duplicate=False):
        if n in tied: continue
        kind = type(mods[n.rpartition('.')[0]]).__name__; v = p.detach().reshape(-1); u = torch.unique(v)
        if v.numel() == 1: why = 'one scalar already (one physical scale)'
        else: why = REASON.get(kind, 'one repeated value outside the per-wire role classes' if u.numel() == 1 else 'not one repeated value')
        out[n] = dict(shape=list(p.shape), numel=v.numel(), unique=int(u.numel()), module=kind, reason=why)
    return out


@torch.no_grad()
def transfer(parent, net):
    """Copy parent -> net. A shared scalar must come from one repeated value in the parent; every other tensor is copied
    with equal shape and dtype. Returns the tied tensors (parent shape, value, spread) and the untied report."""
    src, own = parent.state_dict(), net.state_dict()
    if src.keys() != own.keys(): raise ValueError(f'unexpected chart diff: -{sorted(src.keys()-own.keys())} +{sorted(own.keys()-src.keys())}')
    shared = shared_names(net); tied = {}
    for k, v in own.items():
        s = src[k]
        if s.dtype != v.dtype: raise ValueError('dtype mismatch at ' + k)
        if k in shared:
            if v.numel() != 1: raise ValueError('a shared role stores one scalar: ' + k)
            c = s.reshape(-1)[0]; spread = float((s - c).abs().max())
            if spread != 0: raise ValueError(f'{k} is not one repeated value (spread {spread}); tying would change the export')
            v.copy_(c.expand_as(v)); tied[k] = dict(parent_shape=list(s.shape), value=float(c), spread=spread)
        else:
            if s.shape != v.shape: raise ValueError('shape mismatch at ' + k)
            v.copy_(s)
    if not tied: raise ValueError('nothing to tie')
    return dict(tied=tied, untied=untied(net, tied))


def convert(parent, name):
    """A fresh LFC with config.scale_tie = name and the parent's state (eval, frozen)."""
    from ..model import LFC
    c = parent.config
    if getattr(c, 'scale_tie', ''): raise ValueError('already converted')
    net = LFC(replace(c, scale_tie=name)).eval().requires_grad_(False)
    net.temperature = parent.temperature; net.train_streams = list(parent.train_streams)
    return net, transfer(parent, net)


@torch.no_grad()
def expand(net):
    """The per-wire view: a fresh LFC without the chart whose role tensors are the shared scalars broadcast to every
    wire (the architecture expands them at load time; this materializes that expansion as stored weights)."""
    from ..model import LFC
    c = net.config
    if not getattr(c, 'scale_tie', ''): raise ValueError('not a shared export')
    wide = LFC(replace(c, scale_tie='')).eval().requires_grad_(False)
    wide.temperature = net.temperature; wide.train_streams = list(net.train_streams)
    return broadcast(net, wide)


@torch.no_grad()
def broadcast(net, wide):
    """Copy a shared net into its per-wire twin: each shared scalar is broadcast to its role's per-wire shape."""
    src, own, shared = net.state_dict(), wide.state_dict(), shared_names(net)
    if src.keys() != own.keys(): raise ValueError('unexpected chart diff')
    for k, v in own.items():
        s = src[k]
        if s.dtype != v.dtype or (s.shape != v.shape and k not in shared): raise ValueError('shape/dtype mismatch at ' + k)
        v.copy_(s.expand_as(v))
    return wide


def same_state(a, b):
    """Equal keys, dtypes, shapes and bytes (uint8 view: bitwise, signed zeros and NaN payloads included)."""
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(sb[k].dtype == v.dtype and sb[k].shape == v.shape and torch.equal(
        sb[k].contiguous().view(torch.uint8), v.contiguous().view(torch.uint8)) for k, v in sa.items())


def gelus(net):
    """Dense hinge count per SlotHinge site (the tied gain stores one scalar; the architecture keeps N GELUs)."""
    return {n: int(m.weight.shape[0]) for n, m in net.named_modules() if isinstance(m, C.SlotHinge)}


def convert_file(src, dst, name, deck=None):
    """Convert one export into a fresh safetensors file. A strict reload must give the same config and bitwise state;
    expand(reload) must equal the parent bit for bit; with a deck, every clean log-probability must equal the parent's
    bit for bit and the probe verdicts must agree. Returns the receipt."""
    from .. import checkpoint
    from . import quant as Q, recovery as R
    dst = Path(dst)
    if dst.exists(): raise FileExistsError(dst)
    parent = R.load(src, 'cpu'); net, diff = convert(parent, name)
    checkpoint.save(dst, net); back = R.load(dst, 'cpu')
    if not (back.config == net.config and same_state(net, back)): raise ValueError('safetensors round trip changed the export')
    if not same_state(parent, expand(back)): raise ValueError('the expanded per-wire view differs from the parent')
    count = lambda m: sum(p.numel() for p in m.parameters())
    rep = dict(chart=name, source=Q.file_identity(src), fixed=Q.file_identity(dst), roundtrip=True, expand_equals_parent=True,
               config=back.config.fields(), parameters=dict(parent=count(parent), fixed=count(back)), gelus=gelus(back),
               temperature=back.temperature, **diff)
    if deck is not None:
        rep['parity'] = S.parity(parent, back, deck)
        if not rep['parity']['identical']: raise ValueError('clean parity failed: ' + repr(rep['parity']))
    return rep
