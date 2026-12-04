"""opus-lfc1b-scaletie-v2, Task 2 (+ the replica gains of Task 3): chart `chips` / `chips+replica` on top of chart
`shared` (stage1b/scale_tie2.py). Loaded as lfc/chipgen.py by this evidence dir's overlay kit (kit.py, family switch2);
the kit model's opt-in config field `chip_chart` calls install() at construction, after scale_tie.

What it generates. The tied merged block still stores ten +-1 sign codes, 145,056 of its 145,158 parameters
(scaletie-v1 build.json `untied`): token chips (countsort_cd.SymbolChips: bind, countsort, dyck), position chips
(AddressChips: bind, countsort, dyck, chase, editdist), scope token flags (integrate4.ScopeChips) and scope position
flags (ScopePosition). Each is a fixed function of its row index (the bits of a token id or of a position, or a token's
scope flags) built by the module's own constructor. Chart `chips` stores ONE amplitude per code tensor and rebuilds
the code at load time with that same constructor (a non-persistent buffer): chips = amplitude * code. The code is
architecture, as chart `shared` counts a broadcast tied scale; the amplitude is the stored parameter.
Chart `chips+replica` also ties every contract.Electrodes replica gain (embed: copy/tables/isa; readout: copy, tables,
isa, bind, countsort, dyck) to one stored gain broadcast to its r replicas. The embed reader divides the gain out by
its own pilot and the readout normalizes it (cos(g, 1)), so a common gain is a no-op there.

Exactness. amplitude 1.0 * code (+-1.0) and a (1, 1) gain broadcast to (r, 1) are the same IEEE values as the parent
tensors, through the same ops, so the forward is bitwise identical. transfer() refuses a code tensor that is not one
magnitude times the regenerated code, or a replica gain that is not one repeated value. expand() rebuilds the parent
chart (chips and per-replica gains stored), and convert_file() checks expand(reload) == parent bit for bit, the
safetensors round trip and, with a deck, bitwise log-prob parity (scale_tie.parity).
"""
import math
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .stage1b import integrate4 as I
from .stage1b.rules import contract as C
from .stage1b.rules import countsort_cd as CS

CHARTS = ('chips', 'chips+replica')


class _Code:
    """Mixin: chips = amplitude * code; `code` is rebuilt by the parent class's own constructor (not stored)."""
    def _code(self, ref):
        self.register_buffer('code', ref.chips.detach().clone(), persistent=False)
        self.amplitude = nn.Parameter(torch.ones(1))

    @property
    def chips(self): return self.amplitude * self.code


class GenSymbolChips(_Code, CS.SymbolChips):
    def __init__(self, V, D):
        nn.Module.__init__(self); self.D = D; self._code(CS.SymbolChips(V, D))


class GenAddressChips(_Code, CS.AddressChips):
    def __init__(self, D, start, seg):
        nn.Module.__init__(self); self.D = D; self.start = start; self.seg = seg; self._code(CS.AddressChips(D, start, seg))


class GenScopeChips(_Code, I.ScopeChips):
    def __init__(self, V):
        nn.Module.__init__(self); self._code(I.ScopeChips(V))


class GenScopePosition(_Code, I.ScopePosition):
    def __init__(self, seg):
        nn.Module.__init__(self); self.seg = seg; self._code(I.ScopePosition(seg))


class SharedElectrodes(C.Electrodes):
    """contract.Electrodes with one stored replica gain, broadcast to its r replicas; `weight` keeps its dense shape."""
    def __init__(self, src):
        nn.Module.__init__(self); self.D, self.K, self.r, self.reading = src.D, src.K, src.r, src.reading
        self.register_buffer('index', src.index.detach().clone()); self.gain = nn.Parameter(torch.ones(1, 1))

    @property
    def weight(self):
        code = F.one_hot(self.index, self.K).to(self.gain.dtype)
        pilot = code.new_full((len(code), 1), 0. if self.reading else 1.)
        gain = self.gain.expand(self.r, 1)
        g = (8 * math.log(8) / math.sqrt(self.r)) * F.normalize(gain, dim=0) if self.reading else gain
        w = F.pad(torch.cat((code, pilot), -1), (0, 51))[:, None] * g
        return F.pad(w.flatten(1), (0, self.D - self.r * (self.K + 52)))


CODES = ((CS.SymbolChips, lambda m: GenSymbolChips(m.chips.shape[0], m.D)),
         (CS.AddressChips, lambda m: GenAddressChips(m.D, m.start, m.seg)),
         (I.ScopeChips, lambda m: GenScopeChips(m.chips.shape[0])),
         (I.ScopePosition, lambda m: GenScopePosition(m.seg)))
REPLICA = ((C.Electrodes, SharedElectrodes),)
GENERATED = (GenSymbolChips, GenAddressChips, GenScopeChips, GenScopePosition, SharedElectrodes)


def install(model, name):
    """Construction hook (overlay kit): swap every sign-code module (and, for `chips+replica`, every Electrodes) for its
    generated chart. Exact type match; a module registered twice is swapped once. Returns the number of sites."""
    if name not in CHARTS: raise ValueError('unknown chip chart: ' + str(name))
    if any(isinstance(m, GENERATED) for m in model.modules()): raise ValueError('already generated')
    roles = CODES + (REPLICA if name == 'chips+replica' else ())
    made = {}; sites = 0
    for parent in list(model.modules()):
        for key, child in list(parent._modules.items()):
            make = next((f for cls, f in roles if type(child) is cls), None)
            if make is None: continue
            if id(child) not in made: made[id(child)] = make(child)
            parent._modules[key] = made[id(child)]; sites += 1
    if not made: raise ValueError('the chip chart found no sign code')
    return sites


def generated(net):
    """{module name: kind} for every generated site (first registration name)."""
    return {n: type(m).__name__ for n, m in net.named_modules() if isinstance(m, GENERATED)}


@torch.no_grad()
def transfer(parent, net):
    """Copy parent -> net. A code tensor must equal one positive magnitude times the regenerated code (bitwise); a tied
    replica gain must be one repeated value. Every other tensor is copied with equal shape and dtype."""
    src, own = parent.state_dict(), net.state_dict(); mods = dict(net.named_modules()); report = {}
    for name, m in generated(net).items():
        g = mods[name]
        if isinstance(g, SharedElectrodes):
            s = src[name + '.gain']; c = s.reshape(-1)[0]; spread = float((s - c).abs().max())
            if spread != 0: raise ValueError(f'{name}.gain is not one repeated value (spread {spread})')
            own[name + '.gain'].copy_(c.expand_as(own[name + '.gain']))
            report[name + '.gain'] = dict(kind=m, parent_shape=list(s.shape), value=float(c))
            continue
        s = src[name + '.chips']; c = s.abs().reshape(-1)[0]
        if not (c > 0 and torch.equal(s, c * g.code)): raise ValueError(f'{name}.chips is not one magnitude times its code')
        own[name + '.amplitude'].copy_(c.reshape(1))
        report[name + '.amplitude'] = dict(kind=m, code_shape=list(g.code.shape), value=float(c))
    done = set(report) | {n.rpartition('.')[0] + '.chips' for n in report if n.endswith('.amplitude')}
    for k, v in own.items():
        if k in done or k.endswith('.code'): continue
        if k not in src or src[k].shape != v.shape or src[k].dtype != v.dtype: raise ValueError('unexpected chart diff at ' + k)
        v.copy_(src[k])
    extra = sorted(set(src) - set(own) - done)
    if extra: raise ValueError(f'parent tensors without a home: {extra}')
    return dict(generated=report)


def convert(parent, name):
    """A fresh LFC with config.chip_chart = name and the parent's state (eval, frozen)."""
    from .model import LFC
    c = parent.config
    if getattr(c, 'chip_chart', ''): raise ValueError('already generated')
    net = LFC(replace(c, chip_chart=name)).eval().requires_grad_(False)
    net.temperature = parent.temperature; net.train_streams = list(parent.train_streams)
    return net, transfer(parent, net)


@torch.no_grad()
def expand(net):
    """The parent chart (chip_chart = ''): every code tensor stored as amplitude * code, every replica gain broadcast."""
    from .model import LFC
    c = net.config
    if not getattr(c, 'chip_chart', ''): raise ValueError('not a generated export')
    wide = LFC(replace(c, chip_chart='')).eval().requires_grad_(False)
    wide.temperature = net.temperature; wide.train_streams = list(net.train_streams)
    own, src, mods = wide.state_dict(), net.state_dict(), dict(net.named_modules())
    for k, v in own.items():
        mod, _, leaf = k.rpartition('.'); g = mods.get(mod)
        if isinstance(g, SharedElectrodes) and leaf == 'gain': v.copy_(g.gain.expand_as(v))
        elif isinstance(g, GENERATED) and leaf == 'chips': v.copy_(g.chips)
        else: v.copy_(src[k])
    return wide


def per_wire(net):
    """Fully expanded view: chips stored, replica gains and every shared role per wire (switch/2's own chart)."""
    from .stage1b import scale_tie2 as T
    wide = expand(net)
    return T.expand(wide) if getattr(wide.config, 'scale_tie', '') else wide


def convert_file(src, dst, name, deck=None):
    """Convert one export (chart `shared` or per-wire) into a fresh safetensors file. A strict reload must give the same
    config and bitwise state; expand(reload) must equal the parent bit for bit; with a deck every clean log-probability
    must equal the parent's bit for bit (scale_tie.parity). Returns the receipt."""
    from . import checkpoint
    from .stage1b import quant as Q, recovery as R, scale_tie as S, scale_tie2 as T
    dst = Path(dst)
    if dst.exists(): raise FileExistsError(dst)
    parent = R.load(src, 'cpu'); net, diff = convert(parent, name)
    checkpoint.save(dst, net); back = R.load(dst, 'cpu')
    if not (back.config == net.config and T.same_state(net, back)): raise ValueError('safetensors round trip changed the export')
    if not T.same_state(parent, expand(back)): raise ValueError('the expanded view differs from the parent')
    count = lambda m: sum(p.numel() for p in m.parameters())
    rep = dict(chart=name, source=Q.file_identity(src), fixed=Q.file_identity(dst), roundtrip=True, expand_equals_parent=True,
               config=back.config.fields(), parameters=dict(parent=count(parent), fixed=count(back)), **diff)
    if deck is not None:
        rep['parity'] = S.parity(parent, back, deck)
        if not rep['parity']['identical']: raise ValueError('clean parity failed: ' + repr(rep['parity']))
    return rep
