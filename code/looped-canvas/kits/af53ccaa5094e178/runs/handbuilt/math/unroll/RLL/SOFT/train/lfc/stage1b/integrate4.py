"""switch/1 and switch/2 (integrate-v4): every stage-1b skill in ONE looped bank block.

switch/2 = switch/1 with readout-v1's chart 'electrode' on the FieldBank frames
(bind.el4, countsort.el1, dyck.el1; `readout_fix.chart`): the dense symbol
writer, CodeNorm and dense readout become LevelWriter + pilot, VoltageNorm and
Electrodes. Everything else, the layout and every switch/1 chart string are
unchanged.

Residual = the concatenation of each frame's own certified chart, built
from the SAME code as its standalone (no tensor is copied from any file),
plus a 16-wide scope chart and 16 selector lanes:

    D = sum(D_f) + 32,  H = sum(H_f) + 2 (one 16-wide head = 16 lanes).

Frames keep their own parameter tensors, so quant/2 rounds each frame's
rows exactly as in its standalone. Per tick the block

1. reads the task scope from the IMMUTABLE prompt only: snapped antipodal
   token flags at fixed index 1, the GET multiplicity over fixed rows and
   the presence of a scratch row (the integrate-v3 scope formula, ported);
2. runs each frame whose selector is nonzero on its own slice, up to its
   pre-FF bus (attention, pilots, entry snap: the standalone code);
3. applies that frame's own FF through this block's `feedforward` seam,
   one call per active frame, with the selector bit as one extra FF lane;
4. writes the frame output into its slice and the restored selector bit
   into its lane. Inactive slices stay exactly zero.

The coda gates each frame's own norm by its restored selector lane, then
applies the concatenated readout; bypass (h = x) carries zero selectors
and reads out nothing. A frame whose selector is zero for every row is not
evaluated: its contribution would be exactly zero.

Not a lossless merge of a universal parent; a scoped assembly of the
certified frames. No ID from the caller, no gather by a runtime ID, no
read of a previous STATUS anywhere in the switch.
"""
from dataclasses import replace
from importlib import import_module

import torch
from torch import nn
from torch.nn import functional as F

from .rules import contract as C
from .rules.countsort_cd import FieldBank, eq, ge

VERSION = 'switch/1'
VERSION2 = 'switch/2'  # any electrode chart (readout-v1); the head is derived from the charts
# Scope order is fixed by `Switch.scope` (the v3 operand-bus order).
ORDER = ('copy', 'tables', 'isa', 'bind', 'countsort', 'dyck', 'chase', 'editdist')
# chart tag -> (module under stage1b, class, kind)
CHARTS = {
    'copy.v3': ('rules.contract', 'ReaderBlock', 'reader'),
    'tables.peak.v3': ('rules.contract', 'ReaderBlock', 'reader'),
    'isa.peak.public.v3': ('rules.contract', 'ReaderBlock', 'reader'),
    'bind.cd4': ('integrate4', 'Bind', 'cd'),
    'countsort.cd1': ('rules.countsort_cd', 'CountSort', 'cd'),
    'dyck.cd1': ('rules.dyck_cd', 'Dyck', 'cd'),
    'chase.cd1': ('rules.chase_cd', 'Chase', 'cd'),
    'editdist.cd1': ('rules.editdist_cd', 'EditDistance', 'cd'),
    'chase.cd2': ('rules.chase_cd2', 'Chase2', 'cd'),
    'editdist.cd2': ('rules.editdist_cd2', 'EditDistance2', 'cd'),
    'bind.el4': ('integrate4', 'Bind', 'cd'),
    'countsort.el1': ('rules.countsort_cd', 'CountSort', 'cd'),
    'dyck.el1': ('rules.dyck_cd', 'Dyck', 'cd'),
}
# electrode tag -> the cd tag it converts (readout-v1 chart 'electrode', applied at construction)
ELECTRODE = {'bind.el4': 'bind.cd4', 'countsort.el1': 'countsort.cd1', 'dyck.el1': 'dyck.cd1'}
DEFAULT = ('copy.v3', 'tables.peak.v3', 'isa.peak.public.v3', 'bind.cd4',
           'countsort.cd1', 'dyck.cd1', 'chase.cd1', 'editdist.cd1')
SKILLS = {'copy': ('copy', 'reverse'), 'tables': ('s5_table', 'z60_table', 'add_table'), 'isa': ('isa',),
          'bind': ('bind',), 'countsort': ('count', 'sort'), 'dyck': ('dyck',), 'chase': ('chase',),
          'editdist': ('editdist',)}
FRAME_OF = {s: f for f, ss in SKILLS.items() for s in ss}
CHART = 16   # scope chart: 8 token flags, 3 position flags, 5 spare (zero)
LANES = 16   # selector lanes: one per frame, 8 spare (zero)


def spec(charts=DEFAULT):
    if tuple(t.split('.')[0] for t in charts) != ORDER or any(t not in CHARTS for t in charts):
        raise ValueError('switch/1 needs one known chart per frame, in scope order')
    return (VERSION2 if any(t in ELECTRODE for t in charts) else VERSION) + ':' + '+'.join(charts)


def parse(text):
    head, _, body = text.partition(':')
    charts = tuple(body.split('+'))
    if head not in (VERSION, VERSION2) or spec(charts) != text:
        raise ValueError('unknown switch chart: ' + text)
    return charts


def frame_class(tag):
    mod, cls, kind = CHARTS[tag]
    return getattr(import_module('.' + mod, __package__), cls), kind


def frame_heads(tag):
    cls, kind = frame_class(tag)
    if kind == 'reader':
        plan = C.layout(tag)
        return len(plan['groups']) + len(plan['aux'])
    return cls.ng + cls.extras


def geometry(charts=DEFAULT):
    heads = [frame_heads(t) for t in charts]
    return 16 * (sum(heads) + 2), sum(heads) + 2


def frame_config(c, tag):
    H = frame_heads(tag); _, kind = frame_class(tag)
    return replace(c, width=16 * H, heads=H, switch_chart='', reader_chart=tag if kind == 'reader' else '',
                   cd_chart=ELECTRODE.get(tag, tag) if kind == 'cd' else '')


def electrode(block, ends, c):
    """readout-v1 `readout_fix.install` on one FieldBank frame and its ends (chart 'electrode')."""
    from . import readout_fix as RF
    if not (hasattr(block, 'outids') and isinstance(block.mlp[2], nn.Linear) and isinstance(ends.norm, C.CodeNorm)):
        raise ValueError('the electrode chart replaces a cd1 FieldBank writer/CodeNorm/readout')
    block.mlp[2], ends.norm, ends.readout = RF.chart(c.vocab_size, c.width, block.outids)


def _bus(self, y):
    return y  # frame forward stops at its pre-FF bus; the switch owns the FF seam


def bus_only(frame):
    """Class swap: the frame's own forward returns its pre-FF bus. Its native
    FF stays reachable as `native_feedforward` (same function object)."""
    cls = type(frame)
    frame.__class__ = type(cls.__name__, (cls,), {'feedforward': _bus, 'native_feedforward': cls.feedforward,
                                                  '__module__': cls.__module__})
    return frame


# ----------------------------------------------------------------- scope chart
def token_flags(V):
    from lfc import vocab as W
    f = torch.zeros(V, 8, dtype=torch.bool)
    f[W.GET, 0] = True
    f[[W.COPY, W.REVERSE], 1] = True
    f[[*W.S5, *W.Z60], 2] = True
    f[list(W.DIGITS), 3] = True
    f[W.BIND, 4] = True
    f[[W.COUNT, W.SORT], 5] = True
    f[W.DYCK, 6] = True
    f[W.LETTERS[-1], 7] = True
    return f


class ScopeChips(nn.Module):
    """Antipodal token flags (no zero coefficient in a live row), padded."""
    def __init__(self, V):
        super().__init__(); self.chips = nn.Parameter(token_flags(V).float() * 2 - 1)

    @property
    def weight(self): return F.pad(self.chips, (0, CHART - 8))

    def forward(self, i): return F.embedding(i, self.weight)


class ScopePosition(nn.Module):
    """Antipodal [fixed, fixed index 1, scratch index 0] flags, on lanes 8..10."""
    def __init__(self, seg):
        super().__init__(); self.seg = seg
        k = torch.arange(4 * seg); role, idx = k // seg, k % seg
        flags = torch.stack((role == 1, (role == 1) & (idx == 1), (role == 2) & (idx == 0)), -1)
        self.chips = nn.Parameter(flags.float() * 2 - 1)

    @property
    def weight(self): return F.pad(self.chips, (8, CHART - 11))

    def at(self, kind, *, lookup=F.embedding, status=False):
        from lfc.positions import segment_index
        role = kind.masked_fill(kind == 4, 0) if status else kind
        return lookup(role.long() * self.seg + segment_index(kind, self.seg - 1), self.weight) * (kind != 0)[..., None]


# ------------------------------------------------------------- union ends
class UnionEmbed(nn.Module):
    def __init__(self, parts):
        super().__init__(); self.part = nn.ModuleDict(parts)

    @property
    def weight(self):
        return F.pad(torch.cat([p.weight for p in self.part.values()], -1), (0, LANES))

    def forward(self, i):
        return F.pad(torch.cat([p(i) for p in self.part.values()], -1), (0, LANES))


class UnionPosition(nn.Module):
    def __init__(self, parts):
        super().__init__(); self.part = nn.ModuleDict(parts)

    @property
    def weight(self):
        return F.pad(torch.cat([p.weight for p in self.part.values()], -1), (0, LANES))

    def at(self, kind, *, lookup=F.embedding, status=False):
        return F.pad(torch.cat([p.at(kind, lookup=lookup, status=status) for p in self.part.values()], -1), (0, LANES))


class UnionNorm(nn.Module):
    """Each frame's own norm, gated by its restored selector lane in h."""
    def __init__(self, parts, slices, lanes):
        super().__init__(); self.part = nn.ModuleDict(parts); self.slices = slices; self.lanes = lanes

    def forward(self, h):
        sel = C.bit(h[..., self.lanes])
        out = []
        for i, (name, norm) in enumerate(self.part.items()):
            s, z = sel[..., i:i + 1], h[..., self.slices[name]]
            out.append(s * norm(z) if bool((s != 0).any()) else torch.zeros_like(z))
        return F.pad(torch.cat(out, -1), (0, CHART + LANES))


class UnionReadout(nn.Module):
    def __init__(self, parts):
        super().__init__(); self.part = nn.ModuleDict(parts)

    @property
    def weight(self):
        return F.pad(torch.cat([p.weight for p in self.part.values()], -1), (0, CHART + LANES))


# --------------------------------------------------------------- BIND frame
class Bind(FieldBank):
    """BIND in code units (FieldBank family, see countsort_cd).

    H0..32 fetch three fixed columns each (2..100; one 4-bit digit lane per
    member, zero = non-digit). H33 reads the immutable BIND header at fixed
    index 1, H34 the EQ address (8 bits), H35 the scratch veto. D576 = 36x16.
    FF: the query is the field at EQ-1; candidate keys are even offsets up to
    EQ-4 whose restored digit equals the query; the LAST candidate is the one
    with no later candidate (suffix count zero-test); the answer is the field
    one column later. One emit: STATUS DONE only from the header permission
    on the scratchless geometry, computed on this pass from immutable parents.
    13 symbol GELUs (10 digits, EMPTY, MASK, DONE). Extra combinational work:
    99 equalities, one suffix scan, one shifted product, decimal render.
    """
    start = 2; ng = 33; group = 3; nbit = 4; extras = 3

    def field(self, ids):
        from lfc import vocab as V
        return C.ReaderBlock.bit_encode(eq(ids[..., None], torch.tensor(V.DIGITS, device=ids.device)), 4, 1)

    def additional(self, ids, p, idx, role, context):
        from lfc import vocab as V
        fixed = role[..., 1]
        return [(fixed * eq(idx, 1), eq(ids, V.BIND)[..., None]), (fixed * eq(ids, V.EQ), p[..., :8]),
                (role[..., 2], role[..., 2:3])]

    def feedforward(self, y):
        from lfc import vocab as V
        bits, a, p = self.unbus(y); idx, role = self.geometry(p); f = C.ReaderBlock.number(bits)
        cols = self.offsets.flatten(); end = C.ReaderBlock.number(a[:, 1, :8])
        query = (f * eq(cols, end[:, None] - 1)).sum(-1)
        key = ((cols - self.start) % 2 == 0).to(y.dtype)
        hit = key * ge(end[:, None] - 4, cols) * ge(f, 1) * eq(f, query[:, None])
        later = hit.flip(-1).cumsum(-1).flip(-1) - hit
        last = hit * eq(later, 0)
        value = (last[:, :-1] * f[:, 1:]).sum(-1)
        active = a[:, 0, 0] * (1 - a[:, 2, 0])
        return self.emit(V.DIGITS.start + value - 1, role, active)


# ------------------------------------------------------------------- switch
class Switch(nn.Module):
    """The single bank block. See module docstring."""
    def __init__(self, c):
        super().__init__()
        from lfc import model as M
        self.charts = parse(c.switch_chart); D, H = geometry(self.charts)
        if (c.width, c.heads) != (D, H):
            raise ValueError(f'switch/1 width/heads must be {D}/{H}')
        self.frames = nn.ModuleDict(); self.slices = {}; self.tags = {}; ends = {}; at = 0
        for name, tag in zip(ORDER, self.charts, strict=True):
            fc = frame_config(c, tag); cls, kind = frame_class(tag)
            block = cls(fc); e = M.Ends(fc)
            (block.install_ends if kind == 'reader' else block.install)(e)
            if tag in ELECTRODE:
                electrode(block, e, fc)
            self.frames[name] = bus_only(block); ends[name] = e; self.tags[name] = tag
            self.slices[name] = slice(at, at + fc.width); at += fc.width
        self.chart = slice(at, at + CHART); self.lanes = slice(at + CHART, at + CHART + len(ORDER))
        self.width = D; self.heads = H; self._frame = None; self._ends = ends  # handed to the coda by install()

    def scope(self, z, valid):
        """integrate-v3 OperandBus.scope on snapped immutable flags. z: [S,L,16]."""
        t = C.clip(.5 + 2 * z[..., :8]); q = C.clip(.5 + 2 * z[..., 8:11]) * valid[..., None]
        fix, head, scr0 = q.unbind(-1)
        hdr = C.bit((t * head[..., None]).sum(1)); gets = (t[..., 0] * fix).sum(1); scr = C.bit(scr0.sum(1))
        isa = C.box(gets - 3, .125); one = C.box(gets - 1, .125); clean = 1 - isa
        _, cr, tab, dig, bind, cs, dyck, last = hdr.unbind(-1)
        return torch.stack((clean * cr, clean * one * (tab + dig * (1 - scr)), isa, clean * bind, clean * cs,
                            clean * dyck, clean * one * dig * scr, clean * one * last), -1)

    def forward(self, x, valid, rows, cols, rope):
        seqs, seq = rows.unique_consecutive(return_inverse=True)
        g = self.scope(x[..., self.chart][seqs], valid[seqs].to(x.dtype))
        out = x.new_zeros(len(rows), x.size(-1))
        for i, (name, f) in enumerate(self.frames.items()):
            on = g[:, i] != 0
            if not bool(on.any()):
                continue
            keep = on[seq]; sl = self.slices[name]
            bus = f(x[..., sl], valid, rows[keep], cols[keep], rope)
            self._frame = name
            try:
                y = self.feedforward(torch.cat((bus, g[seq[keep], i, None]), -1))
            finally:
                self._frame = None
            out[keep, sl] = y[:, :-1]; out[keep, self.lanes.start + i] = y[:, -1]
        return out

    def feedforward(self, y):
        """FF seam of the ACTIVE frame: its native FF on its own bus; the last
        lane is its selector, restored and passed to the coda."""
        f = self.frames[self._frame]
        return torch.cat((f.native_feedforward(y[:, :-1]), C.bit(y[:, -1:])), -1)


def install(model):
    """Called by the opt-in kit loader when config.switch_chart is set."""
    c = model.config
    if not (c.done_slot and c.loop_bank and c.bank_size == 1 and c.rope == 'on' and c.positions == 'learned'
            and c.pos_max_index == 256 and not (c.tied or c.wire_rail or c.port_skip or c.mask_skip
                                               or c.packet_rail or c.reader_chart or c.reader_bound or c.cd_chart)):
        raise ValueError('switch/1 expects a plain marked loop-bank config')
    b = Switch(c); ends = b.__dict__.pop('_ends'); e = model.ends
    e.embed = UnionEmbed({**{n: ends[n].embed for n in ORDER}, 'scope': ScopeChips(c.vocab_size)})
    e.pos = UnionPosition({**{n: ends[n].pos for n in ORDER}, 'scope': ScopePosition(1 + c.pos_max_index)})
    e.norm = UnionNorm({n: ends[n].norm for n in ORDER}, b.slices, b.lanes)
    e.readout = UnionReadout({n: ends[n].readout for n in ORDER})
    model.blocks = nn.ModuleList([b])
    return model


def build(parent_config, charts=DEFAULT):
    """Fresh switch/1 LFC from code; parent supplies vocabulary/clock fields only."""
    from lfc.model import LFC
    D, H = geometry(charts)
    c = replace(parent_config, width=D, heads=H, reader_chart='', reader_bound=False, cd_chart='',
                switch_chart=spec(charts), wire_rail=False, port_skip=False, mask_skip=0, packet_rail=False)
    return LFC(c).eval().requires_grad_(False)


def frame_of(model, skill):
    """(name, frame block, slice) serving a skill. Evaluation adapters only."""
    b = model.blocks[0]; name = FRAME_OF[skill]
    return name, b.frames[name], b.slices[name]
