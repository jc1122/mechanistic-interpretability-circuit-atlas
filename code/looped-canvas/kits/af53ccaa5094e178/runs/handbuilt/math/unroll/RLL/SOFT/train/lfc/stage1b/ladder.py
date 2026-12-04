"""ladder/1 (opus-lfc1b-ladder-v1, row 211): switch/2 on a narrower residual.

The frames, every frame tensor, the scope formula, the FF seam, the selector
lanes and the per-frame coda are switch/2's (`integrate4`), built from the same
code. Only the residual layout changes. One frame runs per sequence, and the
coda reads only the serving frame's lanes, so two things can be shared:

  x plane  Each physical lane holds ONE column of one frame's (embedding,
           position) table, stored once by an owner part. A frame gathers its
           D_f input lanes from it (`rho`, a fixed index map; repeats allowed).
           Lanes that a frame's tables leave at zero map to a zero lane.
  h plane  Time-shared. Frame f scatters the lanes its own norm reads into h
           (`wsrc` -> `wdst`); the coda gathers them back into the frame's own
           coordinates (`gamma`) and runs switch/2's gated norm and readout
           there. The coda width is switch/2's (6176), not D.
  reserve  16 lanes that are zero in x: the 8 selector lanes (bypass h = x
           reads no selector, as in switch/2) and 8 zero lanes.

Layouts (one per rung; `plan`):
  L1  gpm-v1 L1, one plane: bind/countsort/dyck share one slice and
      chase/editdist share another (identical tables). D 4928.
  L2  gpm-v1 L2, one plane: 16-lane entry heads with identical columns are
      stored once across frames; work heads (zero in x) are time-shared.
  L3  L2 per lane instead of per head.
  P1  two planes: x stores a column once across frames, and keeps a frame's
      own replicas as separate lanes; h holds the coda-read lanes, replicas
      kept.
  P2  P1 with each distinct x column stored once (a frame's replicas read one lane).
  P3  P2 with the coda's replica lanes stored once (`coda_reads` classes).
  P4  P3 with x columns equal up to a power of two stored once, at the
      largest owner scale; the gather multiplies by an exact 2^-k (`kappa`,
      integer exponents).
  S1..S6  P4 with pairs of x lanes overlaid (one lane holds the sum of two
      owner columns) until D = 576, 560, ..., 496 (`_overlay`). NOT exact:
      a reader of one column also sees the other. Pairs are chosen by
      exposure, cheapest first. Below D496 the h plane binds: tables' coda
      reads 467 electrode lanes (one per output token + pilot).
  Q   two planes, Q-safe: x one lane per (frame, nonzero column), never
      shared, so every part is stored and each frame reads only its own
      quantized parameters; h as P3. D 4032. Zero columns read the zero lane.
  Q0  Q; a frame's all-zero x columns are constants (masked gather), so
      act8 shift dither on the stored zero lane never reaches them. D 4032.
  Qz  Q; frame f's i-th all-zero x column reads its own always-zero lane
      (a pool shared across frames), so act8 shift dither on zero columns
      is independent per column, as in switch/2. D 4560.
  Q1  Q plus L1's exact dedup: within an L1 family (bind/countsort/dyck,
      chase/editdist), a column bitwise equal to an earlier member's column
      at the same index reads that member's lane. Sharing stays inside the
      families L1 shares, and no frame reads another family's parameters.
  L0  control: switch/2's own one-plane layout with the frames in reverse
      ORDER. D 6176; an independent act8 shift/stochastic realization.

Clean ticks are bitwise switch/2's whenever the gathered values are
(checked per rung by the ladder worker, not assumed). Noise and
quantization are not invariant: row-RMS noise spreads over D lanes,
shared lanes give correlated draws, and a shared part is quantized once.
The ladder measures exactly that.

No ID from the caller, no gather by a runtime ID: every index map is a
compile-time constant of the layout, recomputed from code at load. The
config string carries the layout digest.
"""
import hashlib
import json
import math
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from . import integrate4 as I
from .rules import contract as C

VERSION = 'ladder/1'
LAYOUTS = ('L1', 'L2', 'L3', 'P1', 'P2', 'P3', 'P4', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'Q', 'Q0', 'Qz', 'L0', 'Q1')
QSAFE = ('Q', 'Q0', 'Qz')  # two planes, no x lane shared: each frame reads only its own quantized parameters
TARGET = {'S1': 576, 'S2': 560, 'S3': 544, 'S4': 528, 'S5': 512, 'S6': 496}  # overlay rungs: residual width D
FAMILIES = (('copy',), ('tables',), ('isa',), ('bind', 'countsort', 'dyck'), ('chase', 'editdist'))
FAMILY_OF = {f: i for i, fam in enumerate(FAMILIES) for f in fam}
RESERVED = 16  # zero in x: [0, 8) selector lanes (one per frame), [8, 16) zero lanes


def round16(n):
    return -(-int(n) // 16) * 16


# ------------------------------------------------------------------ census
def pos_tag(pos):
    """Identity of a position module's index law: `at()` bytecode (every stage-1b
    position class computes lookup(role*seg + segment_index) * (kind != 0)), seg, rows."""
    code = type(pos).at.__code__
    return hashlib.sha1(code.co_code + repr((code.co_names, code.co_consts, getattr(pos, 'seg', None),
                                             tuple(pos.weight.shape[:-1]))).encode()).hexdigest().encode()


def lane_keys(e, pow2=False):
    """One entry per x lane of a frame: None when its embedding and position columns
    are both all zero, else (key, exponent). Equal keys mean bitwise-equal lane
    content x = embed(ids) + pos.at(kind) for every input (pow2: equal after an exact
    division by a power of two; exponent = that power). Every embedding is a plain
    F.embedding of its table; a lane whose position column is zero carries no
    position term, so its key does not depend on the position module."""
    E = e.embed.weight.detach().float().cpu(); P = e.pos.weight.detach().float().cpu(); tag = pos_tag(e.pos)
    out = []
    for j in range(E.shape[1]):
        a, b = E[:, j], P[:, j]
        if not (bool(a.any()) or bool(b.any())):
            out.append(None); continue
        k = 0
        if pow2:
            k = math.frexp(float(torch.cat((a, b)).abs().max()))[1]
            a, b = a * math.ldexp(1., -k), b * math.ldexp(1., -k)
        body = a.numpy().tobytes() + (b'|' + tag + b'|' + b.numpy().tobytes() if bool(b.any()) else b'|nopos')
        out.append((hashlib.sha1(body).hexdigest(), k))
    return out


def coda_reads(norm, width):
    """(lanes, class) the frame's own norm reads from h, and the replica class of
    each lane (lanes of one class carry bitwise-equal values by construction:
    `mass_expand` and `ElectrodeWriter` repeat one wire)."""
    if isinstance(norm, C.VoltageNorm):
        n = norm.K + 52
        return [r * n + k for r in range(norm.r) for k in range(norm.K + 1)], [k for r in range(norm.r) for k in range(norm.K + 1)]
    if type(norm).__name__ == 'PilotSnap':
        return list(range(norm.V)), list(range(norm.V))
    return list(range(width)), list(range(width))


# ------------------------------------------------------------------ layouts
class Plan:
    """A layout. Pure data; `json()` is its identity."""
    def __init__(self, name, D, chart, reserve, src, rho, kappa, wsrc, wdst, gamma, note):
        self.name, self.D, self.chart, self.reserve = name, D, chart, reserve
        self.src, self.rho, self.kappa, self.wsrc, self.wdst, self.gamma, self.note = src, rho, kappa, wsrc, wdst, gamma, note
        self.lanes = reserve; self.zero = reserve + 8; self.merges = None
        self.pool = None  # Qz: (first lane, size) of the always-zero lanes that frames' zero columns read

    def json(self):
        j = dict(version=VERSION, name=self.name, D=self.D, chart=self.chart, reserve=self.reserve,
                 src={k: v for k, v in self.src.items()}, rho=self.rho, kappa=self.kappa,
                 wsrc=self.wsrc, wdst=self.wdst, gamma=self.gamma)
        if self.merges is not None:  # overlay rungs only: exact layouts keep their ladder/1 digests
            j['merges'] = self.merges
        return j

    def digest(self):
        return hashlib.sha256(json.dumps(self.json(), sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def stats(self):
        readers = {}; zcols = {}
        def zero(l):
            return l == self.zero or (self.pool is not None and self.pool[0] <= l < self.pool[0] + self.pool[1])
        for f, r in self.rho.items():
            zcols[f] = sum(zero(l) for l in r)
            for j, l in enumerate(r):
                if not zero(l):
                    readers.setdefault(l, set()).add(f)
        x_used = len(readers); shared = sum(len(v) > 1 for v in readers.values())
        h_used = len({l for v in self.wdst.values() for l in v})
        s = dict(D=self.D, x_lanes=x_used, x_shared=shared, x_shared_fraction=shared / max(1, x_used),
                 h_lanes=h_used, h_max_frame=max(len(v) for v in self.wdst.values()),
                 chart=self.chart, reserve=self.reserve, D4=self.D / sum(len(v) for v in self.rho.values()),
                 zero_cols=zcols, zero_pool=self.pool[1] if self.pool else 0)
        if self.merges is not None:
            e = [m[2] for m in self.merges]
            s.update(merges=len(e), exposure_sum=sum(e), exposure_max=max(e, default=0), exposure_zero=sum(v == 0 for v in e))
        return s


def _owners(width, entries):
    """entries: {(frame, col): phys} with keys; returns phys -> (frame, col, exp) owner (largest exponent, then ORDER)."""
    own = {}
    for (f, j, k), p in entries:
        cur = own.get(p)
        if cur is None or k > cur[2]:
            own[p] = (f, j, k)
    return own


def _overlay(p, ends, name):
    """Overlay rung `name` from the P4 plan `p`: pairs of x lanes share one physical lane (the table
    holds the SUM of the two owner columns) until D = TARGET[name]. Only x changes; kappa, wsrc and the
    h classes are P4's, with h renumbered around the new reserve.
    Pair cost (exposure) = sum over the readers of each lane of the tokens that reader's own embedding
    table knows (a nonzero row) on which the OTHER lane's column is nonzero. 0 = no reader meets the
    other column on a token it reads. Lanes with a position term never overlay (nonzero at every
    token). Greedy: cheapest pair first, ties by lane index; a lane joins at most one pair."""
    import numpy as np
    order = list(I.ORDER); n = p.chart; target = TARGET[name]
    owner = {}
    for f, (dst, col) in p.src.items():
        for d, j in zip(dst, col):
            owner[d] = (f, j)
    if sorted(owner) != list(range(n)) or any(l >= n and l != p.zero for f in order for l in p.rho[f]):
        raise ValueError(f'{name}: P4 x lanes are not owned 0..{n - 1}')
    tab = {f: ends[f].embed.weight.detach().float().cpu() for f in order}
    supp = np.stack([(tab[f][:, j] != 0).numpy() for f, j in (owner[l] for l in range(n))]).astype(np.float64)
    pos = np.array([bool(ends[f].pos.weight.detach()[:, j].any()) for f, j in (owner[l] for l in range(n))])
    know = np.stack([(tab[f] != 0).any(1).numpy() for f in order]).astype(np.float64)
    R = np.zeros((n, len(order)))
    for i, f in enumerate(order):
        for l in p.rho[f]:
            if l < n:
                R[l, i] = 1.
    X = R @ (supp @ know.T).T  # X[a, b]: tokens of lane b known by lane a's readers
    X = X + X.T; X[pos, :] = np.inf; X[:, pos] = np.inf
    need = n - (target - I.CHART - RESERVED)
    iu, ju = np.triu_indices(n, 1); cost = X[iu, ju]; used = np.zeros(n, bool); merges = []
    for t in np.lexsort((ju, iu, cost)):
        if len(merges) == need or not np.isfinite(cost[t]):
            break
        a, b = int(iu[t]), int(ju[t])
        if not (used[a] or used[b]):
            used[a] = used[b] = True; merges.append([a, b, int(cost[t])])
    if len(merges) < need:
        raise ValueError(f'{name}: {len(merges)} of {need} overlay pairs available')
    group = list(range(n))
    for a, b, _ in merges:
        group[b] = a
    new = {g: i for i, g in enumerate(sorted(set(group)))}; phys = [new[group[l]] for l in range(n)]
    chart = len(new); reserve = chart + I.CHART; zero = reserve + 8
    rho = {f: [phys[l] if l < n else zero for l in p.rho[f]] for f in order}
    src = {}
    for l in range(n):
        f, j = owner[l]; src.setdefault(f, [[], []]); src[f][0].append(phys[l]); src[f][1].append(j)
    span = sum(len(v) for v in p.rho.values())
    hl4 = [l for l in range(p.reserve + RESERVED + span) if not p.reserve <= l < p.reserve + RESERVED]
    hl = [l for l in range(reserve + RESERVED + span) if not reserve <= l < reserve + RESERVED]
    at = {l: i for i, l in enumerate(hl4)}
    wdst = {f: [hl[at[l]] for l in p.wdst[f]] for f in order}
    gamma = {f: [zero if l == p.zero else hl[at[l]] for l in p.gamma[f]] for f in order}
    D = round16(max(reserve + RESERVED, 1 + max(max(v) for v in wdst.values())))
    if D != target:
        raise ValueError(f'{name}: D{D} != target {target}')
    e = [m[2] for m in merges]
    q = Plan(name, D, chart, reserve, src, rho, p.kappa, p.wsrc, wdst, gamma,
             f'P4 with {need} x lane pairs overlaid (exposure sum {sum(e)}, max {max(e, default=0)}); NOT exact')
    q.merges = merges
    return q


def plan(name, b, ends):
    """Layout `name` for a switch/2 block `b` (frames, coda slices) and its frame ends."""
    if name not in LAYOUTS:
        raise ValueError('unknown ladder layout: ' + name)
    if name in TARGET:
        return _overlay(plan('P4', b, ends), ends, name)
    order = list(I.ORDER); Df = {f: b.slices[f].stop - b.slices[f].start for f in order}
    pow2 = name == 'P4'
    keys = {f: lane_keys(ends[f], pow2) for f in order}
    entries = []  # ((frame, col, exp), phys)
    if name in ('L0', 'L1', 'L2', 'L3'):
        phys = {}
        if name in ('L0', 'L1'):  # L0: switch/2's own one-plane layout, frames in reverse ORDER (a control:
            at = 0               # same D and row contents, an independent act8 shift/stochastic realization)
            for fam in ([(f,) for f in reversed(order)] if name == 'L0' else FAMILIES):
                for f in fam:
                    phys[f] = [at + j for j in range(Df[f])]
                at += max(Df[f] for f in fam)
            used = at
        else:
            g = 16 if name == 'L2' else 1
            slot, work = {}, {}
            for f in order:  # entry units: key tuple x occurrence within the frame
                seen = {}
                for u in range(Df[f] // g):
                    kk = tuple(keys[f][u * g:(u + 1) * g])
                    if all(k is None for k in kk):
                        continue
                    occ = seen.get(kk, 0); seen[kk] = occ + 1
                    slot.setdefault((kk, occ), len(slot))
            n_entry = len(slot); maxwork = 0
            for f in order:
                seen = {}; w = 0; phys[f] = []
                for u in range(Df[f] // g):
                    kk = tuple(keys[f][u * g:(u + 1) * g])
                    if all(k is None for k in kk):
                        base = (n_entry + w) * g; w += 1
                    else:
                        occ = seen.get(kk, 0); seen[kk] = occ + 1; base = slot[(kk, occ)] * g
                    phys[f] += [base + i for i in range(g)]
                maxwork = max(maxwork, w)
            used = (n_entry + maxwork) * g
        chart = used; reserve = chart + I.CHART; D = round16(reserve + RESERVED)
        content = {}
        for f in order:
            for j, p in enumerate(phys[f]):
                if keys[f][j] is not None:
                    if content.setdefault(p, keys[f][j][0]) != keys[f][j][0]:
                        raise ValueError(f'{name}: lane {p} has two different x columns')
                    entries.append(((f, j, keys[f][j][1]), p))
        for f in order:  # a lane zero in f's tables must carry no other frame's content
            for j, p in enumerate(phys[f]):
                if keys[f][j] is None and p in content:
                    raise ValueError(f'{name}: {f} lane {j} reads another frame content at {p}')
        rho = {f: phys[f] for f in order}; gamma = {f: phys[f] for f in order}
        wsrc = {f: list(range(Df[f])) for f in order}; wdst = {f: phys[f] for f in order}; kappa = None
        note = 'one plane: x, h and the coda share each frame map'
    else:
        def skey(f, j, k, occ):  # the x slot of frame f's nonzero column j (content key k)
            if name == 'Q1':  # L1's dedup only: equal content at the same index inside one L1 family
                return (FAMILY_OF[f], j, k[0])
            return (f, j) if name in QSAFE else (k[0], occ)  # Q*: no lane is shared
        slot = {}
        for f in order:
            seen = {}
            for j, k in enumerate(keys[f]):
                if k is None:
                    continue
                occ = 0
                if name == 'P1':
                    occ = seen.get(k[0], 0); seen[k[0]] = occ + 1
                slot.setdefault(skey(f, j, k, occ), len(slot))
        chart = len(slot); reserve = chart + I.CHART; zero = reserve + 8
        pool = reserve + RESERVED; zmax = 0  # Qz: frame f's i-th zero column reads lane pool + i (zero in x)
        rho, xk = {}, {}
        for f in order:
            seen = {}; rho[f] = []; z = 0
            for j, k in enumerate(keys[f]):
                if k is None:
                    rho[f].append(pool + z if name == 'Qz' else zero); z += 1; continue
                occ = 0
                if name == 'P1':
                    occ = seen.get(k[0], 0); seen[k[0]] = occ + 1
                p = slot[skey(f, j, k, occ)]; rho[f].append(p); entries.append(((f, j, k[1]), p))
            zmax = max(zmax, z)
        hl = [l for l in range(reserve + RESERVED + sum(Df.values())) if not reserve <= l < reserve + RESERVED]
        wsrc, wdst, gamma = {}, {}, {}
        for f in order:
            lanes, cls = coda_reads(ends[f].norm, Df[f])
            if name in ('P1', 'P2'):
                wsrc[f] = lanes; wdst[f] = hl[:len(lanes)]; to = dict(zip(lanes, wdst[f]))
            else:
                rep = {}
                for l, c in zip(lanes, cls):
                    rep.setdefault(c, l)
                wsrc[f] = list(rep.values()); wdst[f] = hl[:len(rep)]; where = dict(zip(rep, wdst[f]))
                to = {l: where[c] for l, c in zip(lanes, cls)}
            gamma[f] = [to.get(j, zero) for j in range(Df[f])]
        D = round16(max(reserve + RESERVED + (zmax if name == 'Qz' else 0), 1 + max(max(v) for v in wdst.values())))
        kappa = None
        if pow2:
            own = _owners(D, entries)
            kappa = {f: [0] * Df[f] for f in order}  # exponents: the frame reads x * 2^kappa (exact)
            for (f, j, k), p in entries:
                kappa[f][j] = k - own[p][2]
        note = {'P1': 'two planes; x per column with replicas, h coda lanes with replicas',
                'P2': 'two planes; x one lane per distinct column, h coda lanes with replicas',
                'P3': 'two planes; x one lane per distinct column, h one lane per replica class',
                'P4': 'P3; x columns equal up to 2^k share one lane at the largest scale',
                'Q': 'two planes; x one lane per frame column, never shared (each frame reads only its own '
                     'quantized parameters; act8 rows keep switch/2 nonzeros), h one lane per replica class',
                'Q0': 'Q; a frame\'s all-zero x columns are constants inside the frame (masked gather), not the '
                      'stored zero lane, so act8 shift noise on the zero lane never reaches them',
                'Qz': 'Q; frame f\'s i-th all-zero x column reads its own always-zero lane (pool, shared across '
                      'frames), so act8 shift noise on zero columns is independent per column as in switch/2',
                'Q1': 'Q plus L1\'s exact dedup: inside an L1 family, a column bitwise equal to an earlier member\'s '
                      'column at the same index reads that lane; no frame reads another family\'s parameters'}[name]
    own = _owners(D, entries)
    src = {}
    for p, (f, j, _) in sorted(own.items()):
        src.setdefault(f, [[], []]); src[f][0].append(p); src[f][1].append(j)
    out = Plan(name, D, chart, reserve, src, rho, kappa, wsrc, wdst, gamma, note)
    if name == 'Qz':
        out.pool = (reserve + RESERVED, zmax)
    return out


# ------------------------------------------------------------------ union ends
class RungTable(nn.Module):
    """x table of the rung: each owner part's columns copied to their physical lanes, exactly."""
    def __init__(self, parts, src, D, chart):
        super().__init__(); self.part = nn.ModuleDict(parts); self.D = D
        lanes = [d for dst, _ in src.values() for d in dst]
        self.add = len(lanes) != len(set(lanes))  # overlay rungs: a lane sums its owner columns
        for f, (dst, col) in src.items():
            self.register_buffer('dst_' + f, torch.tensor(dst, dtype=torch.long), persistent=False)
            self.register_buffer('col_' + f, torch.tensor(col, dtype=torch.long), persistent=False)
        self.register_buffer('dst_scope', torch.arange(chart, chart + I.CHART), persistent=False)
        self.register_buffer('col_scope', torch.arange(I.CHART), persistent=False)

    def scatter(self, vals):
        v0 = next(iter(vals.values())); out = v0.new_zeros(*v0.shape[:-1], self.D)
        for f, v in vals.items():
            d, c = getattr(self, 'dst_' + f), getattr(self, 'col_' + f)
            if self.add:
                out.index_add_(out.dim() - 1, d, v[..., c])
            else:
                out[..., d] = v[..., c]
        return out

    @property
    def weight(self):
        return self.scatter({f: p.weight for f, p in self.part.items()})


class RungEmbed(RungTable):
    def forward(self, i):
        return F.embedding(i, self.weight)


class RungPosition(RungTable):
    def at(self, kind, *, lookup=F.embedding, status=False):
        return self.scatter({f: p.at(kind, lookup=lookup, status=status) for f, p in self.part.items()})


class RungNorm(nn.Module):
    """switch/2's UnionNorm on gathered lanes: each frame's own norm, gated by its restored
    selector lane, in switch/2's coda coordinates (width sum(D_f) + 32)."""
    def __init__(self, parts, gamma, lanes):
        super().__init__(); self.part = nn.ModuleDict(parts); self.lanes = lanes
        for f, g in gamma.items():
            self.register_buffer('gamma_' + f, torch.tensor(g, dtype=torch.long), persistent=False)

    def forward(self, h):
        sel = C.bit(h[..., self.lanes])
        out = []
        for i, (name, norm) in enumerate(self.part.items()):
            s, z = sel[..., i:i + 1], h[..., getattr(self, 'gamma_' + name)]
            out.append(s * norm(z) if bool((s != 0).any()) else torch.zeros_like(z))
        return F.pad(torch.cat(out, -1), (0, I.CHART + I.LANES))


# ------------------------------------------------------------------ block
class Rung(nn.Module):
    """switch/2's block on the rung layout. `slices` stay switch/2's coda slices
    (quant's frame observer reads the coda output there); x is read by `rho`."""
    scope = I.Switch.scope
    feedforward = I.Switch.feedforward

    def __init__(self, sw, p):
        super().__init__()
        self.frames = sw.frames; self.slices = sw.slices; self.tags = sw.tags; self.charts = sw.charts
        self.chart = slice(p.chart, p.chart + I.CHART); self.lanes = slice(p.lanes, p.lanes + len(I.ORDER))
        self.width = p.D; self.heads = p.D // 16; self._frame = None; self.layout = p.name
        for f in I.ORDER:
            self.register_buffer('rho_' + f, torch.tensor(p.rho[f], dtype=torch.long), persistent=False)
            self.register_buffer('wsrc_' + f, torch.tensor(p.wsrc[f], dtype=torch.long), persistent=False)
            self.register_buffer('wdst_' + f, torch.tensor(p.wdst[f], dtype=torch.long), persistent=False)
            k = None if p.kappa is None or not any(p.kappa[f]) else torch.tensor([math.ldexp(1., e) for e in p.kappa[f]])
            self.register_buffer('kappa_' + f, k, persistent=False)
            z = torch.tensor([l == p.zero for l in p.rho[f]]) if p.name == 'Q0' else None
            self.register_buffer('zmask_' + f, z, persistent=False)  # Q0: the frame's all-zero x columns

    def forward(self, x, valid, rows, cols, rope):
        seqs, seq = rows.unique_consecutive(return_inverse=True)
        g = self.scope(x[..., self.chart][seqs], valid[seqs].to(x.dtype))
        out = x.new_zeros(len(rows), x.size(-1))
        for i, (name, f) in enumerate(self.frames.items()):
            on = g[:, i] != 0
            if not bool(on.any()):
                continue
            keep = on[seq]; xf = x[..., getattr(self, 'rho_' + name)]; k = getattr(self, 'kappa_' + name)
            if k is not None:  # exact powers of two (math.ldexp); 1.0 off the shared lanes
                xf = xf * k.to(xf.dtype)
            z = getattr(self, 'zmask_' + name)
            if z is not None:  # Q0: constant zeros (FP32: the zero lane is exactly 0, so clean ticks are unchanged)
                xf = xf.masked_fill(z, 0.)
            bus = f(xf, valid, rows[keep], cols[keep], rope)
            self._frame = name
            try:
                y = self.feedforward(torch.cat((bus, g[seq[keep], i, None]), -1))
            finally:
                self._frame = None
            at = keep.nonzero()[:, 0]
            out[at[:, None], getattr(self, 'wdst_' + name)] = y[:, getattr(self, 'wsrc_' + name)]
            out[keep, self.lanes.start + i] = y[:, -1]
        return out


def parse(text):
    head, name, digest = text.split(':')
    if head != VERSION or name not in LAYOUTS or len(digest) != 12:
        raise ValueError('unknown ladder chart: ' + text)
    return name, digest


def install(model):
    """Kit hook (ladder-v1 opt-in patch): config.ladder_chart = 'ladder/1:<layout>:<digest12>'
    on a switch/2 config of the rung width. Builds switch/2's frames from code at switch/2's
    geometry, then the rung layout from their tables; the digest must match."""
    c = model.config; name, digest = parse(c.ladder_chart)
    D2, H2 = I.geometry(I.parse(c.switch_chart))
    sw = I.Switch(replace(c, width=D2, heads=H2, ladder_chart='')); ends = sw.__dict__.pop('_ends')
    p = plan(name, sw, ends)
    if p.digest()[:12] != digest or (c.width, c.heads) != (p.D, p.D // 16):
        raise ValueError(f'ladder layout drift: {name} {p.digest()[:12]} D{p.D} vs {digest} D{c.width}')
    e = model.ends; keep = sorted(p.src, key=I.ORDER.index)
    e.embed = RungEmbed({**{f: ends[f].embed for f in keep}, 'scope': I.ScopeChips(c.vocab_size)}, p.src, p.D, p.chart)
    e.pos = RungPosition({**{f: ends[f].pos for f in keep}, 'scope': I.ScopePosition(1 + c.pos_max_index)}, p.src, p.D, p.chart)
    e.norm = RungNorm({f: ends[f].norm for f in I.ORDER}, p.gamma, slice(p.lanes, p.lanes + len(I.ORDER)))
    e.readout = I.UnionReadout({f: ends[f].readout for f in I.ORDER})
    model.blocks = nn.ModuleList([Rung(sw, p)]); model.ladder_plan = p
    return model


def build(parent_config, name, charts=I.DEFAULT):
    """Fresh rung LFC from code (the parent supplies vocabulary/clock fields only)."""
    from lfc.model import LFC
    D2, H2 = I.geometry(charts)
    c2 = replace(parent_config, width=D2, heads=H2, reader_chart='', reader_bound=False, cd_chart='',
                 switch_chart=I.spec(charts), wire_rail=False, port_skip=False, mask_skip=0, packet_rail=False)
    sw = I.Switch(c2); ends = sw.__dict__.pop('_ends'); p = plan(name, sw, ends)
    c = replace(c2, width=p.D, heads=p.D // 16, ladder_chart=f'{VERSION}:{name}:{p.digest()[:12]}')
    return LFC(c).eval().requires_grad_(False)
