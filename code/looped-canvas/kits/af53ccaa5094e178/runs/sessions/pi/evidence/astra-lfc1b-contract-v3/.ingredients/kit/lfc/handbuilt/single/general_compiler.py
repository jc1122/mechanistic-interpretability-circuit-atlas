"""Linear forms -> stock block weights. A form names functions of token, segment row and head values.

This is a build-time assembler, not a forward implementation. Share linearly dependent reads (e.g.
all digit indicators already live in the ISA ends). QR extends each ISA coordinate group only for
new functions, in circuit order. Fixed prompt position features may share the ISA write ports:
fixed rows are only keys/values, never updated. After the MLP an output code may also reuse a
port, provided a GELU erases the old attention value. Neither alias writes a token from Python.
Two filler coordinates give every token/position the same extra norm (including BOS/GET).
The single-block ISA's thresholds remain in their D256 LayerNorm units when widening the residual.
"""
from collections import Counter, defaultdict
import math

import numpy as np
import torch

from . import block, core, isa_single as S
from ... import vocab as V

NT, NP, NC = V.size(), 4 * core.SEG, 32 * 16
NF = NT + NP + NC
IN_SCALE, WRITE_SCALE, OUT_SCALE, CARRIER = 1., .08, 4000., 32.


def zero():
    return np.zeros(NF)


def token(ids, values=1.):
    x = zero()
    x[np.asarray(list(ids), int)] = values
    return x


def pos(kind, values):
    x = zero()
    x[NT+kind*core.SEG:NT+(kind+1)*core.SEG] = values
    return x


def logit(ids, weights=1.):
    return token(ids, weights)[:NT].copy()


J = np.arange(core.SEG)
# Affine constants supplied by the row (homogeneous through post-attention LN).
ONE = sum(pos(k, 1.) for k in range(4))
ANS, SCR, PROMPT = (pos(k, 1.) for k in (3, 2, 1))
MASK = token([V.MASK])


class Head:
    def __init__(self, c, name):
        self.c, self.name, self.owner = c, name, c.owner
        self.q, self.k = np.zeros((2, 16, NF))
        self.v = []

    def read(self, source):
        i = len(self.v)
        if i >= 16 or self.c.channels >= NC:
            raise ValueError(f'channels exhausted at {self.name}')
        scale = max(1., abs(source[:NT]).max() + abs(source[NT:NT+NP]).max())
        self.v.append(source/scale)
        s = zero()
        s[NT+NP+self.c.channels] = scale
        self.c.port[self, i] = self.c.channels
        self.c.channels += 1
        return s


class Assembly:
    def __init__(self, fixed_profiles=None):
        self.fixed_profiles = fixed_profiles
        self.owner = 'wire'
        self.heads, self.port, self.channels = [], {}, 0
        self.units, self.damp, self.hold = [], [], []
        self.tk = S.Tok()
        self.old = core.Net()
        self.old.E, self.old.P = block.embeddings(self.tk), block.positions()
        self.old.R = S.GAMMA * self.old.E
        self.old.R[:, S.FIX] = 0.  # never a writable ISA/copy target; no 180-way FIX tie
        self.w = S.Writer(self.old)
        S.make_heads(self.w, fixed_profiles)
        block.add_heads(self.w)
        S.make_mlp(self.w)
        block.add_mlp(self.w)

    def head(self, name):
        h = Head(self, name)
        self.heads.append(h)
        return h

    def ramp(self, x, out, sharp=64.):
        self.units.append((self.owner, sharp*x, out/sharp))

    def mux(self, gate, terms, bias=None, bound=2., sharp=64., plateau=False):
        """Affine write iff gate=0; gate<=-1 is off. One shared canceler for signed values."""
        shift = (2*bound+2) * (gate+.5*ONE)
        cancel = np.zeros(NT)
        # Several slot/format decoders share the very same scalar.
        merged = {}
        for x, y in terms:
            key = x.tobytes()
            merged[key] = (x, y + (merged[key][1] if key in merged else 0.))
        for x, y in merged.values():
            self.ramp(x+shift, y, sharp)
            cancel -= y
        if bias is not None:
            if plateau:  # active gate can be >0 (e.g. a two-hot draft); clip bias to one.
                self.ramp(ONE+shift, bias, sharp)
                cancel -= bias
            else:
                cancel += bias/(bound+1)
        if np.any(cancel):
            self.ramp(shift, cancel, sharp)

    def inhibit(self, unit_ids, form):
        self.damp.extend((u, form) for u in unit_ids)

    def compile(self, width=512, mult=1, depth=16, *, port_overlay=False, factor_target=None, status_overlay=False, robust_ports=False):
        if robust_ports and (factor_target is None or not status_overlay):
            raise ValueError('robust ports require the marked rank allocator')
        old, w = self.old, self.w
        start = S.L.size
        n = core.Net(mult, depth, width=width)
        H, U, L = len(old.heads), old.units, core.LOGICAL
        next_h=H; ports={}; names=list(old.heads)
        for s in self.heads:
            if hasattr(s,'over'):
                h,off=s.over
                if not (0<=h<H and 0<=off<=16-len(s.v)): raise ValueError('head overlay overflow')
            else:
                h,off=next_h,0; next_h+=1; names.append(s.name)
            ports[s]=(h,off)
        if next_h > width//16 or U+len(self.units) > width*mult:
            raise ValueError(f'need {next_h} heads and {U+len(self.units)} GELUs at D{width}')
        for dest, src in ((n.E, old.E), (n.P, old.P), (n.R, old.R)):
            dest[:, :L] = src
        for key in ('Q', 'K', 'Vv'):
            getattr(n, key)[:H, :, :L] = getattr(old, key)[:H]
        for key in ('Qc', 'Kc', 'Vc'):
            getattr(n, key)[:H] = getattr(old, key)[:H]
        n.O[:L, :H] = old.O[:, :H]
        n.W1[:U, :L], n.W2[:L, :U] = old.W1[:U], old.W2[:, :U]
        # Destinations of linear forms. Q is specified in score units; SDPA divides by sqrt(16).
        rows = []
        for s,(h,off) in ports.items():
            for k, specs, scale in (('Q', s.q, 4), ('K', s.k, 1), ('Vv', s.v, 1)):
                for i, form in enumerate(specs):
                    if np.any(form):
                        rows.append((s.owner, form, getattr(n, k)[h, i+(off if k=='Vv' else 0)], scale/core.SC))
        for u, f in self.damp:
            rows.append(('wire', f, n.W1[u], 1/core.SC))
        outs = []
        for i, (owner, f, y) in enumerate(self.units, U):
            rows.append((owner, f, n.W1[i], 1/core.SC))
            outs.append((owner, y, i))
        for i,col,v in getattr(self,'legacy_fc1',[]): n.W1[U+i,col]+=v
        for owner, src, logits in self.hold:
            for t in np.flatnonzero(logits):
                rows.append((owner, src, n.R[t], logits[t]))
        order = list(dict.fromkeys(['wire', *(h.owner for h in self.heads), *(u[0] for u in self.units)]))
        rows.sort(key=lambda r: order.index(r[0]))
        usage = defaultdict(Counter)
        usage['ISA'].update(tok=89, pos=37, wr=80, heads=11, units=220, channels=101)
        usage['copy/reverse'].update(tok=2, pos=18, wr=22, heads=1, units=21, channels=22)
        forms = np.stack([r[1] for r in rows])
        if getattr(self,'status_tag',False):
            # Delta of the only reachable kind-0 position (STATUS) versus a
            # padding row. Keep its semantics out of the skinny joint QR frame.
            status_delta=forms[:,NT]-forms[:,NT+1]; forms[:,NT]=forms[:,NT+1]
        for key, sl, end, amplitude in [('tok', slice(0, NT), n.E, IN_SCALE),
                                        ('pos', slice(NT, NT+NP), n.P, IN_SCALE),
                                        ('wr', slice(NT+NP, NT+NP+self.channels), None, WRITE_SCALE)]:
            A = forms[:, sl].copy()
            ids = [i for name, (j, m) in S.L.names.items() if key != 'wr' and S.L.group[name] == key
                   for i in range(j, j+m)]
            if ids:
                B = end[:, ids]
                orig = A @ np.linalg.pinv(B, rcond=.04).T  # never amplify near-collinear legacy position codes
                residual = A - orig @ B.T
            else:
                residual = A
            owners = [r[0] for r in rows]
            if key == 'pos':
                # Fixed prompt rows are NEVER passed to the MLP. Place their auxiliary
                # position codes in the old attention-write coordinates, zero at writable
                # input rows; K/V read them only before attention. This is an exact alias.
                fixed = slice(core.SEG, 2*core.SEG)
                shared = [i for name, (j, m) in S.L.names.items() if S.L.group[name] == 'wr' for i in range(j, j+m)]
                qkv = [i for i, (_, _, d, _) in enumerate(rows) if any(np.shares_memory(d, m) for m in (n.Q, n.K, n.Vv))]
                fixed_basis = _extend(residual[qkv, fixed], A[qkv], [owners[i] for i in qkv], usage, 'prompt_alias')
                shared = shared[:len(fixed_basis)]
                if len(shared) < len(fixed_basis):
                    raise ValueError('out of prompt aliases')
                end[fixed, shared] = amplitude*fixed_basis.T
                fcoef = residual[qkv, fixed] @ fixed_basis.T / amplitude
                for i, v in zip(qkv, fcoef, strict=True):
                    rows[i][2][shared] += rows[i][3]*v
                residual[:, fixed] = 0.
            basis = _extend(residual, A, owners, usage, key)
            ix = slice(start, start+len(basis))
            start = ix.stop
            _fits(start, width, usage)
            coefs = residual @ basis.T / amplitude
            for i, (_, _, dest, scale) in enumerate(rows):
                if ids:
                    dest[ids] += scale*orig[i]
                dest[ix] += scale*coefs[i]
            if end is None:
                for s,(h,off) in ports.items():
                    for i in range(len(s.v)):
                        n.O[ix, h, off+i] = amplitude*basis[:, self.port[s, i]]
            else:
                end[:, ix] = amplitude*basis.T
                # Constant norm of all auxiliary codes: leverage <=1 for orthonormal rows.
                _fits(start+1, width, usage)
                total = (basis*basis).sum(0)
                if key == 'pos':
                    total[fixed] += (fixed_basis*fixed_basis).sum(0)
                carrier = CARRIER if key == 'pos' else 0.
                end[:, start] = np.sqrt(carrier**2 + amplitude**2*(1-total).clip(0, 1))
                start += 1
                usage['wire'][key] += 1
                if key=='pos' and getattr(self,'status_tag',False):
                    # Spend some of the UNUSED position norm on a real role
                    # contrast. The filler is unread. Preserve the STATUS norm.
                    amp=24.;end[0,start-1]=math.sqrt(end[0,start-1]**2-amp**2)
                    _fits(start+1,width,usage);end[0,start]=amp
                    for delta,(_,_,dest,scale) in zip(status_delta,rows,strict=True):dest[start]+=scale*delta/amp
                    start+=1;usage['wire'][key]+=1
        # Decode an MLP write in the same coordinates used to encode the attention ports.
        # Clean embedding/position directions must NOT be visible to the bypass. Prefer fresh
        # dims, then ports (zero on bypass), then the original ISA ports. The MLP erases the
        # small analogue attention residual in the reused direction before writing logits.
        # The carrier keeps post-attention LN within O(||attention||² / CARRIER²) of input LN.
        if factor_target is not None:
            if port_overlay: raise ValueError('choose one register allocation method')
            from .compact_rank import realize
            if getattr(self,'hist_units',False):
                # Express pooled counts in 1/64 rather than 1/16384 units.
                h=names.index('letter/digit cumulative histogram'); scale=256.
                n.Vv[h]*=scale; n.Vc[h]*=scale; n.O[:,h]/=scale
            units=U+len(outs)
            outs.extend(('ISA digit',y,u) for u,y in getattr(self,'digit_writes',[]))
            n,geo,layout=realize(n,factor_target,next_h,units,U,outs,out_scale=OUT_SCALE,port_basis=port_basis,
                                 status_overlay=status_overlay,robust_ports=robust_ports,retire=getattr(self,'retire',False),wide_wire=getattr(self,'wide_wire',False))
            m=n.build(basis_override=geo)
            if robust_ports and not getattr(self,'retire',False):
                # Match the old norm in units of the enlarged late code. Only
                # the slow part needs a nominal norm; the fast norm is measured
                # by the real LN, including large and two-hot MLP writes.
                r=layout['late_gain']; nominal_sq=2*(1+IN_SCALE**2)+CARRIER**2
                anchor=math.sqrt((r*r-1)*nominal_sq/2)
                with torch.no_grad():
                    m.blocks[0].mlp[2].bias[-2:]+=torch.tensor([anchor,-anchor])
                    m.ends.norm.weight.mul_(r)
                layout.update(coda_anchor=anchor)
            with torch.no_grad():
                for norm in (m.ends.norm,m.blocks[0].attn_norm,m.blocks[0].mlp_norm):
                    norm.weight.mul_(math.sqrt((256/factor_target)*(1+IN_SCALE**2+CARRIER**2/2)))
            m.usage=dict(dims=layout['logical'],heads=names,units=layout['gelus'],port_layout=layout)
            return m,self.tk
        Y = np.stack([y for _, y, _ in outs])
        basis = _extend(Y, Y, [r[0] for r in outs], usage, 'out')
        cap = width-2-int(port_overlay)
        if start > cap: raise ValueError(f'input/port rank needs {start}, available {cap}')
        fresh = list(range(start, min(start+len(basis), cap)))
        start += len(fresh)
        wr_new = list(range(ix.start, ix.stop))
        all_old_wr = [i for name,(j,k) in S.L.names.items() if S.L.group[name]=='wr' for i in range(j,j+k)]
        used = [*fresh, *wr_new, *(all_old_wr if port_overlay else shared)][:len(basis)]
        if len(used) < len(basis):
            raise ValueError(f'not enough readout coordinates for rank {len(basis)}')
        n.R[:, used] += OUT_SCALE*basis.T
        n.W2[used, U:U+len(outs)] += basis @ Y.T / OUT_SCALE
        extra = used[len(fresh):]
        num_alias = len(extra)
        geometry = None
        if port_overlay:
            # Schedule the same physical register for an attention port (tiny, read
            # by fc1) and a later logit write (normal scale, read by unembedding).
            # Feedback reanchors E[token]+P; no hidden residual crosses a pass.
            # Fixed rows can still use the ports for K/V. They NEVER run the MLP.
            # Split the orthogonal basis to avoid subtracting the large carrier
            # from a tiny port value in physical fp32. No changes to inference.
            lanes = np.asarray([*wr_new,*all_old_wr])
            if n.E[:,lanes].any() or n.P[2*core.SEG:,lanes].any():
                raise ValueError('input overlaps a port at a writable row')
            scale = 2.**-17
            n.O[lanes] *= scale
            n.W1[:,lanes] /= scale
            extra = []                # no erase neurons
            geometry = port_basis(width,lanes)
        if U+len(outs)+len(extra) > width*mult:
            raise ValueError(f'D{width}: {U+len(outs)} transition + {len(extra)} erase GELUs (output rank {len(basis)}); use mult=2')
        for u, d in enumerate(extra, U+len(outs)):
            n.W1[u, d], n.b1[u] = -64/core.SC, 128.
            n.W2[d, u], n.b2[d] = 1/64, -2.
        usage['readout pack'].update(units=len(extra), out_alias=num_alias)
        for h in self.heads:
            usage[h.owner].update(heads=int(not hasattr(h,'over')), channels=len(h.v))
        for owner, _, _ in outs:
            usage[owner]['units'] += 1
        m = n.build(basis_override=geometry)
        with torch.no_grad():
            for norm in (m.ends.norm, m.blocks[0].attn_norm, m.blocks[0].mlp_norm):
                norm.weight.mul_(math.sqrt((256/width)*(1+IN_SCALE**2 + CARRIER**2/2)))
        m.train_streams = [dict(isa=dict(length=16, registers=6, min_steps=1, max_steps=16, isa_ops='v2'), isa_settle=192)]
        channels={old.heads[h]:c for h,c in w.chans.items()}
        for s,(h,off) in ports.items(): channels[names[h]]=max(channels.get(names[h],0),off+len(s.v))
        m.usage = dict(by_circuit={k: dict(v) for k, v in usage.items()}, heads=names,
                       channels=channels,
                       dims=start, units=U+len(outs)+len(extra), output_rank=len(basis), fit_margins=(S.profiles() if self.fixed_profiles is None else self.fixed_profiles)['margins'])
        return m, self.tk


def port_basis(width,ports):
    """Two disjoint mean-zero subspaces. Last physical row is the LN constant;
    last logical column is unused. Within-group products are exact isometries.
    """
    mat = np.zeros((width,width-2))
    fast = sorted(set(map(int,ports)))
    slow = sorted(set(range(width-3))-set(fast))
    if max(fast)>=width-3 or len(fast)+len(slow)!=width-3: raise ValueError('bad groups')
    row=0
    for ids in (slow,fast):
        mat[row:row+len(ids)+1,ids] = core.basis(len(ids)+2)[:-1]
        row += len(ids)+1
    return mat


def _fits(n, width, usage):
    if n > width-2:
        raise ValueError(f'{n} > {width-2} residual features ({dict(usage)})')


def _extend(A, full, owners, usage, key):
    """Rank-revealing Gram-Schmidt, grouped by the first user of each direction (no data fit)."""
    basis = np.empty((min(A.shape), A.shape[1]))
    k = 0
    for a, raw, owner in zip(A, full, owners, strict=True):
        norm = np.linalg.norm(raw)
        if not norm:
            continue
        v = a.copy() / norm
        for _ in range(2):  # reorthogonalize
            v -= (basis[:k] @ v) @ basis[:k]
        size = np.linalg.norm(v)
        if size > 1e-9:
            basis[k] = v/size
            k += 1
            usage[owner][key] += 1
    return basis[:k]
