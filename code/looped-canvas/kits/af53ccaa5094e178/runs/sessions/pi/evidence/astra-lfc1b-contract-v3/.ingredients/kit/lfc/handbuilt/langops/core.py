"""Compile named linear forms into a stock D64 LFC. No patched forward or position table.

The fixed sinusoid lives on *all* 64 coordinates. Read addresses on a dedicated subset. Put the
semantic registers on low-variation directions of the remaining coordinates (computed on the
public position formula alone). All forms are mean-free, hence survive LayerNorm. A common large
carrier fixes the LN scale; reading the carrier also supplies the affine constant 1. Nothing here
uses a prompt, labels, bin, or pass number to initialize a model or select its weights.
"""
import math

import numpy as np
import torch

from ... import checkpoint, model, vocab as V
from ..common import rel_query

D, H, DH = 64, 4, 16
A = 2048.  # carrier norm. Word index <= 68 and live semantic registers have norm << A.
# Formula pairs used for smooth position projections; the last two sine coordinates give a
# near-zero reference for the mean-free read. Position reads never mix in the large carrier.
PC = [0, 1, 4, 5, 20, 21, 24, 25, 28, 29, 32, 33, 36, 37, 60, 62]
AC = [58, 59]
SPAN = 70  # covers all prompt and answer segment indices, not a per-bin codebook


def helmert(n):
    """Columns span the mean-zero hyperplane."""
    m = np.zeros((n, n - 1))
    for i in range(1, n):
        m[:i, i-1], m[i, i-1] = 1, -i
        m[:, i-1] /= math.sqrt(i * (i+1))
    return m


class Head:
    def __init__(self, c, name):
        self.name, self.one = name, c.one
        self.q, self.k, self.v = (np.zeros((DH, D)) for _ in range(3))
        self.out = np.zeros((D, DH))
        self.channels = 0

    def send(self, value, dest):
        """Read a scalar linear form on the source row; write it along dest on the query row."""
        i = self.channels
        if i >= DH:
            raise ValueError(f'{self.name}: more than {DH} value channels')
        self.v[i], self.out[:, i] = value, dest
        self.channels += 1

    def relative(self, delta, extra=None):
        """RoPE addressing: peak delta(+ a 0/1 form) columns behind the query."""
        weights = (3, 2, 1, 1, 1)
        q = rel_query(delta, weights)
        self.q += 50 * np.outer(q, self.one)
        if extra is not None:
            self.q += 50 * np.outer(rel_query(delta+1, weights)-q, extra)
        self.k[:5] = self.one


class Circuit:
    def __init__(self):
        cfg = model.Config(mode='language', vocab_size=V.size(), vocab_sha256=checkpoint.vocab_digest(V.VOCAB),
                           pad=V.PAD, mask=V.MASK, width=D, heads=H, depth=16, bank_size=1, mlp_mult=1,
                           rope='on', positions='formula', pos_max_index=256)
        self.model = model.LFC(cfg)
        pos = self.model.ends.pos.code.detach().cpu().double().numpy()
        self.orig = pos[0].copy()
        self.pos = pos[:SPAN+1] - self.orig
        pool = sorted(set(range(D)) - set(PC + AC))
        basis = helmert(len(pool))
        _, s, vt = np.linalg.svd(self.pos[:, pool] @ basis, full_matrices=False)
        self.axes = np.zeros((sum(s < 1e-5), D))
        self.axes[:, pool] = vt[s < 1e-5][::-1] @ basis.T
        self.carrier = np.zeros(D)
        self.carrier[AC] = np.array([1., -1.]) * (A / math.sqrt(2))
        self.one = self.carrier / A**2
        self.E = np.broadcast_to(self.carrier, (V.size(), D)).copy()
        self.kind = np.broadcast_to(-self.orig, (4, D)).copy()
        self.R = np.zeros((V.size(), D))
        self.heads, self.units, self.features, self.projections = [], [], [], {}
        self.errors = {}

    def dim(self, name):
        if name in self.features or len(self.features) >= len(self.axes):
            raise ValueError(f'cannot allocate {name} after {len(self.features)} features')
        axis = self.axes[len(self.features)]
        self.features.append(name)
        return axis

    def dims(self, name, n):
        return np.stack([self.dim(f'{name}{i}') for i in range(n)])

    def position(self, name, fn, tol=0.005):
        """Fixed linear read of a smooth address function on the sinusoid; no learned kind/index rows."""
        if name not in self.projections:
            y = fn(np.arange(SPAN+1, dtype=float))
            basis = helmert(len(PC))
            w, *_ = np.linalg.lstsq(self.pos[:, PC] @ basis, y-y[0], rcond=1e-6)
            v = np.zeros(D)
            v[PC] = basis @ w
            v += y[0] * self.one
            err = float(abs(self.pos @ v + y[0] - y).max())
            if err > tol:
                raise ValueError(f'formula projection {name}: max error {err} > {tol}')
            self.errors[name], self.projections[name] = err, v
        return self.projections[name]

    @property
    def index(self):
        return self.position('p', lambda p: p)

    def head(self, name):
        if len(self.heads) >= H:
            raise ValueError('out of heads')
        h = Head(self, name)
        self.heads.append(h)
        return h

    def address(self, name, target, center):
        """Score 2*(target-center)*(p-center) - (p-center)^2 on prompt keys. The two slowest
        RoPE cosines vary slightly across the canvas; dominant key remains the nearest integer.
        kind offset excludes writable keys. SDPA, not a hard gather, does the selection.
        """
        answer = self.dim('answer kind')
        self.kind[3] += answer
        h = self.head(name)
        h.q[7], h.k[7] = 2*96*(target-center*self.one), self.index-center*self.one
        h.q[6] = -96*self.one
        h.k[6] = self.position('centered square', lambda p: (p-center)**2, tol=.02) + 8192*answer
        return h

    def relu(self, form, dest, sharpness=64.):
        # Stock GELU at high gain. In particular max(x,y) = x + ReLU(y-x).
        if len(self.units) >= D:
            raise ValueError('out of MLP units')
        self.units.append((sharpness * form, dest / sharpness))

    def build(self, gain=48.):
        """Return an ordinary LFC. Every trainable weight is assigned; pos.code is NEVER changed."""
        m, blk = self.model, self.model.blocks[0]

        def put(dst, src):
            dst.copy_(torch.as_tensor(src, dtype=dst.dtype))

        with torch.no_grad():
            for w in m.parameters():
                w.zero_()
            for norm in (m.ends.norm, blk.attn_norm, blk.mlp_norm):
                norm.weight.fill_(A / math.sqrt(D))
            put(m.ends.embed.weight, self.E)
            put(m.ends.pos.kind.weight, self.kind)
            put(m.ends.readout.weight, gain*self.R)
            for i, h in enumerate(self.heads):
                sl = slice(i*DH, (i+1)*DH)
                put(blk.q.weight[sl], math.sqrt(DH)*h.q)  # cancel SDPA score scaling
                put(blk.kv.weight[:D][sl], h.k)
                put(blk.kv.weight[D:][sl], h.v)
                put(blk.out.weight[:, sl], h.out)
            for i, (src, dest) in enumerate(self.units):
                put(blk.mlp[0].weight[i], src)
                put(blk.mlp[2].weight[:, i], dest)
        # Logical dimensions, not a claim that the dense formula buffer has this rank.
        m.usage = dict(width=D, heads={h.name: h.channels for h in self.heads}, mlp=len(self.units),
                       residual=1+len(self.features)+len(self.projections), carrier=1, features=self.features,
                       position_projections=self.errors)
        return m.eval()
