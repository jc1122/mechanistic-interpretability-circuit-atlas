"""Write weights into the exact stage-1 LFC in logical coordinates, then score them through lfc.gate.

The architecture is unchanged: model.Config(mode='language', bank 1, width 64, 4 heads x 16, MLP x1,
depth 16, RoPE on, pos_max_index 256, vocab 466). The weights are saved with checkpoint.save and
loaded by the real gate like any other export.

LayerNorm. Every residual vector x = M @ u lies in the 62-dim subspace orthogonal both to the
all-ones vector and to physical dim 63. Every LayerNorm has weight 1 (0 on dim 63) and bias e63,
so LN(x) = 8 * M @ (u / |u|) + e63. Each linear map is written on u, plus a constant column on dim
63 (keys, sinks and readout biases).
"""
import contextlib
import io
import itertools
import math
from pathlib import Path

import numpy as np
import torch

from .. import checkpoint as ck, model as lfc_model, vocab as V

WIDTH, HEADS, HEAD = 64, 4, 16
LOGICAL = 62
CONST = 63
SEG = 257  # pos_max_index + 1 rows per canvas kind
THETA = 10000.0 ** (-np.arange(8) / 8)  # RoPE pair f couples head dims (f, f + 8)
OUT = Path('/tmp/lfc_handbuilt')  # small safetensors only; never committed


def config(depth=16):
    return lfc_model.Config(mode='language', vocab_size=V.size(), vocab_sha256=ck.vocab_digest(V.VOCAB),
                            pad=V.PAD, mask=V.MASK, width=WIDTH, heads=HEADS, depth=depth, bank_size=1,
                            mlp_mult=1, rope='on', pos_max_index=SEG - 1)


def basis():
    """Orthonormal 64 x 62 basis of {x: x[63] = 0, sum(x) = 0}: Helmert columns on dims 0..62."""
    M = np.zeros((WIDTH, LOGICAL))
    for k in range(1, LOGICAL + 1):
        M[:k, k-1] = 1.0
        M[k, k-1] = -k
        M[:, k-1] /= math.sqrt(k * (k + 1))
    return M


class Layout:
    """Named logical residual features. dim() is one feature; vec() is a block."""
    def __init__(self):
        self.size, self.names = 0, {}

    def vec(self, name, n):
        if self.size + n > LOGICAL:
            raise ValueError(f'logical residual budget exceeded at {name}: {self.size}+{n} > {LOGICAL}')
        self.names[name] = (self.size, n)
        self.size += n
        return np.arange(self.size - n, self.size)

    def dim(self, name):
        return int(self.vec(name, 1)[0])


class Net:
    """Logical weights of one shared block plus the ends."""
    def __init__(self, depth=16):
        self.depth, self.M = depth, basis()
        n = V.size()
        self.E = np.zeros((n, LOGICAL))
        self.P = np.zeros((4 * SEG, LOGICAL))
        self.Q, self.K, self.Vv = (np.zeros((HEADS, HEAD, LOGICAL)) for _ in range(3))
        self.Qc, self.Kc, self.Vc = (np.zeros((HEADS, HEAD)) for _ in range(3))
        self.O = np.zeros((LOGICAL, HEADS, HEAD))
        self.R, self.Rb = np.zeros((n, LOGICAL)), np.zeros(n)
        self.W1, self.W1c, self.b1 = np.zeros((WIDTH, LOGICAL)), np.zeros(WIDTH), np.zeros(WIDTH)
        self.W2, self.b2 = np.zeros((LOGICAL, WIDTH)), np.zeros(LOGICAL)

    @staticmethod
    def pos(kind, offset):
        return kind * SEG + min(offset, SEG - 1)

    def build(self):
        m = lfc_model.LFC(config(self.depth))
        M = self.M
        e = np.zeros(WIDTH)
        e[CONST] = 1.

        def lin(W, Wc):
            return W @ M.T + np.outer(Wc, e)

        def t(a):
            return torch.tensor(a, dtype=torch.float32)

        blk = m.blocks[0]
        with torch.no_grad():
            m.ends.embed.weight.copy_(t(self.E @ M.T))
            m.ends.pos.weight.copy_(t(self.P @ M.T))
            m.ends.readout.weight.copy_(t(lin(self.R, self.Rb)))
            w = np.ones(WIDTH)
            w[CONST] = 0.
            for norm in (m.ends.norm, blk.attn_norm, blk.mlp_norm):
                norm.weight.copy_(t(w))
                norm.bias.copy_(t(e))
            blk.q.weight.copy_(t(lin(self.Q.reshape(-1, LOGICAL), self.Qc.reshape(-1))))
            blk.kv.weight.copy_(t(np.concatenate([lin(self.K.reshape(-1, LOGICAL), self.Kc.reshape(-1)),
                                                  lin(self.Vv.reshape(-1, LOGICAL), self.Vc.reshape(-1))])))
            blk.out.weight.copy_(t(M @ self.O.reshape(LOGICAL, -1)))
            blk.mlp[0].weight.copy_(t(lin(self.W1, self.W1c)))
            blk.mlp[0].bias.copy_(t(self.b1))
            blk.mlp[2].weight.copy_(t(M @ self.W2))
            blk.mlp[2].bias.copy_(t(M @ self.b2))
        return m.eval()


def rel_query(delta, weights, pairs=range(5)):
    """Query whose RoPE score against key 1 (real part of each pair) is sum_f w_f cos(theta_f (D - delta)).

    D = query column - key column, so the peak is at the key `delta` columns before the query.
    """
    q = np.zeros(HEAD)
    for f, w in zip(pairs, weights, strict=True):
        q[f] = w * math.cos(THETA[f] * delta)
        q[f + 8] = -w * math.sin(THETA[f] * delta)
    return q


def _parity(p):
    return sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p))) % 2


def cell600():
    """120 vertices of the 600-cell (unit quaternions). The 24-cell's 24 vertices come first.

    Max inner product: 0.5 within the first 24, (1+sqrt5)/4 = 0.809 over all 120.
    """
    phi = (1 + 5 ** .5) / 2
    pts = []
    for i in range(4):
        for s in (1., -1.):
            v = [0.] * 4
            v[i] = s
            pts.append(v)
    pts += [list(s) for s in itertools.product((.5, -.5), repeat=4)]
    base = (phi / 2, .5, 1 / (2 * phi))
    for p in itertools.permutations(range(4)):
        if _parity(p):
            continue
        for signs in itertools.product((1., -1.), repeat=3):
            vals = [b * s for b, s in zip(base, signs)] + [0.]
            v = [0.] * 4
            for src, dst in enumerate(p):
                v[dst] = vals[src]
            pts.append(v)
    pts = np.array(pts)
    assert len(pts) == 120 and np.allclose(np.linalg.norm(pts, axis=1), 1)
    g = pts @ pts.T - 2 * np.eye(120)
    assert g.max() < 0.81 and len(np.unique(np.round(pts, 9), axis=0)) == 120
    return pts


def code4(n, *, no_antipodes=False):
    """n unit vectors in R^4: 24-cell first (coherence 0.5), then the rest of the 600-cell (0.809)."""
    pts = cell600()
    if no_antipodes:
        keep = []
        for v in pts:
            if not any(np.allclose(v, -u) for u in keep):
                keep.append(v)
        pts = np.array(keep)
    if n > len(pts):
        raise ValueError(f'no {n}-point code in R^4 here')
    return pts[:n]


def save(model, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{name}.safetensors'
    ck.save(path, model)
    return path


def gate(path, tasks, *, rows, batch=64, seed=1):
    """Real G1 skill panel (lfc.gate --g1-skills, report only) on a saved export."""
    from .. import gate as G
    argv = ['--checkpoint', str(path), '--g1-skills', '--tasks', ','.join(tasks), '--rows-per-bin', str(rows),
            '--batch-size', str(batch), '--max-len', '256', '--seed', str(seed)]
    with contextlib.redirect_stdout(io.StringIO()):
        return G.main(argv)


def summary(report):
    """task -> {bin: (last-pass exact, first pass with exact >= that value)}; chase also by hop."""
    out = {}
    for task, s in report['tasks'].items():
        rows = {}
        for key in ('by_bin', 'by_hop'):
            for name, curve in s.get(key, {}).items():
                by_pass = curve['exact_by_pass']
                first = next((i + 1 for i, v in enumerate(by_pass) if v >= by_pass[-1]), None)
                rows[('hop ' if key == 'by_hop' else '') + name] = (round(curve['exact'], 4), first)
        out[task] = rows
    return out


@torch.inference_mode()
def trace_tokens(model, batch, passes=None):
    """Per-pass argmax at writable slots, for debugging: [passes, rows, slots]."""
    from ..trainer import tensors
    tokens, kind, target = tensors(batch, model.config, 'cpu')
    trace = model(tokens, kind, passes=passes or model.config.depth, epsilon=0., eta=0., temperature=1.)
    w = kind[0] >= 2
    return torch.stack([s.logp.argmax(-1)[:, w] for s in trace]).numpy(), target[:, w].numpy()
