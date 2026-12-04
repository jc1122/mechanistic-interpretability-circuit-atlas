"""D=256 logical coordinates and a spec-to-weights compiler for ONE shared stage-1 block.

LayerNorm trick as in lfc.handbuilt.common, at width 256: every residual vector lies in the 254-dim
subspace orthogonal to the all-ones vector and to physical dim 255 (CONST); every LayerNorm has weight 1
(0 on CONST) and bias e_CONST, so LN(x) = 16 M u/|u| + e_CONST. A clean slot x = E[t] + P[row] with
unit, orthogonal E and P has LN coefficient SC = 16/sqrt(2) on each of them.

Heads are written as specs: per-token and per-position-row query/key/value contributions in the
16-dim head space (before RoPE). solve() turns them into weights by least squares over the token and
position feature dims and reports the worst residual (it must be ~0: a spec must be linear in the
features). Queries, keys and values see only x = E + P; the MLP also sees what attention wrote; the
readout sees everything.
"""
import contextlib
import io
import math
from pathlib import Path

import numpy as np
import torch

from .. import common as C
from ... import checkpoint as ck, gate as G, model as lfc_model, vocab as V

WIDTH, HEADS, HEAD = 256, 16, 16
LOGICAL, CONST = 254, 255
SEG = 257
THETA = C.THETA
SC = 16 / math.sqrt(2)
OUT = Path('/tmp/lfc_handbuilt_v2')  # safetensors only; never committed
BARS = 'runs/analysis/reads/aem_rllm_20261122/lfc_g1_bars_v3.json'


def basis(width=WIDTH):
    """Orthonormal Helmert columns, excluding the last (LayerNorm constant) coordinate."""
    M = np.zeros((width, width - 2))
    for k in range(1, width - 1):
        M[:k, k - 1] = 1.0
        M[k, k - 1] = -k
        M[:, k - 1] /= math.sqrt(k * (k + 1))
    return M


class Layout:
    """Named logical residual features, grouped: 'tok' (embeddings), 'pos' (position rows), 'wr' (written)."""
    def __init__(self):
        self.size, self.names, self.group = 0, {}, {}

    def vec(self, name, n, group):
        if self.size + n > LOGICAL:
            raise ValueError(f'logical residual budget exceeded at {name}: {self.size}+{n} > {LOGICAL}')
        self.names[name] = (self.size, n)
        self.group[name] = group
        self.size += n
        return np.arange(self.size - n, self.size)

    def dim(self, name, group):
        return int(self.vec(name, 1, group)[0])

    def used(self):
        out = {}
        for name, (_, n) in self.names.items():
            out[self.group[name]] = out.get(self.group[name], 0) + n
        return out


def rel_query(delta, amp, weights=(3, 2, 1, 1, 1)):
    """RoPE score sum_f w_f cos(theta_f (D - delta)) * amp against a constant key 1 on pairs 0..4."""
    return amp * C.rel_query(delta, weights)


def rotate(v, angles):
    """Rotate pair f of a 16-vector by angles[f] (the RoPE convention: dims f and f + 8)."""
    out = v.copy()
    for f, a in enumerate(angles):
        if a:
            c, s = math.cos(a), math.sin(a)
            out[f], out[f + 8] = c * v[f] - s * v[f + 8], s * v[f] + c * v[f + 8]
    return out


class Head:
    """Spec of one attention head: dicts token-id -> 16-vector and position-row -> 16-vector."""
    def __init__(self, name):
        self.name = name
        self.q_tok, self.q_row, self.k_tok, self.k_row = {}, {}, {}, {}
        self.qc, self.kc = np.zeros(HEAD), np.zeros(HEAD)
        self.v_tok, self.v_row, self.out = {}, {}, []  # value channel ch: token -> scalar; out[ch] = vector

    def add(self, table, key, vec):
        table[key] = table.get(key, np.zeros(HEAD)) + vec

    def channel(self, out):
        if len(self.out) == HEAD:
            raise ValueError(f'{self.name}: out of value channels')
        self.out.append(np.asarray(out, float))
        return len(self.out) - 1

    def value(self, ch, tokens, weight=1.):
        for t in tokens:
            self.v_tok.setdefault(t, np.zeros(HEAD))[ch] += weight


def _solve(rows, specs, X, label):
    """W (16 x LOGICAL) with W @ (SC X[r]) ~= specs[r] for every r in rows (specs default 0)."""
    A = (math.sqrt(X.shape[1] + 2) / math.sqrt(2)) * X[rows]
    B = np.stack([specs.get(r, np.zeros(HEAD)) for r in rows])
    W, *_ = np.linalg.lstsq(A, B, rcond=None)
    err = float(np.abs(A @ W - B).max()) if len(rows) else 0.
    return W.T, err


class Net:
    """Logical weights of one shared block plus the ends (bank_size 1)."""
    def __init__(self, mult=1, depth=16, width=WIDTH):
        if width % HEAD:
            raise ValueError('expected 16-wide heads')
        LOGICAL, HEADS, WIDTH = width - 2, width // HEAD, width
        self.width = width
        n, self.mult, self.depth = V.size(), mult, depth
        self.E, self.P = np.zeros((n, LOGICAL)), np.zeros((4 * SEG, LOGICAL))
        self.R, self.Rb = np.zeros((n, LOGICAL)), np.zeros(n)
        self.Q, self.K, self.Vv = (np.zeros((HEADS, HEAD, LOGICAL)) for _ in range(3))
        self.Qc, self.Kc, self.Vc = (np.zeros((HEADS, HEAD)) for _ in range(3))
        self.O = np.zeros((LOGICAL, HEADS, HEAD))
        U = mult * WIDTH
        self.W1, self.W1c, self.b1 = np.zeros((U, LOGICAL)), np.zeros(U), np.zeros(U)
        self.W2, self.b2 = np.zeros((LOGICAL, U)), np.zeros(LOGICAL)
        self.units, self.heads, self.errors, self.unit_owner = 0, [], {}, []

    def unit(self, owner='?'):
        if self.units == self.W1.shape[0]:
            raise ValueError('out of MLP units')
        self.units += 1
        self.unit_owner.append(owner)
        return self.units - 1

    @staticmethod
    def row(kind, index):
        return kind * SEG + min(index, SEG - 1)

    def write_head(self, spec):
        """Solve a Head spec into the next free head slot (call after E and P are final)."""
        h = len(self.heads)
        if h == self.width // HEAD:
            raise ValueError('out of heads')
        toks, rows = np.arange(self.E.shape[0]), np.arange(self.P.shape[0])
        errs = {}
        for side, (tt, tr, c) in {'q': (spec.q_tok, spec.q_row, spec.qc), 'k': (spec.k_tok, spec.k_row, spec.kc)}.items():
            We, errs[side + '_tok'] = _solve(toks, tt, self.E, spec.name)
            Wp, errs[side + '_row'] = _solve(rows, tr, self.P, spec.name)
            W = We + Wp
            (self.Q if side == 'q' else self.K)[h] = W
            (self.Qc if side == 'q' else self.Kc)[h] = c
        vt = {t: v for t, v in spec.v_tok.items()}
        vr = {r: v for r, v in spec.v_row.items()}
        We, errs['v_tok'] = _solve(toks, vt, self.E, spec.name)
        Wp, errs['v_row'] = _solve(rows, vr, self.P, spec.name)
        self.Vv[h] = We + Wp
        for ch, out in enumerate(spec.out):
            self.O[:, h, ch] = out
        self.heads.append(spec.name)
        self.errors[spec.name] = {k: round(v, 6) for k, v in errs.items()}
        return h

    def config(self):
        return lfc_model.Config(mode='language', vocab_size=V.size(), vocab_sha256=ck.vocab_digest(V.VOCAB),
                                pad=V.PAD, mask=V.MASK, width=self.width, heads=self.width // HEAD, depth=self.depth, bank_size=1,
                                mlp_mult=self.mult, rope='on', pos_max_index=SEG - 1)

    def build(self, cls=lfc_model.LFC, *, basis_override=None):
        m = cls(self.config())
        WIDTH, LOGICAL, CONST = self.width, self.width - 2, self.width - 1
        M = basis(WIDTH) if basis_override is None else basis_override
        e = np.zeros(WIDTH)
        e[CONST] = 1.

        def lin(W, Wc):
            return W @ M.T + np.outer(Wc, e)

        def t(a):
            return torch.tensor(a, dtype=torch.float32)
        blk = m.blocks[0]
        w = np.ones(WIDTH)
        w[CONST] = 0.
        with torch.no_grad():
            m.ends.embed.weight.copy_(t(self.E @ M.T))
            m.ends.pos.weight.copy_(t(self.P @ M.T))
            m.ends.readout.weight.copy_(t(lin(self.R, self.Rb)))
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


def save(model, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{name}.safetensors'
    ck.save(path, model)
    return path


def g1_args(argv):
    """Parse exactly like `python -m lfc.gate` without evaluating (so an in-memory model can be scored)."""
    seen = {}
    orig = G.evaluate
    G.evaluate = lambda a: seen.setdefault('a', a) and {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            G.main(argv)
    finally:
        G.evaluate = orig
    return seen['a']


def gate(model, tasks, *, rows, batch=32, seed=1, extra=(), bars=BARS, repo=None):
    """The real G1 skill panel (lfc.gate.g1_skills) on an in-memory model (bars resolved from the repo root)."""
    if repo is None:
        repo = next(p for p in Path(__file__).resolve().parents if (p / bars).exists())
    bars_path = str(Path(repo) / bars)
    argv = ['--checkpoint', 'handbuilt-single', '--g1-skills', '--tasks', ','.join(tasks), '--rows-per-bin',
            str(rows), '--batch-size', str(batch), '--max-len', '256', '--seed', str(seed), '--g1-bars', bars_path,
            *extra]
    return G.g1_skills(model, g1_args(argv))
