"""Pointer chase (one-digit bins m7/k4, m8/k4, m10/k5, m10/k6) by one looped block: 2 + 2h passes.

Canvas (one digit per field): BOS, m records (key at col 1+2r, next at 2+2r), GET (col 2m+1),
4 questions (start at 2m+2+2q, hops at 2m+3+2q), EQ | k-1 scratch | 4 answer slots (slot s =
question s). Every hop is two dependent lookups: find the key field of x, then read the next field.
A fixed column sees only its own token and position, so no single attention can do both. The
answer of an h-hop question therefore needs >= 1 + 2h passes, and this build uses 2 + 2h.

  pass 1   MASK -> S(m, s). Head 2 finds GET by content. Its value is GET's absolute index code
           (P[1, c]), which gives m. The readout adds the slot index from P[3, s].
  pass 2   S -> A(x, r, m). Heads 0 and 1 read the start node x and the hop count r at absolute
           columns c_GET+1+2s and c_GET+2+2s. The index codes sit in RoPE pairs 4-7; the S token
           holds the target code pre-rotated to its nominal column, so only theta_f (k - k0)
           remains.
  odd      A -> B(c, r, m). Head 2 looks for the key field of x: a content match (pairs 6-7), plus
           parity (pair 5: odd columns), plus a table-region bump around column m (pair 4), which
           keeps out a hop-count field that holds digit x. Its value is the field's index code.
           Parity is strong (400) because only prompt columns carry it. A finished answer slot
           whose digit is x shows a content key 2x louder (state norm sqrt2 N vs sqrt8 N), and at
           parity 60 it won the search often enough that only 25-37% of rows were exact.
  even     B -> A(y, r-1, m), or the digit y when r = 1. Head 0 reads column c+1 by absolute address.
  then     the digit state holds: every head sinks into BOS.

Scratch slots stay MASK (zero embedding). The two-digit bins (m21/k7, m21/k8) need two-column
ANDs for every key and are not built here. By the bound above, m21/k8 needs >= 17 passes, more
than the 16-pass gate.
"""
import argparse
import json
import math

import numpy as np

from .. import tasks, vocab as V
from . import common as C

MS = (7, 8, 10)                       # one-digit bins
K0 = {7: 4., 8: 4., 10: 5.5}          # nominal max hops per m (only theta_f (k - k0) remains)
RMAX = 6
ALPHA = {4: 2 * math.pi / 8, 5: 2 * math.pi / 16, 6: 2 * math.pi / 32, 7: 2 * math.pi / 64}
GAMMA = math.pi / 22                  # table-region bump: cos(GAMMA (c - m))
GAIN = dict(N=1000., index=100., content=300., region=100., parity=400., get=100., sink=40., sink_boost=300.,
            G_pos=20., G_slot=15., G_d=100., G_c=100., G_r=100., G_1=300., G_h=100., G_g=200., G_m=100.,
            beta=300., floor=-500.)
D_SINK, D_GET, D_CONTENT = 33.5, 15.5, 20.


def _code(angles):
    return np.ravel([(math.cos(a), math.sin(a)) for a in angles])


def ik(c):
    """Key-side absolute index code of column c (pairs 4-7, RoPE pre-removed)."""
    return _code([(ALPHA[f] - C.THETA[f]) * c for f in ALPHA])


def tq(t, p):
    """Query-side code that targets column t from nominal query column p."""
    return _code([ALPHA[f] * t - C.THETA[f] * p for f in ALPHA])


def p_nom(m, s=1.5):
    return 2 * m + 10 + K0[m] + s


def build(task='chase', gain=GAIN):
    assert task == 'chase'
    g = dict(gain)
    net, L, N = C.Net(), C.Layout(), g['N']
    th = C.THETA
    bos, get, eq, dig, cS, cA, cB, scr = (L.dim(k) for k in ('bos', 'get', 'eq', 'dig', 'clsS', 'clsA', 'clsB', 'scr'))
    C4, IDX, REG, PAR = L.vec('C4', 4), L.vec('IDX', 8), L.vec('REG', 2), L.vec('PAR', 2)
    SLOT, TGT0, TGT1 = L.vec('SLOT', 4), L.vec('TGT0', 8), L.vec('TGT1', 8)  # TGT0 doubles as head 2's output
    QC, D1 = L.vec('QC', 4), L.vec('D1', 4)                                  # QC doubles as head 0's output
    RC, CI = L.vec('RCNT', RMAX), L.vec('CIND', len(MS))
    dc = C.code4(10)

    special = {V.PAD, V.MASK, V.EMPTY, V.BOS, V.EQ, V.GET, *V.DIGITS}
    pool = iter(t for t in range(V.size()) if t not in special)
    S_tok = {(m, s): next(pool) for m in MS for s in range(4)}
    A_tok = {(x, r, m): next(pool) for x in range(10) for r in range(1, RMAX + 1) for m in MS}
    keycols = range(1, 2 * max(MS), 2)
    B_tok = {(c, r, m): next(pool) for c in keycols for r in range(1, RMAX + 1) for m in MS}

    # Embeddings: every kind-1 column has norm sqrt 8 N; states S/A/B have norms sqrt10/2/sqrt7 N.
    net.E[V.BOS, bos] = N
    net.E[V.GET, get] = N * 2 ** .5
    net.E[V.EQ, eq] = N * 2 ** .5
    for d, t in enumerate(V.DIGITS):
        net.E[t, dig] = N
        net.E[t, C4] = N * dc[d]
    for (m, s), t in S_tok.items():
        cg = 2 * m + 1
        net.E[t, cS] = net.E[t, CI[MS.index(m)]] = N
        net.E[t, TGT0] = N * tq(cg + 1 + 2 * s, p_nom(m, s))
        net.E[t, TGT1] = N * tq(cg + 2 + 2 * s, p_nom(m, s))
    for (x, r, m), t in A_tok.items():
        net.E[t, cA] = net.E[t, RC[r - 1]] = net.E[t, CI[MS.index(m)]] = N
        net.E[t, QC] = N * dc[x]
    for (c, r, m), t in B_tok.items():
        net.E[t, cB] = net.E[t, RC[r - 1]] = net.E[t, CI[MS.index(m)]] = N
        net.E[t, TGT0] = N * tq(c + 1, p_nom(m))

    for c in range(1, C.SEG):
        p = net.P[C.Net.pos(1, c)]
        p[IDX] = N * ik(c)
        p[REG] = N * _code([(GAMMA - th[4]) * c])
        p[PAR] = N * _code([(math.pi - th[5]) * c])
    for i in range(C.SEG):
        net.P[C.Net.pos(2, i), scr] = 1.
    for s in range(4):
        net.P[C.Net.pos(3, s), SLOT[s]] = 1.

    kf = 8 ** .5 / 8                  # unit key from a kind-1 column (norm sqrt 8 N)
    lnf = {'S': 8 / 10 ** .5, 'A': 4., 'B': 8 / 7 ** .5}

    def sink(h, pair, delta):
        net.K[h, pair, bos] = 1. / 8
        net.Qc[h, pair] = 4 * g['sink'] * math.cos(th[pair] * delta)
        net.Qc[h, pair + 8] = -4 * g['sink'] * math.sin(th[pair] * delta)

    # Heads 0, 1: absolute digit readers (start/next and hops), value = digit code.
    for h, (tgt, out) in enumerate(((TGT0, QC), (TGT1, D1))):
        sink(h, 3, D_SINK)
        for i, f in enumerate(ALPHA):
            net.K[h, f, IDX[2 * i]] = net.K[h, f + 8, IDX[2 * i + 1]] = kf
            net.Q[h, f, tgt[2 * i]] = net.Q[h, f + 8, tgt[2 * i + 1]] = 4 * g['index'] / 2.8
        net.Vv[h, 0:4, C4] = np.eye(4) * kf
        net.O[out, h, 0:4] = np.eye(4) * N
    # Head 2: GET finder (pass 1) and key search (phase A), value = index code of the column.
    h = 2
    sink(h, 2, D_SINK)
    for cls, f in ((cS, lnf['S']), (cB, lnf['B'])):  # S and B states: sink hard
        net.Q[h, 2, cls] = 4 * g['sink_boost'] * math.cos(th[2] * D_SINK) / f
        net.Q[h, 10, cls] = -4 * g['sink_boost'] * math.sin(th[2] * D_SINK) / f
    net.K[h, 3, get] = 1. / 4
    for s in range(4):
        net.Q[h, 3, SLOT[s]] = 4 * g['get'] * math.cos(th[3] * D_GET) / 8
        net.Q[h, 11, SLOT[s]] = -4 * g['get'] * math.sin(th[3] * D_GET) / 8
    net.K[h, 4, REG[0]] = net.K[h, 12, REG[1]] = kf
    for i, m in enumerate(MS):
        psi = GAMMA * m - th[4] * p_nom(m)
        net.Q[h, 4, CI[i]], net.Q[h, 12, CI[i]] = g['region'] * math.cos(psi), g['region'] * math.sin(psi)
    net.K[h, 5, PAR[0]] = net.K[h, 13, PAR[1]] = kf
    psi = math.pi - th[5] * D_SINK
    net.Q[h, 5, cA], net.Q[h, 13, cA] = g['parity'] * math.cos(psi), g['parity'] * math.sin(psi)
    content = [6, 14, 7, 15]
    for d, s in zip(content, C4):
        net.K[h, d, s] = kf
    for d, s in zip(content, QC):
        net.Q[h, d, s] = g['content']
    for f in (6, 7):                  # pre-rotate the content query to D_CONTENT
        a = th[f] * D_CONTENT
        r0, r1 = net.Q[h, f].copy(), net.Q[h, f + 8].copy()
        net.Q[h, f] = math.cos(a) * r0 + math.sin(a) * r1
        net.Q[h, f + 8] = -math.sin(a) * r0 + math.cos(a) * r1
    net.Vv[h, 0:8, IDX] = np.eye(8) * kf
    net.O[TGT0, h, 0:8] = np.eye(8) * N

    # Readout: logit = 8 <R, h/|h|> + b. Class gates: S after MASK, A after S/B, B after A, digit after B (r=1)/digit.
    classes = [cS, cA, cB, dig, scr]
    net.Rb[:] = g['floor']
    net.R[V.MASK, scr] = g['G_m']
    net.Rb[V.MASK] = 0.
    for (m, s), t in S_tok.items():
        net.Rb[t] = 0.
        net.R[t, TGT0] = g['G_pos'] * ik(2 * m + 1)
        net.R[t, SLOT[s]] = g['G_slot'] * N
        net.R[t, classes] = -g['G_g']
    for (x, r, m), t in A_tok.items():
        net.Rb[t] = -g['beta']
        net.R[t, QC] = g['G_d'] * dc[x]
        net.R[t, D1] = g['G_d'] * dc[r]
        if r < RMAX:
            net.R[t, RC[r]] = g['G_r']          # from B with r + 1 hops left
        net.R[t, CI[MS.index(m)]] = g['G_c']
        net.R[t, [cS, cB]] = g['G_g']
        net.R[t, [cA, dig, scr]] = -g['G_g']
    for (c, r, m), t in B_tok.items():
        net.Rb[t] = -g['beta']
        net.R[t, TGT0] = g['G_pos'] * ik(c)
        net.R[t, RC[r - 1]] = g['G_r']
        net.R[t, CI[MS.index(m)]] = g['G_c']
        net.R[t, cA] = g['G_g']
        net.R[t, [cS, cB, dig, scr]] = -g['G_g']
    for d, t in enumerate(V.DIGITS):
        net.Rb[t] = -g['beta']
        net.R[t, QC] = g['G_d'] * dc[d]
        net.R[t, C4] = g['G_h'] * dc[d]
        net.R[t, RC[0]] = g['G_1']
        net.R[t, [cB, dig]] = g['G_g']
        net.R[t, [cS, cA, scr]] = -g['G_g']
    return net.build()


ONE_DIGIT = tuple(f'm{m}/k{k}' for m, k in ((7, 4), (8, 4), (10, 5), (10, 6)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--rows', type=int, default=128, help='rows per val bin')
    p.add_argument('--smoke', action='store_true', help='CPU smoke: 32 rows per bin, assert 1.0 on one-digit bins')
    a = p.parse_args(argv)
    rows = 32 if a.smoke else a.rows
    path = C.save(build(), 'chase')
    out = C.summary(C.gate(path, ['chase'], rows=rows))['chase']
    if a.smoke:
        assert all(out[b][0] == 1. for b in ONE_DIGIT), out
    print(json.dumps(out))
    return out


if __name__ == '__main__':
    main()
