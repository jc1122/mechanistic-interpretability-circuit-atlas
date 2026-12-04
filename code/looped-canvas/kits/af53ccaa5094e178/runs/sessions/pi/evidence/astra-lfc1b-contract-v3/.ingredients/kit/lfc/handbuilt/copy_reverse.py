"""Copy and reverse by one looped block: 1 pass, then hold.

Canvas: BOS, COPY|REVERSE, w letters (cols 2..w+1), EQ | 32 answer slots (EMPTY for j >= w).
Slot j sits at column w+3+j and knows only j (through P[3, j]); w varies by row.

  head 0  reads the source letter. Reverse: the source is at relative offset 2j+2, which
          depends only on j, so the query is a RoPE relative query (pairs 0-4). Copy: the source
          is at absolute column 2+j, so the offset w+1 depends on w. Each column c >= 2 carries an
          index code in P[1, c], with angle (alpha_f - theta_f) c in RoPE pairs 4-7 (periods 8, 16,
          32 and 64 columns). Slot j queries index j, pre-rotated for the middle length w0 = 18.
          What is left is a phase error theta_f (w - w0) <= 0.14 rad, which only lowers the peak.
  head 1  is the comparator. The score against BOS is kappa sin(theta_3 (w - j - 1/2)) (pair 3:
          offset w+3+j, query rotated by -theta_3 (2j + 3.5)). It is positive iff j < w. Every
          other key is 0, so the head returns a flag of 1 (the BOS value) for letter slots and 0
          for EMPTY slots.
  readout pass 1: letter = copied code + flag; EMPTY = bias - flag. Passes 2+: the state is
          the letter or EMPTY at norm N, which dilutes the P-borne queries by about 1/N. Head 0
          then sinks into BOS and the readout holds the state.
"""
import argparse
import json
import math

import numpy as np

from .. import tasks, vocab as V
from . import common as C

TASKS = ('copy', 'reverse')
GAIN = dict(N=1000., index=100., rel=60., rel_w=(2., 1., 1., 1., 1.), sink=40., kappa=1600.,
            G_L=60., G_f=100., G_lt=100., G_x=200., G_em=50., b_E=600., floor=-200.)
PERIODS = {4: 8, 5: 16, 6: 32, 7: 64}   # copy index code: RoPE pair -> period in columns
W0 = 18                                  # middle of the val lengths 4..32
SLOTS = 64                               # P[3, j] rows written (val uses 32)


def _rot(Q, h, f, src_c, src_s, scale, phase, sign=1.):
    """Query pair f = scale * (cos(a + phase), -sign sin(a + phase)) from a code (cos a, sin a)."""
    c, s = math.cos(phase), math.sin(phase)
    Q[h, f, src_c], Q[h, f, src_s] = scale * c, -scale * s
    Q[h, f + 8, src_c], Q[h, f + 8, src_s] = -sign * scale * s, -sign * scale * c


def build(task, gain=GAIN):
    g = dict(gain)
    rev = task == 'reverse'
    net, L, N = C.Net(), C.Layout(), g['N']
    bos, op, eq, lt, em, flag = (L.dim(k) for k in ('bos', 'op', 'eq', 'lt', 'em', 'flag'))
    cL = L.vec('L', len(V.LETTERS))
    cCQ = L.vec('CQ', 2)                                     # comparator code (P[3, j])
    if rev:
        cRQ = [L.vec(f'RQ{f}', 2) for f in range(5)]          # relative query codes (P[3, j])
    else:
        cIQ = {f: L.vec(f'IQ{f}', 2) for f in PERIODS}        # index query codes (P[3, j])
        cIK = {f: L.vec(f'IK{f}', 2) for f in PERIODS}        # index key codes (P[1, c])
    th = C.THETA

    # Embeddings. EQ matches the letter norm, so the index keys at EQ are not louder.
    net.E[V.BOS, bos] = N
    net.E[V.REVERSE if rev else V.COPY, op] = N
    net.E[V.EQ, eq] = N * (2 ** .5 if not rev else 1.)
    for i, t in enumerate(V.LETTERS):
        net.E[t, lt] = N
        net.E[t, cL[i]] = N
    net.E[V.EMPTY, em] = N

    # Positions.
    alpha = {f: 2 * math.pi / p for f, p in PERIODS.items()}
    for j in range(SLOTS):
        p = net.P[C.Net.pos(3, j)]
        a = 2 * th[3] * j
        p[cCQ] = (math.cos(a), math.sin(a))
        if rev:
            for f in range(5):
                a = 2 * th[f] * j
                p[cRQ[f]] = (math.cos(a), math.sin(a))
        else:
            for f in PERIODS:
                a = (alpha[f] - th[f]) * j
                p[cIQ[f]] = (math.cos(a), math.sin(a))
    if not rev:
        for c in range(2, C.SEG):
            for f in PERIODS:
                a = (alpha[f] - th[f]) * c
                net.P[C.Net.pos(1, c), cIK[f]] = (N * math.cos(a), N * math.sin(a))
    p_norm = math.sqrt(1 + (5 if rev else len(PERIODS)))    # |P[3, j]|: unit 2-D codes
    k_norm = math.sqrt(2 + (0 if rev else len(PERIODS)))     # |x| / N at a letter (or EQ) column

    # Head 0: source reader. score = q.k / 4 and LN gives 8 x unit features.
    h = 0
    if rev:
        net.Kc[h, list(range(5))] = 1.
        net.K[h, list(range(5)), bos] = -1. / 8
        for f in range(5):
            _rot(net.Q, h, f, cRQ[f][0], cRQ[f][1], 4 * g['rel'] * g['rel_w'][f] * p_norm / 8, 2 * th[f])
        sink_pair, sink_delta = 6, 0.
    else:
        for f in PERIODS:
            # query angle alpha_f (2+j) - theta_f (W0+3+j) = code angle + phase; key angle (alpha_f - theta_f) c
            ph = 2 * alpha[f] - th[f] * (W0 + 3)
            _rot(net.Q, h, f, cIQ[f][0], cIQ[f][1], 4 * g['index'] * p_norm / 8, ph, sign=-1.)
            net.K[h, f, cIK[f][0]] = net.K[h, f + 8, cIK[f][1]] = k_norm / 8
        sink_pair, sink_delta = 3, 36.5                     # BOS offset w+3+j lies in 7..66
    net.K[h, sink_pair, bos] = 1. / 8
    net.Qc[h, sink_pair] = 4 * g['sink'] * math.cos(th[sink_pair] * sink_delta)
    net.Qc[h, sink_pair + 8] = -4 * g['sink'] * math.sin(th[sink_pair] * sink_delta)
    net.Vv[h, 0:len(cL), cL] = np.eye(len(cL)) * k_norm / 8
    net.O[cL, h, 0:len(cL)] = np.eye(len(cL)) * N

    # Head 1: comparator. q = -kappa (sin b, cos b) in pair 3, b = theta_3 (2j + 3.5).
    h = 1
    _rot(net.Q, h, 3, cCQ[0], cCQ[1], 4 * g['kappa'] * p_norm / 8, 3.5 * th[3] + math.pi / 2)
    net.K[h, 3, bos] = 1. / 8
    net.Vv[h, 0, bos] = 1. / 8
    net.O[flag, h, 0] = N

    # Readout.
    net.Rb[:] = g['floor']
    for i, t in enumerate(V.LETTERS):
        net.Rb[t] = 0.
        net.R[t, cL[i]] = g['G_L']
        net.R[t, flag] = g['G_f']
        net.R[t, lt] = g['G_lt']
        net.R[t, em] = -g['G_x']
    net.Rb[V.EMPTY] = g['b_E']
    net.R[V.EMPTY, flag] = -g['G_f']
    net.R[V.EMPTY, em] = g['G_em']
    net.R[V.EMPTY, lt] = -g['G_x']
    return net.build()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--tasks', default=','.join(TASKS))
    p.add_argument('--rows', type=int, default=64, help='rows per val bin (29 bins n4..n32)')
    p.add_argument('--smoke', action='store_true', help='CPU smoke: 16 rows per bin, assert exact 1.0')
    a = p.parse_args(argv)
    rows = 16 if a.smoke else a.rows
    out = {}
    for task in a.tasks.split(','):
        path = C.save(build(task), f'strings_{task}')
        out[task] = C.summary(C.gate(path, [task], rows=rows))[task]
        if a.smoke:
            assert all(v[0] == 1. for v in out[task].values()), out[task]
    print(json.dumps(out))
    return out


if __name__ == '__main__':
    main()
