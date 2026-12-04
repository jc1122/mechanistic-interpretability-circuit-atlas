"""In-context tables (s5_table, z60_table, add_table) by one looped block: 3 passes, then hold.

Canvas: BOS, n records (a, b, value[, value2]), GET, qa, qb, EQ | answer slot(s). There is no
scratch. The answer slot's state is its own readout distribution, the only thing carried between
passes.

  pass 1  state MASK (E = 0). Head 0 reads qa and head 1 reads qb by relative position (RoPE pairs
          0-4; slot k sets the offsets through P[3, k]). The readout writes a 2-hot (tau1(qa),
          tau2(qb)).
  pass 2  state tau. Head 2 attends to every column whose symbol is qa, and head 3 to every column
          whose symbol is qb (codes in pairs 6-7, with the query pre-rotated to the canvas
          middle). Values are one-hot record votes from P[1, j]: UA at a-fields, UB at b-fields,
          nothing elsewhere. The readout adds both votes, so only the queried record r* gets two
          -> rho_{r*}.
  pass 3  state rho. Head 0 attends to the value field of r* through a record address code in P
          and copies its symbol. In add, the rho set of the slot picks the carry or units field.
  pass 4+ state = answer symbol. No query matches, so every head sinks into BOS and the readout
          holds.

The AND needs near-uniform attention over tied matches. No role or position term enters a vote
score, all symbol columns have equal norm, and the content drift is <= 0.06 nats. So r* (votes
~1/m1 + 1/m2) beats every record with one vote, even when one symbol fills many columns (add).
Inactive heads sink into BOS (pair 5, value 0). Class indicators in the state gate the readout:
tau follows MASK, rho follows tau, and a symbol follows rho or a symbol. There are 16 one-hot
vote dims per side, so n <= 16 records: every val bin (t4/t8/t16), not the OOD t32 bin.
"""
import argparse
import json
import math

import numpy as np

from .. import vocab as V
from . import common as C

TASKS = ('s5_table', 'z60_table', 'add_table')
NREC = 16
GAIN = dict(N=2000., rel=60., rel_w=(2., 1., 1., 1., 1.), content=100., address=100., sink=40.,
            G_tau=60., tau_off=200., G_rho=600., rho_on=60., rho_off=200., slot=12.,
            G_sym=60., sym_on=60., sym_off=200., sym_bias=-150., floor=-200.)


def build(task, gain=GAIN):
    g = dict(gain)
    add = task == 'add_table'
    alphabet = {'s5_table': V.S5, 'z60_table': V.Z60, 'add_table': V.DIGITS}[task]
    S, R, slots = len(alphabet), 4 if add else 3, 2 if add else 1
    net, L, N = C.Net(), C.Layout(), g['N']

    bos, punct, sym, tau, rho, fill = (L.dim(k) for k in ('bos', 'punct', 'sym', 'tau', 'rho', 'fill'))
    cC, cT1, cT2 = L.vec('C', 4), L.vec('T1', 4), L.vec('T2', 4)
    cUA, cUB = L.vec('UA', NREC), L.vec('UB', NREC)   # one-hot record votes (positions); head 2/3 outputs
    cWE, cWP = L.vec('WE', 4), L.vec('WP', 4)          # record address: rho state / value field
    cS = L.vec('slot', slots)

    code = C.code4(S, no_antipodes=(S == 60))           # symbol codes, coherence <= 0.809
    wcode = C.code4(NREC * slots)                        # field addresses: slot k uses rows 16k..16k+15

    tau1, tau2 = list(V.THOUGHT[:S]), list(V.THOUGHT[S:2*S])
    if task == 's5_table':
        rho_ids = [list(V.Z60[:NREC])]
    else:
        rho_ids = [list(V.THOUGHT[2*S + NREC*k: 2*S + NREC*(k+1)]) for k in range(slots)]

    # Embeddings: MASK and unused rows stay 0.
    net.E[V.BOS, bos] = N
    for t in (V.GET, V.EQ):
        net.E[t, punct] = N
    for i, t in enumerate(alphabet):
        net.E[t, sym] = N
        net.E[t, cC] = N * code[i]
    for i in range(S):
        net.E[tau1[i], tau] = net.E[tau2[i], tau] = N
        net.E[tau1[i], cT1] = N * code[i]
        net.E[tau2[i], cT2] = N * code[i]
    for k, ids in enumerate(rho_ids):
        for r, t in enumerate(ids):
            net.E[t, rho] = N
            net.E[t, cWE] = N * wcode[NREC*k + r]

    # Positions. A fixed (kind 1) offset is its column; record fields by (col-1) mod R. Each column
    # gets exactly one unit feature, so every symbol column has the same norm N sqrt 3.
    for j in range(1, C.SEG):
        role, rec = (j - 1) % R, (j - 1) // R
        p = net.P[C.Net.pos(1, j)]
        if rec >= NREC:
            p[fill] = N
        elif role == 0:
            p[cUA[rec]] = N
        elif role == 1:
            p[cUB[rec]] = N
        else:
            p[cWP] = N * wcode[NREC*(role - 2) + rec]
    for k in range(slots):
        net.P[C.Net.pos(3, k), cS[k]] = 1.

    # LayerNorm gives 8 x unit features; the score is q.k/4. Unit keys, so queries are 4 x score.
    n_key, n_tau, n_rho = 3 ** .5, 1.5 ** .5, 2 ** .5
    content = [6, 14, 7, 15]                 # pairs 6 and 7 (real, imag, real, imag)
    SINK = 5                                 # pair 5, real
    last = 4 * NREC + 5 if add else 3 * NREC + 4
    D0 = (2 + last) / 2                      # middle of the key offsets on the longest val canvas

    def sink(h):
        net.K[h, SINK, bos] = 1. / 8
        net.Qc[h, SINK] = 4 * g['sink']

    def content_key(h, src):
        for d, s in zip(content, src):
            net.K[h, d, s] = n_key / 8

    def content_query(h, src, gain_, norm):
        for d, s in zip(content, src):
            net.Q[h, d, s] = gain_ * norm / 2
        for f in (6, 7):                     # score q . R(-theta D) k peaks at D = D0
            a = C.THETA[f] * D0
            r0, r1 = net.Q[h, f].copy(), net.Q[h, f + 8].copy()
            net.Q[h, f] = math.cos(a) * r0 + math.sin(a) * r1
            net.Q[h, f + 8] = -math.sin(a) * r0 + math.cos(a) * r1

    # Heads 0 and 1: relative reads of qa and qb (pass 1). Head 0 also reads the value field (pass 3).
    for h, (cT, deltas) in enumerate(((cT1, (3, 4)), (cT2, (2, 3)))):
        net.Kc[h, list(range(5))] = 1.               # constant relative-position key ...
        net.K[h, list(range(5)), bos] = -1. / 8      # ... cancelled on BOS
        sink(h)
        for k in range(slots):
            net.Q[h, :, cS[k]] = 4 * g['rel'] * C.rel_query(deltas[k], g['rel_w']) / 8
        net.Vv[h, 0:4, cC] = np.eye(4) * n_key / 8
        net.O[cT, h, 0:4] = np.eye(4) * N
    content_key(0, cWP)
    content_query(0, cWE, g['address'], n_rho)
    # Heads 2 and 3: content votes (pass 2).
    for h, (cT, cU) in ((2, (cT1, cUA)), (3, (cT2, cUB))):
        sink(h)
        content_key(h, cC)
        content_query(h, cT, g['content'], n_tau * 2)    # the 2-hot state holds code/2
        net.Vv[h, 0:NREC, cU] = np.eye(NREC) * n_key / 8
        net.O[cU, h, 0:NREC] = np.eye(NREC) * N

    # Readout logit = 8 <R, h/|h|> + b, with phase gates on the state's class indicator.
    net.Rb[:] = g['floor']
    for i in range(S):
        for t, cT in ((tau1[i], cT1), (tau2[i], cT2)):
            net.Rb[t] = 0.
            net.R[t, cT] = g['G_tau'] * code[i]
            net.R[t, [tau, rho, sym]] = -g['tau_off']
    for k, ids in enumerate(rho_ids):
        for r, t in enumerate(ids):
            net.Rb[t] = 0.
            net.R[t, cUA[r]] = net.R[t, cUB[r]] = g['G_rho']
            net.R[t, tau] = g['rho_on']
            net.R[t, [rho, sym]] = -g['rho_off']
            if slots > 1:                    # slot code is diluted by the state: |h| <= 1.9 N
                net.R[t, cS[k]] += g['slot'] * N
                net.R[t, cS[1 - k]] -= g['slot'] * N
    for i, t in enumerate(alphabet):         # pass 3 reads head 0's copy in T1; pass 4+ the state in C
        net.Rb[t] = g['sym_bias']
        net.R[t, cC] = net.R[t, cT1] = g['G_sym'] * code[i]
        net.R[t, [rho, sym]] = g['sym_on']
        net.R[t, tau] = -g['sym_off']
    return net.build()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--tasks', default=','.join(TASKS))
    p.add_argument('--rows', type=int, default=256, help='rows per val bin (gate default 256)')
    p.add_argument('--smoke', action='store_true', help='CPU smoke: 32 rows per bin, assert exact 1.0')
    a = p.parse_args(argv)
    rows = 32 if a.smoke else a.rows
    out = {}
    for task in a.tasks.split(','):
        path = C.save(build(task), f'tables_{task}')
        out[task] = C.summary(C.gate(path, [task], rows=rows))[task]
        if a.smoke:
            assert all(v[0] == 1. for v in out[task].values()), out[task]
    print(json.dumps(out))
    return out


if __name__ == '__main__':
    main()
