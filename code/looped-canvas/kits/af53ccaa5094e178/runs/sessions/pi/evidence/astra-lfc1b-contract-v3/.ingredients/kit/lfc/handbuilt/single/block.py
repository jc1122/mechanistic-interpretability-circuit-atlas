"""The generalist single block (bank_size 1, D=256): the ISA v1/v2 executor of isa_single plus copy and
reverse, all routed inside the one block (no clock, no task input; the block reads the task off the prompt).

Added to isa_single (same residual, same MLP):
  COPYSRC (new head)  answer slot j reads kind-1 row j+2 through the ROM's absolute row code (ROMKEY keys);
  REVSRC  (in DEST)   answer slot j reads the letter 2j+2 columns back (RoPE relative, pairs 0-4);
  CMP     (in DXR)    answer slot j scores the COPY / REVERSE token kappa sin(theta_3 (w - j - 1/2)): for
                      j < w it reads the task token (TCOPY / TREV = 1), for j >= w DXR's null wins (0).
Kind-3 rows carry these three query codes instead of isa_single's two padding features (same norm), so
every K3-keyed ISA weight is unchanged. Routing: letter units need their task flag; EMPTY needs MASK, K3,
no task flag and no scratch slot before it (KPREV, ISA only); the ISA answer initialises only after scratch.
"""
import math

import numpy as np

from . import core, isa_single as S
from .. import common as C
from ... import vocab as V

tok, pos, wr, e = S.tok, S.pos, S.wr, S.e

COPYF, REVF = tok('COPYF'), tok('REVF')
CPQ, RVQ, CQ = pos('CPQ', 6), pos('RVQ', 10), pos('CQ', 2)
CPL, RVL = wr('CPL', 10), wr('RVL', 10)
TCOPY, TREV = wr('TCOPY'), wr('TREV')

A_CP, A_RV = .95, .95  # code weights in a kind-3 row; with A_CQ their squares sum to 2 (= NR1 + NR2)
A_CQ = math.sqrt(2 - A_CP ** 2 - A_RV ** 2)
W0 = 34  # copy: query pre-rotation assumes word length W0 (4..64 -> phase error <= .1 rad on pair 5)
REV_PEAK, KAPPA = 150., 6000.  # KAPPA sin(theta_3 / 2) = 95 beats DXR's null (66)


def kind3_code(j):
    v = np.zeros(core.LOGICAL)
    for k, (f, om) in enumerate(zip(S.ROM_PAIRS, S.ROM_OMEGA)):
        psi = om * (j + 1) - core.THETA[f] * (W0 + 3 + j)
        v[CPQ[2 * k]], v[CPQ[2 * k + 1]] = math.cos(psi), math.sin(psi)
    v[CPQ] *= A_CP / math.sqrt(3)
    rq = C.rel_query(2 * j + 2, S.REL_W)
    r = np.concatenate([rq[:5], rq[8:13]])
    v[RVQ] = A_RV * r / np.linalg.norm(r)
    c = 2 * j + 2.5
    v[CQ[0]], v[CQ[1]] = -A_CQ * math.sin(core.THETA[3] * c), -A_CQ * math.cos(core.THETA[3] * c)
    return v


def embeddings(tk):
    E = S.embeddings(tk)
    E[V.COPY], E[V.REVERSE] = e(COPYF), e(REVF)
    return E


def positions():
    P = S.positions()
    for j in range(core.SEG):
        P[3 * core.SEG + j] = (e(S.POS, S.K3) + kind3_code(j)) / 2
    return P


def add_heads(W):
    n = W.n
    idx = {name: h for h, name in enumerate(n.heads)}
    h = W.head('COPYSRC')
    for k, (f, w) in enumerate(zip(S.ROM_PAIRS, S.ROM_W)):
        s = S.ROM_AMP * w / (core.SC / 2 * A_CP / math.sqrt(3))
        n.Q[h, f, CPQ[2 * k]] += s
        n.Q[h, f + 8, CPQ[2 * k + 1]] += s
        n.K[h, f, S.ROMKEY[2 * k]] = 1. / S.C5
        n.K[h, f + 8, S.ROMKEY[2 * k + 1]] = 1. / S.C5
    for k in range(10):
        W.chan(h, S.EPS * e(CPL[k]), [(S.LVAL[k], S.C2, 1.)])
    h = idx['DEST']  # REVSRC shares DEST: its queries live on pairs 0-4, DEST's on 5-7
    g = (REV_PEAK / 2) * 4. / (core.SC / 2 * A_RV)
    for f in range(5):
        n.Q[h, f, RVQ[f]] += g
        n.Q[h, f + 8, RVQ[5 + f]] += g
    W.relkey(h)
    for k in range(10):
        W.chan(h, S.EPS * e(RVL[k]), [(S.LVAL[k], S.C2, 1.)])
    h = idx['DXR']  # CMP shares DXR: pair 3 is free there
    g = 4 * KAPPA / (core.SC / 2 * A_CQ)
    n.Q[h, 3, CQ[0]] += g
    n.Q[h, 11, CQ[1]] += g
    n.K[h, 3, COPYF] += 1. / core.SC
    n.K[h, 3, REVF] += 1. / core.SC
    W.chan(h, S.EPS * e(TCOPY), [(COPYF, core.SC, 1.)])
    W.chan(h, S.EPS * e(TREV), [(REVF, core.SC, 1.)])


def add_mlp(W):
    for k in range(10):
        W.unit([S.wf(TCOPY), S.wf(CPL[k])], 2, S.LAM * e(S.LET, S.LVAL[k]), 'copy')
        W.unit([S.wf(TREV), S.wf(RVL[k])], 2, S.LAM * e(S.LET, S.LVAL[k]), 'reverse')
    W.unit([S.owns(S.MASKF), S.row(S.K3), S.wf(S.KPREV, -2.), S.wf(TCOPY, -2.), S.wf(TREV, -2.)], 2,
           S.LAM * e(S.EMPTYF), 'empty')


def build(mult=1, depth=16, settle=192):
    tk = S.Tok()
    n = core.Net(mult=mult, depth=depth)
    n.E, n.P = embeddings(tk), positions()
    n.R = S.GAMMA * n.E
    W = S.Writer(n)
    S.make_heads(W)
    add_heads(W)
    S.make_mlp(W)
    add_mlp(W)
    m = n.build()
    m.train_streams = [{'isa': dict(length=16, registers=6, min_steps=1, max_steps=16, isa_ops='v2'),
                        'isa_settle': settle}]
    m.usage = S.usage(n, W)
    return m, tk
