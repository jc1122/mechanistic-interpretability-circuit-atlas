"""Microcoded neural CPU for the G1 ISA: a hand-set routed bank of light LFC blocks (opus-lfc-handbank-v1).

Datapath = the bank. Every block is a stock model.Block (pre-LN attention 4 x 16 with RoPE, GELU MLP x1,
D = 64), written in the sibling's logical coordinates (lfc.handbuilt.common: LN(x) = 8 u/|u| + e63).
Control = a per-token router r(level, slot role, the slot's own current argmax token): a lookup table,
i.e. a microcode sequencer. Its only inputs are the clock, the slot's position role and the slot's own
token, as in a token-choice MoE router; every value read, compare, add and jump happens in the blocks.

Canvas roles (r registers): R0..R{r-1} IP IR F (kind 2) | ANS (kind 3). Machine state lives in tokens:
registers and F hold digits; IP, IR and ANS hold thought tokens I(i) (an address code) between
instructions; IR and ANS hold decoded micro-state inside one instruction. One instruction = 4 passes
(fetch, operand, memory, write), because each hop (ROM[IP] -> R_b -> M[R_b] -> destination) needs one
attention layer and a block has one. Pass 0 loads the registers.

Run from SOFT/train: python -m lfc.handbuilt.bank.cpu [--rows 16 --bars .../lfc_g1_bars_v1.json]
(per-instruction trace check, then the real lfc.gate.g1_skills ISA panel; G1 needs isa_settle >= 3*64-1).
"""
import argparse
import contextlib
import io
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .. import common as C
from ... import checkpoint as ck, gate as G, isa, model as lfc_model, tasks, vocab as V
from ...trainer import tensors

SCALE = 8 / math.sqrt(2)  # LN input of a clean token x = E[t] + P[pos] with |E| = |P| = 1, E _|_ P
REL_W, REL_AMP = (3, 2, 1, 1, 1), 80.  # relative address on RoPE pairs 0..4: margin 1.48 * 80 / 4 = 30 logits
ROM_PAIRS = (7, 6, 5)  # near-invariant RoPE pairs carry the ROM address code
ROM_OMEGA = (2 * np.pi / 12, 2 * np.pi / 48, 2 * np.pi / 192)  # code of n = column - 1 = 3 * instruction + field
ROM_W, ROM_AMP, P_HAT = (6., 1., 1.), 150., 150.  # P_HAT: mid estimate of the fetching slot's column
IPA_PERIOD = (4, 16, 64)  # I(i) address code; 3 * omega = 2 pi / period
LAM, LAM_F, LAM_N, LAM_J = 20., 16., 20., 60.  # write gains: generic, flag in fetch, IP increment, jump
GAMMA = 15.  # readout R = GAMMA * E (nearest token)
EPS, BETA, M_GATE, M_ANY = .05, 1., 32., 4.  # scratch scale, ramp slope, gate depth
OP = {name: k for k, name in enumerate(isa.OPS)}  # ROM letter k encodes OPS[k]

LAY = C.Layout()
TAG = {n: LAY.dim(n) for n in ('DIGIT', 'LETTER', 'I', 'OA', 'NOP', 'OAXA', 'OAXC', 'V', 'OBR', 'OBM', 'PTR', 'Q', 'FIX')}
C1, C2, C3 = LAY.vec('C1', 8), LAY.vec('C2', 10), LAY.vec('C3', 8)  # op code, digit value, register / tens
IPA, ROMKEY = LAY.vec('IPA', 6), LAY.vec('ROMKEY', 6)
POS = LAY.dim('POS')
SX, SY, GA, GB, GC = (LAY.dim(n) for n in ('SX', 'SY', 'GA', 'GB', 'GC'))  # per-pass scratch


def e(*dims):
    v = np.zeros(C.LOGICAL)
    for d in dims:
        v[d] += 1.
    return v


def ipa(i):
    return np.array([f(2 * np.pi * i / p) for p in IPA_PERIOD for f in (math.cos, math.sin)])


class Tok:
    """Machine-state token families, all drawn from the THOUGHT range (never prompt tokens)."""
    def __init__(self, r):
        free = iter(V.THOUGHT)

        def take(n):
            return [next(free) for _ in range(n)]
        self.r, self.D = r, list(V.DIGITS)
        self.I = take(64)
        self.OA = dict(zip([(op, a) for op in range(5) for a in range(r)], take(5 * r)))  # LOAD..CMP, dest a
        self.HALT, self.NOP = take(2)
        self.OAXA = dict(zip([(a, x) for a in range(r) for x in range(10)], take(10 * r)))  # ADD a, R_a = x
        self.OAXC = take(10)  # CMP, R_a = x
        self.VAL, self.OBR, self.OBM, self.PTR = take(10), take(10), take(10), take(10)
        self.Q = take(r)

    def names(self):
        out = {t: f'D{d}' for d, t in enumerate(self.D)}
        out.update({t: f'I{i}' for i, t in enumerate(self.I)})
        out.update({t: f'OA({isa.OPS[op]},{a})' for (op, a), t in self.OA.items()})
        out.update({self.HALT: 'HALT', self.NOP: 'NOP'})
        out.update({t: f'OAX(ADD,{a},{x})' for (a, x), t in self.OAXA.items()})
        out.update({t: f'OAX(CMP,{x})' for x, t in enumerate(self.OAXC)})
        for name, fam in (('V', self.VAL), ('OBR', self.OBR), ('OBM', self.OBM), ('PTR', self.PTR), ('Q', self.Q)):
            out.update({t: f'{name}{y}' for y, t in enumerate(fam)})
        return out


def embeddings(tk):
    E = np.zeros((V.size(), C.LOGICAL))
    E[:, TAG['FIX']] = 1.

    def put(t, v):
        E[t] = v / np.linalg.norm(v)
    for d, t in enumerate(tk.D):
        put(t, e(TAG['DIGIT'], C2[d]))
    for k, t in enumerate(V.LETTERS[:8]):
        put(t, e(TAG['LETTER'], C1[k]))
    for i, t in enumerate(tk.I):
        v = e(TAG['I'], C3[i // 10], C2[i % 10])
        v[IPA] = ipa(i)
        put(t, v)
    for (op, a), t in tk.OA.items():
        put(t, e(TAG['OA'], C1[op], C3[a]))
    put(tk.HALT, e(TAG['OA'], C1[OP['HALT']]))
    put(tk.NOP, e(TAG['NOP'], C1[OP['JZ']]))
    for (a, x), t in tk.OAXA.items():
        put(t, e(TAG['OAXA'], C3[a], C2[x]))
    for x, t in enumerate(tk.OAXC):
        put(t, e(TAG['OAXC'], C1[OP['CMP']], C2[x]))
    for name, fam in (('V', tk.VAL), ('OBR', tk.OBR), ('OBM', tk.OBM), ('PTR', tk.PTR)):
        for y, t in enumerate(fam):
            put(t, e(TAG[name], C2[y]))
    for q, t in enumerate(tk.Q):
        put(t, e(TAG['Q'], C3[q]))
    return E


def positions():
    """POS everywhere; prompt columns 1..192 also carry the ROM address of n = column - 1, pre-rotated by
    -theta_f * column so that the RoPE-rotated key is exp(i omega_f n) (independent of the program length)."""
    P = np.zeros((4 * C.SEG, C.LOGICAL))
    P[:, POS] = 1.
    for p in range(1, 193):
        row = e(POS)
        for k, (f, om) in enumerate(zip(ROM_PAIRS, ROM_OMEGA)):
            ang = om * (p - 1) - C.THETA[f] * p
            row[ROMKEY[2 * k]], row[ROMKEY[2 * k + 1]] = math.cos(ang), math.sin(ang)
        P[C.SEG + p] = row / 2.  # |row| = sqrt(1 + 3)
    return P


class BlockW:
    """Logical weights of one bank block (same parametrization as lfc.handbuilt.common.Net)."""
    def __init__(self, name):
        self.name = name
        self.Q, self.K, self.Vv = (np.zeros((C.HEADS, C.HEAD, C.LOGICAL)) for _ in range(3))
        self.Qc, self.Kc, self.Vc = (np.zeros((C.HEADS, C.HEAD)) for _ in range(3))
        self.O = np.zeros((C.LOGICAL, C.HEADS, C.HEAD))
        self.W1, self.W1c, self.b1 = np.zeros((C.WIDTH, C.LOGICAL)), np.zeros(C.WIDTH), np.zeros(C.WIDTH)
        self.W2, self.b2 = np.zeros((C.LOGICAL, C.WIDTH)), np.zeros(C.LOGICAL)
        self.heads, self.units, self.channels = 0, 0, [0] * C.HEADS

    def head(self):
        if self.heads == C.HEADS:
            raise ValueError(f'{self.name}: out of heads')
        self.heads += 1
        return self.heads - 1

    def channel(self, h):
        if self.channels[h] == C.HEAD:
            raise ValueError(f'{self.name}: head {h} out of value channels')
        self.channels[h] += 1
        return self.channels[h] - 1

    def unit(self):
        if self.units == C.WIDTH:
            raise ValueError(f'{self.name}: out of MLP units')
        self.units += 1
        return self.units - 1

    # --- attention -------------------------------------------------------------------------------
    def rel(self, h, delta=None, *, code=None, coef=None, deltas=None, amp=REL_AMP):
        """Read the key `delta` columns before the query (constant keys, RoPE pairs 0..4). With `code`,
        the offset is chosen by the query token's one-hot code (coefficient `coef` in its LN input)."""
        self.Kc[h, :5] = 1.
        if code is None:
            self.Qc[h] += amp * C.rel_query(delta, REL_W)
        else:
            for dim, d in zip(code, deltas, strict=True):
                self.Q[h, :, dim] += amp * C.rel_query(d, REL_W) / coef

    def rom(self, h, field, amp=ROM_AMP):
        """Read field `field` of instruction i, where the query token is I(i): absolute ROM address."""
        coef = SCALE / math.sqrt(6)
        for k, (f, om, w) in enumerate(zip(ROM_PAIRS, ROM_OMEGA, ROM_W)):
            phi = om * field - C.THETA[f] * P_HAT
            s, a, b = amp * w / coef, IPA[2 * k], IPA[2 * k + 1]
            self.Q[h, f, a] += s * math.cos(phi)
            self.Q[h, f, b] -= s * math.sin(phi)
            self.Q[h, f + 8, a] += s * math.sin(phi)
            self.Q[h, f + 8, b] += s * math.cos(phi)
            self.K[h, f, ROMKEY[2 * k]] = 2 / SCALE
            self.K[h, f + 8, ROMKEY[2 * k + 1]] = 2 / SCALE

    def read(self, h, src, coef, out, weights=None):
        """One value channel: key feature(s) `src` / `coef` (times `weights`) -> residual vector `out`."""
        ch = self.channel(h)
        self.Vv[h, ch, src] = (1. if weights is None else np.asarray(weights, float)) / coef
        self.O[:, h, ch] = out

    def const(self, h, out):
        ch = self.channel(h)
        self.Vc[h, ch] = 1.
        self.O[:, h, ch] = out

    # --- MLP: pre-activation = BETA * c' * (sum_k w_k feature_k + bias); POS supplies the bias, so every
    # threshold is invariant to the LN scale c' of the summed residual. Output ~ quantity * c' / SCALE.
    def ramp(self, terms, bias, out):
        u = self.unit()
        for dim, w in terms:
            self.W1[u, dim] += BETA * w
        self.W1[u, POS] += BETA * bias
        self.W2[:, u] += out / (BETA * SCALE)
        return u


def tri(v, m):
    return {v - 1: 1., v: -2., v + 1: 1.}.get(m, 0.)


def make_blocks(tk, E, r):
    c2, c3, c6 = SCALE / math.sqrt(2), SCALE / math.sqrt(3), SCALE / math.sqrt(6)
    T = TAG
    blocks = {}

    def new(name):
        blocks[name] = BlockW(name)
        return blocks[name]

    new('HOLD')

    b = new('INIT_R')  # R_j <- R_init[j]
    h = b.head()
    b.rel(h, r + 3)
    for d in range(10):
        b.read(h, C2[d], c2, LAM * e(C2[d]))
    b.const(h, LAM * e(T['DIGIT']))
    new('INIT_I').b2[:] = LAM * E[tk.I[0]]
    new('INIT_F').b2[:] = LAM * E[tk.D[0]]

    b = new('FETCH_IR')  # IR: I(i) -> OA(op, a) | HALT | NOP (JZ, F = 0) | I(target) (JMP, JZ with F = 1)
    h = b.head()
    b.rom(h, 0)
    not_op = e(T['OA'], T['OAXA'])  # jumps: (tens, units) also match OA/OAX codes; veto those families
    for k in range(8):
        out = {OP['JMP']: e(T['I'], T['I']) - not_op, OP['JZ']: e(C1[k]) - not_op}.get(k, e(T['OA'], C1[k]))
        b.read(h, C1[k], c2, LAM * out)
    h = b.head()
    b.rom(h, 1)
    for d in range(8):
        b.read(h, C2[d], c2, LAM * e(C3[d]))
    h = b.head()
    b.rom(h, 2)
    for d in range(10):
        b.read(h, C2[d], c2, LAM * e(C2[d]))
    h = b.head()
    b.rel(h, -1)  # F
    b.read(h, C2[0], c2, LAM_F * e(T['NOP']))
    b.read(h, C2[1], c2, LAM_F * e(T['I']))

    b = new('FETCH_ANS')  # ANS: I(i) -> V(b) | OBR(b) | OBM(b) | NOP | Q(q)
    h = b.head()
    b.rom(h, 0)
    tag = {OP['LOAD']: e(T['V']), OP['MOV']: e(T['OBR']), OP['LDI']: e(T['OBM']), OP['ADD']: e(T['OBR']),
           OP['CMP']: e(T['OBR']), OP['JMP']: e(T['NOP'], C1[OP['JZ']]), OP['JZ']: e(T['NOP'], C1[OP['JZ']]),
           OP['HALT']: e(T['Q'])}
    for k in range(8):
        b.read(h, C1[k], c2, LAM * tag[k])
    h = b.head()
    b.rom(h, 2)
    for d in range(10):
        b.read(h, C2[d], c2, LAM * e(C2[d]))
    h = b.head()
    b.rel(h, r + 5)  # query register digit
    for q in range(8):
        b.read(h, C2[q], c2, LAM * e(C3[q]))

    b = new('OPER_IR')  # IR: OA(ADD|CMP, a) -> OAX(ADD, a, R_a) | OAX(CMP, R_a)
    h = b.head()
    b.rel(h, code=C3[:r], coef=c3, deltas=[r + 1 - a for a in range(r)])
    for x in range(10):
        b.read(h, C2[x], c2, LAM * e(C2[x]))
    h = b.head()
    b.rel(h, 0)
    b.read(h, C1[OP['ADD']], c3, LAM * e(T['OAXA']))
    b.read(h, C1[OP['CMP']], c3, LAM * e(T['OAXC'], C1[OP['CMP']]))
    for a in range(r):
        b.read(h, C3[a], c3, LAM * e(C3[a]))

    def reg_read(name, code, deltas, const_tag):  # ANS: X(b) -> const_tag + C2[R_b]
        b = new(name)
        h = b.head()
        b.rel(h, code=code, coef=c2, deltas=deltas)
        for y in range(10):
            b.read(h, C2[y], c2, LAM * e(C2[y]))
        b.const(h, LAM * e(T[const_tag]))
    reg_read('OPER_OBR', C2[:r], [r + 3 - b for b in range(r)], 'V')
    reg_read('OPER_OBM', C2[:r], [r + 3 - b for b in range(r)], 'PTR')
    reg_read('OPER_Q', C3[:r], [r + 3 - q for q in range(r)], 'DIGIT')
    reg_read('MEM_P', C2, [2 * r + 17 - y for y in range(10)], 'V')

    own_x = [(C2[d], d * math.sqrt(2)) for d in range(10)]  # own digit value x (coefficient c'/sqrt2)
    for j in range(r):
        b = new(f'WRITE_R{j}')
        h = b.head()
        b.rel(h, j - r - 1)  # IR: destination and op class
        b.read(h, C3[j], c3, EPS * e(GA))
        b.read(h, T['OA'], c3, EPS * e(GB))
        b.read(h, T['OAXA'], c3, EPS * e(GC))
        h = b.head()
        b.rel(h, j - r - 3)  # ANS: operand value y
        b.read(h, C2, c2, EPS * e(SY), weights=range(10))
        y = [(SY, 1 / EPS)]
        gate_copy = [(GA, M_GATE / EPS), (GB, M_GATE / EPS)]
        gate_add = [(GA, M_GATE / EPS), (GC, M_GATE / EPS)]
        for m in range(-1, 11):
            b.ramp(y + gate_copy, -m - 2 * M_GATE, LAM * sum(tri(v, m) * E[tk.D[v]] for v in range(10)))
        for m in range(-1, 20):
            b.ramp(own_x + y + gate_add, -m - 2 * M_GATE, LAM * sum(tri(v, m) * E[tk.D[v % 10]] for v in range(19)))

    b = new('WRITE_F')
    h = b.head()
    b.rel(h, 1)  # IR
    b.read(h, C2, c3, EPS * e(SX), weights=range(10))
    b.read(h, T['OAXA'], c3, EPS * e(GA))
    b.read(h, T['OAXC'], c3, EPS * e(GC))
    h = b.head()
    b.rel(h, -1)  # ANS
    b.read(h, C2, c2, EPS * e(SY), weights=range(10))
    s = [(SX, 1 / EPS), (SY, 1 / EPS)]
    d = [(SX, 1 / EPS), (SY, -1 / EPS)]
    ga, gc = [(GA, M_GATE / EPS)], [(GC, M_GATE / EPS)]
    one, zero = 2 * LAM * E[tk.D[1]], LAM * E[tk.D[0]]
    b.ramp(s + ga, -9 - M_GATE, one)  # carry = R(s - 9) - R(s - 10)
    b.ramp(s + ga, -10 - M_GATE, -one)
    for m, w in ((-1, 1.), (0, -2.), (1, 1.)):  # equal = triangle at d = 0
        b.ramp(d + gc, -m - M_GATE, w * one)
    b.ramp([(GA, M_ANY / EPS)], -M_ANY / 2, zero / (M_ANY / 2))  # any flag op writes D0 at half weight
    b.ramp([(GC, M_ANY / EPS)], -M_ANY / 2, zero / (M_ANY / 2))

    def increment(b, h, delta):  # T_I + IPA(i) at delta -> LAM_N (T_I + IPA(i + 1))
        b.rel(h, delta)
        b.read(h, T['I'], c6, LAM_N * e(T['I']))
        for k, p in enumerate(IPA_PERIOD):
            a = 2 * np.pi / p
            ca, sa = IPA[2 * k], IPA[2 * k + 1]
            b.read(h, ca, c6, LAM_N * (math.cos(a) * e(ca) + math.sin(a) * e(sa)))
            b.read(h, sa, c6, LAM_N * (-math.sin(a) * e(ca) + math.cos(a) * e(sa)))

    def jump(b, h, delta):  # IR holding I(t) -> LAM_J (T_I + IPA(t)); nothing for any other IR state
        b.rel(h, delta)
        b.read(h, T['I'], c6, LAM_J * e(T['I']))
        for dim in IPA:
            b.read(h, dim, c6, LAM_J * e(dim))

    b = new('WRITE_IP')
    increment(b, b.head(), 0)
    jump(b, b.head(), -1)
    b = new('WRITE_IR')
    increment(b, b.head(), 1)
    b = new('WRITE_ANS')
    increment(b, b.head(), 3)
    jump(b, b.head(), 2)
    return list(blocks.values())


def router_tables(tk, names, r):
    """table[phase, role, token] and init[role]; roles R0..R{r-1}, IP, IR, F, ANS, other."""
    ix = {n: i for i, n in enumerate(names)}
    IP, IR, FL, ANS, NONE = r, r + 1, r + 2, r + 3, r + 4
    t = np.zeros((4, r + 5, V.size()), np.int64)  # HOLD everywhere by default
    t[0, IR, tk.I] = ix['FETCH_IR']
    t[0, ANS, tk.I] = ix['FETCH_ANS']
    t[1, IR, [tk.OA[op, a] for op in (OP['ADD'], OP['CMP']) for a in range(r)]] = ix['OPER_IR']
    t[1, ANS, tk.OBR] = ix['OPER_OBR']
    t[1, ANS, tk.OBM] = ix['OPER_OBM']
    t[1, ANS, tk.Q] = ix['OPER_Q']
    t[2, ANS, tk.PTR] = ix['MEM_P']
    for j in range(r):
        t[3, j, :] = ix[f'WRITE_R{j}']
    t[3, FL, :] = ix['WRITE_F']
    t[3, IP, :] = ix['WRITE_IP']
    t[3, IR, [tk.OA[op, a] for op in range(3) for a in range(r)] + list(tk.OAXA.values()) + tk.OAXC + [tk.NOP]] = ix['WRITE_IR']
    t[3, ANS, tk.VAL + [tk.NOP]] = ix['WRITE_ANS']
    init = np.array([ix['INIT_R']] * r + [ix['INIT_I'], ix['INIT_I'], ix['INIT_F'], ix['INIT_I'], ix['HOLD']])
    return t, init


def roles(kind, r):
    k = kind.long()
    n, L = k.shape
    col = torch.arange(L, device=k.device).expand(n, L)
    first = torch.where(k == 2, col, torch.full_like(k, L)).min(1).values
    role = torch.where(k == 2, (col - first[:, None]).clamp(0, r + 4), torch.full_like(k, r + 4))
    role = torch.where(k == 3, torch.full_like(k, r + 3), role)
    isa_row = ((k == 2).sum(1) == r + 3) & ((k == 3).sum(1) == 1)
    return role.masked_fill(~isa_row[:, None], r + 4)


class CPU(lfc_model.LFC):
    """model.LFC with the uniform route draw replaced by the microcode lookup (eval only)."""
    def __init__(self, c, r, table, init):
        super().__init__(c)
        self.r = r
        self.register_buffer('table', torch.as_tensor(table), persistent=False)
        self.register_buffer('init', torch.as_tensor(init), persistent=False)
        self._kind = self._norm = None
        self.ends.norm.register_forward_hook(self._grab)

    def _grab(self, module, inputs, output):
        self._norm = output

    def forward(self, tokens, kind, **kw):
        self._kind, self._norm = kind, None
        return super().forward(tokens, kind, **kw)

    def draws(self, passes, shape, device, generator):
        role = roles(self._kind, self.r)
        for level in range(passes):
            if level == 0:
                ids = self.init[role]
            else:  # the slot's own current token: argmax of the readout of the previous pass
                state = F.linear(self._norm, self.ends.readout.weight).argmax(-1)
                ids = self.table[(level - 1) % 4, role, state]
            yield ids.to(device)


def build(r=6, depth=16, settle=192, isa_length=16, max_steps=16):
    tk = Tok(r)
    E, P = embeddings(tk), positions()
    blocks = make_blocks(tk, E, r)
    names = [b.name for b in blocks]
    table, init = router_tables(tk, names, r)
    c = lfc_model.Config(mode='language', vocab_size=V.size(), vocab_sha256=ck.vocab_digest(V.VOCAB),
                         pad=V.PAD, mask=V.MASK, width=C.WIDTH, heads=C.HEADS, depth=depth, bank_size=len(blocks),
                         mlp_mult=1, rope='on', pos_max_index=C.SEG - 1)
    m = CPU(c, r, table, init)
    M = C.basis()
    e63 = np.zeros(C.WIDTH)
    e63[C.CONST] = 1.

    def lin(W, Wc):
        return W @ M.T + np.outer(Wc, e63)

    def t(a):
        return torch.tensor(a, dtype=torch.float32)
    w = np.ones(C.WIDTH)
    w[C.CONST] = 0.
    with torch.no_grad():
        m.ends.embed.weight.copy_(t(E @ M.T))
        m.ends.pos.weight.copy_(t(P @ M.T))
        m.ends.readout.weight.copy_(t(GAMMA * E @ M.T))
        norms = [m.ends.norm] + [n for blk in m.blocks for n in (blk.attn_norm, blk.mlp_norm)]
        for norm in norms:
            norm.weight.copy_(t(w))
            norm.bias.copy_(t(e63))
        for blk, bw in zip(m.blocks, blocks, strict=True):
            blk.q.weight.copy_(t(lin(bw.Q.reshape(-1, C.LOGICAL), bw.Qc.reshape(-1))))
            blk.kv.weight.copy_(t(np.concatenate([lin(bw.K.reshape(-1, C.LOGICAL), bw.Kc.reshape(-1)),
                                                  lin(bw.Vv.reshape(-1, C.LOGICAL), bw.Vc.reshape(-1))])))
            blk.out.weight.copy_(t(M @ bw.O.reshape(C.LOGICAL, -1)))
            blk.mlp[0].weight.copy_(t(lin(bw.W1, bw.W1c)))
            blk.mlp[0].bias.copy_(t(bw.b1))
            blk.mlp[2].weight.copy_(t(M @ bw.W2))
            blk.mlp[2].bias.copy_(t(M @ bw.b2))
    m.train_streams = [{'isa': dict(length=isa_length, registers=r, min_steps=1, max_steps=max_steps),
                        'isa_settle': settle}]
    m.blocks_used = {b.name: dict(heads=b.heads, mlp_units=b.units) for b in blocks}
    return m.eval(), tk


# --- checks ------------------------------------------------------------------------------------------

def isa_batch(n, steps, length, r, split='val', seed=0):
    cfg = isa.Config(length=length, registers=r, min_steps=1, max_steps=max(steps, 1))
    spec = tasks.isa_bin(steps, length, r)
    return tasks.make_batch('isa', n, rng=np.random.default_rng(seed), split=split, max_len=spec.length,
                            bin_weights={spec.name: 1}, isa_config=cfg, isa_trace=True)


@torch.inference_mode()
def check_trace(model, batch, *, names=None):
    """Registers and F after each instruction k (pass 4k) against the interpreter; the answer at the end."""
    tokens, kind, target = tensors(batch, model.config, 'cpu')
    gold = np.asarray(batch['trace_target'])
    steps, r = len(gold), model.r
    passes = 4 * steps + 1
    trace = model(tokens, kind, passes=passes, epsilon=0., eta=0., temperature=1., extrapolate=passes > model.config.depth)
    col2 = np.flatnonzero(kind[0].numpy() == 2)
    cols = list(col2[:r]) + [col2[r + 2]]  # R0..R{r-1}, F
    first = None
    for k in range(1, steps + 1):
        pred = trace[4 * k].logp.argmax(-1).numpy()[:, cols]
        bad = np.argwhere(pred != gold[k - 1][:, cols])
        if len(bad) and first is None:
            row, slot = bad[0]
            first = dict(instruction=k, row=int(row), slot=int(slot), want=int(gold[k - 1][row, cols[slot]]),
                         got=(names or {}).get(int(pred[row, slot]), int(pred[row, slot])))
    ans = kind[0].numpy() == 3
    final = trace[-1].logp.argmax(-1).numpy()
    exact = float((final[:, ans] == target.numpy()[:, ans]).all(-1).mean())
    gaps = []
    for s in trace:
        top = s.logp[kind >= 2].topk(2, dim=-1).values
        gaps.append(float((top[:, 0] - top[:, 1]).min()))
    return dict(steps=steps, exact=exact, first_error=first, min_logit_gap=min(gaps))


def g1_args(argv):
    """Parse exactly like `python -m lfc.gate` without evaluating (the CLI loader builds a plain LFC)."""
    seen = {}
    orig = G.evaluate
    G.evaluate = lambda a: seen.setdefault('a', a) and {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            G.main(argv)
    finally:
        G.evaluate = orig
    return seen['a']


def isa_summary(report):
    s = report['tasks']['isa']
    out = {}
    for split in ('val', 'ood'):
        for k, v in s[split]['by_steps'].items():
            out[f'{split}/s{k}'] = (round(v['exact'], 4), round(v['bypass']['exact'], 4), v['passes'])
    for k, v in s['recast'].items():
        out[f'recast/{k}'] = (round(v['exact'], 4), round(v['bypass']['exact'], 4), v['passes'])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--rows', type=int, default=4, help='G1 rows per bin (the reported run used 16: ~19 min)')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--trace-rows', type=int, default=8)
    p.add_argument('--tasks', default='isa')
    p.add_argument('--bars', default=None, help='G1 bars JSON for the official verdict')
    p.add_argument('--out', default=None, help='write the full G1 report JSON here')
    p.add_argument('--threads', type=int, default=4, help='laptop CPU cap')
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    model, tk = build()
    print(json.dumps(dict(bank=len(model.blocks), blocks=model.blocks_used)))
    names = tk.names()
    for steps, length in ((1, 16), (4, 16), (16, 16), (64, 64)):
        t0 = time.time()
        res = check_trace(model, isa_batch(a.trace_rows, steps, length, model.r, seed=steps), names=names)
        print(json.dumps(dict(trace=res, seconds=round(time.time() - t0, 1))))
    argv = ['--checkpoint', 'handbuilt-bank-cpu', '--g1-skills', '--tasks', a.tasks, '--rows-per-bin', str(a.rows),
            '--batch-size', str(a.batch), '--max-len', '256', '--seed', '1']
    if a.bars:
        argv += ['--g1-bars', a.bars]
    t0 = time.time()
    report = G.g1_skills(model, g1_args(argv))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(report, f)
    print(json.dumps(dict(isa=isa_summary(report) if 'isa' in report['tasks'] else None,
                          seconds=round(time.time() - t0, 1),
                          verdict={k: v for k, v in report.items() if k not in ('tasks',)})))
    return report


if __name__ == '__main__':
    main()
