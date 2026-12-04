"""ISA v1+v2 executor in ONE shared light block (bank_size 1, D=256, 16 heads x 16, MLP x1). No clock input.

The machine clock lives in the slot tokens: the IR and ANS slots hold micro-state tokens (fetch, operand,
pending, write) and every slot runs the same block each pass. Routing is internal: a head's query depends
on the slot's own token and position row, and the readout (the only nonlinearity besides one GELU MLP)
picks the next token from own-token, row and written features. Data slots (registers, F, memory, stack)
gate their writes on what they read from IR/ANS, never on a pass index.

Micro-programs (passes per executed instruction; IR | ANS states after each pass):
  LOAD a b  3: OA_CP(a) | V(b)          -> W_CP | V(b)         -> I(i+1)        R_a marked DX, then written
  MOV  a b  3: OA_CP(a) | OBR(b)        -> W_CP | V(R_b)       -> I(i+1)
  LDI  a b  4: OA_LI(a) | OBM(b) -> PW | PTR(R_b) -> W_CP | V(M[R_b]) -> I(i+1)
  ADD/CMP/STI a b 3: OA_k(a) | OBR(b)   -> W_k | V(R_b)        -> I(i+1)        (F / MEM written from DX + V)
  JMP t 1: I(t) | I(t);  JZ t: taken 1 (as JMP), untaken 2: NOP | NOP -> I(i+1)
  CALL t 2: CN | I(t) -> I(t) | I(t) (stack frame pushes I(i+1));  RET 2: RT | RT -> I(top) (frame pops)
  HALT 2 (answer): HL | Q(q) -> HL | D(R_q)
IP latches IR's I-token; registers hold digits; F holds FL0/FL1; the stack holds return I-tokens or EMPTY.

Addressed reads: the ANS query digit (QREAD, v1 prompt / v2 prompt) and memory word y (PTR, v1 prompt / v2
scratch MEM rows that share v1's IP/IR/F position rows) use relative-position profiles on RoPE pairs 0-4 fitted
by fit_rel so one query ranks the right column in both layouts (worst margins in usage['fit_margins']).
Task gate: the ISA answer slot initialises to I(0) only when the slot before it is scratch (KPREV), so other
tasks' answer slots (prompt before them) stay free for their own circuits.
"""
import math

import numpy as np

from . import core
from .. import common as C
from ... import isa, vocab as V

L = core.Layout()


def tok(name, n=1):
    return L.vec(name, n, 'tok') if n > 1 else L.dim(name, 'tok')


def pos(name, n=1):
    return L.vec(name, n, 'pos') if n > 1 else L.dim(name, 'pos')


def wr(name, n=1):
    return L.vec(name, n, 'wr') if n > 1 else L.dim(name, 'wr')


# --- token features ---------------------------------------------------------------------------------
BOSF, EQF, GETF, EMPTYF, MASKF, FIX = (tok(n) for n in ('BOSF', 'EQF', 'GETF', 'EMPTYF', 'MASKF', 'FIX'))
VAL = tok('VAL', 10)  # value one-hot shared by every value-carrying family (family dim tells them apart)
FAM = {n: tok(n) for n in ('DIG', 'VF', 'DXF', 'PTRF', 'OBRF', 'OBMF', 'QF', 'FLF')}
OAK, OAV = tok('OAK', 5), tok('OAV', 6)  # operand-A class (CP LI AD CM ST) and register a (own code: DEST reads it)
LET, LVAL = tok('LET'), tok('LVAL', 10)
T_I, TI10, UI10, IPA = tok('T_I'), tok('TI10', 7), tok('UI10', 10), tok('IPA', 6)
SOLO = {n: tok(n) for n in ('W_CP', 'W_AD', 'W_CM', 'W_ST', 'PW', 'NOP', 'RT', 'HL', 'CN')}
PV = tok('PV', 10)  # PTR(y) value code (own dims: PTRREAD's query must not fire on other value tokens)

# --- position-row features (every scratch row = (POS + kind + two role features) / 2) -----------------
POS, K1, K2, K3 = pos('POS'), pos('K1'), pos('K2'), pos('K3')
AREG, AMEM, ASTK = pos('AREG', 6), pos('AMEM', 10), pos('ASTK', 4)
IPROW, IRROW, FROW, CTL = pos('IPROW'), pos('IRROW'), pos('FROW'), pos('CTL')
NR1, NR2, R3F = pos('NR1'), pos('NR2'), pos('R3F')
ROMKEY = pos('ROMKEY', 6)

# --- written features: attention outputs at EPS scale (MLP inputs only; the readout never sees them) ----
OPC, VA, VB = wr('OPC', 11), wr('VA', 7), wr('VB', 10)  # ROM op, field a (0..6), field b (0..9)
FLG, VALW = wr('FLG', 2), wr('VALW', 10)
IPAW, IPW, ACW, STW = wr('IPAW', 7), wr('IPW', 7), wr('ACW', 7), wr('STW', 6)  # [T_I, IPA x6] reads; STW: IPA
IRW, CNF, RTF, GANS = (wr(n) for n in ('IRW', 'CNF', 'RTF', 'GANS'))
KPREV = wr('KPREV')  # the slot one column back is scratch (kind 2): only the ISA answer slot sees this
GD, GCP, GAD, GCM, GST = (wr(n) for n in ('GD', 'GCP', 'GAD', 'GCM', 'GST'))
SY, SX, DXT = (wr(n) for n in ('SY', 'SX', 'DXT'))

SC = core.SC  # LN coefficient of a unit feature in a clean token (|E| = |P| = 1)
C2, C6, CR, C5 = SC / math.sqrt(2), SC / math.sqrt(6), SC / 2, SC / math.sqrt(5)  # 2-feature tok, I tok, scratch row, prompt row
EPS = .05
CW = EPS * SC  # LN value of a unit written feature
LAM, GAMMA, BETA = 10., 30., 40.  # MLP write gain, readout gain (R = GAMMA E), MLP slope
REL_W = (3, 2, 1, 1, 1)
OPS = isa.OPS  # LOAD MOV LDI ADD CMP JMP JZ HALT STI CALL RET
OP = {n: k for k, n in enumerate(OPS)}
CLASS = {'CP': 0, 'LI': 1, 'AD': 2, 'CM': 3, 'ST': 4}
OP_CLASS = {'LOAD': 'CP', 'MOV': 'CP', 'LDI': 'LI', 'ADD': 'AD', 'CMP': 'CM', 'STI': 'ST'}
W_OF = {'CP': 'W_CP', 'LI': 'PW', 'AD': 'W_AD', 'CM': 'W_CM', 'ST': 'W_ST'}
IPA_PERIOD = (4, 16, 64)


def e(*dims, w=None):
    v = np.zeros(core.LOGICAL)
    for k, d in enumerate(dims):
        v[d] += 1. if w is None else w[k]
    return v


def ipa(i):
    return np.array([f(2 * np.pi * i / p) for p in IPA_PERIOD for f in (math.cos, math.sin)])


def ivec(i):
    """Unnormalized feature vector of I(i)."""
    v = e(T_I, TI10[i // 10], UI10[i % 10])
    v[IPA] = ipa(i)
    return v


class Tok:
    """Machine-state token families, all from the THOUGHT range."""
    def __init__(self):
        free = iter(V.THOUGHT)

        def take(n):
            return [next(free) for _ in range(n)]
        self.D = list(V.DIGITS)
        self.I = take(64)
        self.OA = dict(zip([(k, a) for k in range(5) for a in range(6)], take(30)))
        self.S = dict(zip(SOLO, take(len(SOLO))))
        self.V, self.OBR, self.OBM, self.PTR, self.DX = take(10), take(6), take(6), take(10), take(10)
        self.FL, self.Q = take(2), take(6)
        self.used = next(free)  # first free THOUGHT id

    def names(self):
        out = {t: f'D{d}' for d, t in enumerate(self.D)}
        out.update({t: f'I{i}' for i, t in enumerate(self.I)})
        cls = {v: k for k, v in CLASS.items()}
        out.update({t: f'OA_{cls[k]}({a})' for (k, a), t in self.OA.items()})
        out.update({t: n for n, t in self.S.items()})
        for name in ('V', 'OBR', 'OBM', 'PTR', 'DX', 'FL', 'Q'):
            out.update({t: f'{name}{y}' for y, t in enumerate(getattr(self, name))})
        out.update({V.EMPTY: 'EMPTY', V.MASK: 'MASK', V.PAD: 'PAD'})
        return out


def embeddings(tk):
    E = np.zeros((V.size(), core.LOGICAL))
    E[:, FIX] = 1.

    def put(t, v):
        E[t] = v / np.linalg.norm(v)
    for t, f in ((V.BOS, BOSF), (V.EQ, EQF), (V.GET, GETF), (V.EMPTY, EMPTYF), (V.MASK, MASKF)):
        put(t, e(f))
    for d, t in enumerate(tk.D):
        put(t, e(FAM['DIG'], VAL[d]))
    for k, t in enumerate(V.LETTERS):
        put(t, e(LET, LVAL[k]))
    for i, t in enumerate(tk.I):
        put(t, ivec(i))
    for (k, a), t in tk.OA.items():
        put(t, e(OAK[k], OAV[a]))
    for n, t in tk.S.items():
        put(t, e(SOLO[n]))
    for name, fam in (('VF', tk.V), ('OBRF', tk.OBR), ('OBMF', tk.OBM), ('DXF', tk.DX), ('FLF', tk.FL), ('QF', tk.Q)):
        for y, t in enumerate(fam):
            put(t, e(FAM[name], VAL[y]))
    for y, t in enumerate(tk.PTR):
        put(t, e(FAM['PTRF'], PV[y]))
    return E


ROM_PAIRS = (7, 6, 5)
ROM_OMEGA = (2 * np.pi / 12, 2 * np.pi / 48, 2 * np.pi / 192)
ROM_W, ROM_AMP, P_HAT = (6., 1., 1.), 150., 150.


def scratch_roles(j):
    """Two role features of kind-2 row j (ISA layouts: v1 R0-5 IP IR F; v2 R0-5 MEM0-9 STK0-3 IP IR F)."""
    if j < 6:
        return AREG[j], NR1
    if j < 9:
        return AMEM[j - 6], (IPROW, IRROW, FROW)[j - 6]
    if j < 16:
        return AMEM[j - 6], NR1
    if j < 20:
        return ASTK[j - 16], NR1
    if j < 23:
        return (IPROW, IRROW, FROW)[j - 20], CTL
    return NR1, NR2


def positions():
    P = np.zeros((4 * core.SEG, core.LOGICAL))
    for kind in range(4):
        for j in range(core.SEG):
            r = kind * core.SEG + j
            if kind == 1:
                v = e(POS, K1)
                if 1 <= j <= 192:
                    for k, (f, om) in enumerate(zip(ROM_PAIRS, ROM_OMEGA)):
                        ang = om * (j - 1) - core.THETA[f] * j
                        v[ROMKEY[2 * k]], v[ROMKEY[2 * k + 1]] = math.cos(ang), math.sin(ang)
                else:
                    v[R3F] = math.sqrt(3)
                P[r] = v / math.sqrt(5)
            elif kind == 2:
                P[r] = e(POS, K2, *scratch_roles(j)) / 2
            elif kind == 3:
                P[r] = e(POS, K3, NR1, NR2) / 2
            else:
                P[r] = e(POS, NR1, NR2, R3F) / 2
    return P


# --- reference micro-state machine (the spec; no model code) ------------------------------------------

class Layout2:
    """Column indices of one ISA row (v1 or v2) from its slot kinds."""
    def __init__(self, kind_row):
        k = np.asarray(kind_row)
        s = np.flatnonzero(k == 2)
        self.v2 = len(s) == 6 + isa.WORKSPACE + 3
        self.reg = s[:6]
        self.mem = s[6:16] if self.v2 else s[:0]
        self.stk = s[16:20] if self.v2 else s[:0]
        self.ip, self.ir, self.f = s[-3], s[-2], s[-1]
        self.ans = int(np.flatnonzero(k == 3)[0])


def micro_trace(tokens_row, kind_row, tk, passes):
    """Expected token of every column after each pass (prompt columns repeat their token)."""
    lay = Layout2(kind_row)
    prompt = [int(t) for t, k in zip(tokens_row, kind_row) if k == 1]
    p = isa.decode(prompt)
    code = list(p.code)
    IT, D = tk.I, tk.D
    idx = {t: i for i, t in enumerate(IT)}
    dval = {t: d for d, t in enumerate(D)}
    s = np.array(tokens_row, dtype=np.int64).copy()
    s[np.asarray(kind_row) >= 2] = V.MASK
    out = []

    def op(i):
        return code[i] if i < len(code) else isa.Ins('HALT')

    def top(st):
        a, b = st[lay.stk[0]], st[lay.stk[2]]
        return idx[b] if b in idx else idx[a]
    for step in range(passes):
        n = s.copy()
        if step == 0:
            n[[lay.ip, lay.ir, lay.ans]] = IT[0]
            n[lay.f] = tk.FL[0]
            n[lay.reg] = [D[r] for r in p.regs]
            if lay.v2:
                n[lay.mem] = [D[m] for m in p.memory]
            n[lay.stk] = V.EMPTY
            s = n
            out.append(s.copy())
            continue
        ir, ans, ipt = s[lay.ir], s[lay.ans], s[lay.ip]
        ip = idx[ipt]
        dx = next(((j, tk.DX.index(s[c])) for j, c in enumerate(lay.reg) if s[c] in tk.DX), None)
        S = {v: k for k, v in tk.S.items()}
        # IR
        if ir in idx:
            ins = op(idx[ir])
            o = ins.op
            if o in OP_CLASS:
                n[lay.ir] = tk.OA[CLASS[OP_CLASS[o]], ins.a]
            elif o == 'JMP' or (o == 'JZ' and s[lay.f] == tk.FL[1]):
                n[lay.ir] = IT[ins.a]
            elif o == 'CALL':
                n[lay.ir] = tk.S['CN']
            elif o == 'JZ':
                n[lay.ir] = tk.S['NOP']
            elif o == 'HALT':
                n[lay.ir] = tk.S['HL']
            elif o == 'RET':
                n[lay.ir] = tk.S['RT']
        elif ir in tk.OA.values():
            k = next(k for (k, a), t in tk.OA.items() if t == ir)
            n[lay.ir] = tk.S[W_OF[{v: c for c, v in CLASS.items()}[k]]]
        elif S.get(ir) == 'PW':
            n[lay.ir] = tk.S['W_CP']
        elif S.get(ir) in ('W_CP', 'W_AD', 'W_CM', 'W_ST', 'NOP'):
            n[lay.ir] = IT[ip + 1]
        elif S.get(ir) == 'RT':
            n[lay.ir] = IT[top(s)]
        elif S.get(ir) == 'CN':
            n[lay.ir] = ans
        # ANS
        if ans in idx and S.get(ir) != 'CN':
            ins = op(idx[ans])
            o = ins.op
            if o == 'LOAD':
                n[lay.ans] = tk.V[ins.b]
            elif o in ('MOV', 'ADD', 'CMP', 'STI'):
                n[lay.ans] = tk.OBR[ins.b]
            elif o == 'LDI':
                n[lay.ans] = tk.OBM[ins.b]
            elif o in ('JMP', 'CALL') or (o == 'JZ' and s[lay.f] == tk.FL[1]):
                n[lay.ans] = IT[ins.a]
            elif o == 'JZ':
                n[lay.ans] = tk.S['NOP']
            elif o == 'HALT':
                n[lay.ans] = tk.Q[p.query]
            elif o == 'RET':
                n[lay.ans] = tk.S['RT']
        elif ans in tk.OBR:
            n[lay.ans] = tk.V[_reg_value(s, lay, tk, tk.OBR.index(ans))]
        elif ans in tk.OBM:
            n[lay.ans] = tk.PTR[_reg_value(s, lay, tk, tk.OBM.index(ans))]
        elif ans in tk.PTR:
            y = tk.PTR.index(ans)
            m = dval[s[lay.mem[y]]] if lay.v2 else p.memory[y]
            n[lay.ans] = tk.V[m]
        elif ans in tk.V and S.get(ir) in ('W_CP', 'W_AD', 'W_CM', 'W_ST'):
            n[lay.ans] = IT[ip + 1]
        elif S.get(ans) == 'NOP':
            n[lay.ans] = IT[ip + 1]
        elif S.get(ans) == 'RT':
            n[lay.ans] = IT[top(s)]
        elif ans in tk.Q:
            n[lay.ans] = D[_reg_value(s, lay, tk, tk.Q.index(ans))]
        # IP
        if ir in idx:
            n[lay.ip] = ir
        # registers
        y = tk.V.index(ans) if ans in tk.V else None
        for j, c in enumerate(lay.reg):
            if ir in tk.OA.values() and next(a for (k, a), t in tk.OA.items() if t == ir) == j and s[c] in dval:
                n[c] = tk.DX[dval[s[c]]]
            elif s[c] in tk.DX:
                x = tk.DX.index(s[c])
                if S.get(ir) == 'W_CP' and y is not None:
                    n[c] = D[y]
                elif S.get(ir) == 'W_AD' and y is not None:
                    n[c] = D[(x + y) % 10]
                elif S.get(ir) in ('W_CM', 'W_ST'):
                    n[c] = D[x]
        # F
        if dx is not None and y is not None and S.get(ir) in ('W_AD', 'W_CM'):
            x = dx[1]
            n[lay.f] = tk.FL[int(x + y >= 10) if S.get(ir) == 'W_AD' else int(x == y)]
        # memory
        if dx is not None and y is not None and S.get(ir) == 'W_ST':
            n[lay.mem[dx[1]]] = D[y]
        # stack: frame 0 = stk[0], frame 1 = stk[2]
        if lay.v2:
            f0, f1 = s[lay.stk[0]], s[lay.stk[2]]
            if S.get(ir) == 'CN':
                if f0 == V.EMPTY:
                    n[lay.stk[0]] = IT[ip + 1]
                elif f1 == V.EMPTY:
                    n[lay.stk[2]] = IT[ip + 1]
            if S.get(ir) == 'RT':
                if f1 != V.EMPTY:
                    n[lay.stk[2]] = V.EMPTY
                else:
                    n[lay.stk[0]] = V.EMPTY
        s = n
        out.append(s.copy())
    return np.stack(out), lay


def _reg_value(s, lay, tk, j):
    t = s[lay.reg[j]]
    return tk.D.index(t) if t in tk.D else tk.DX.index(t)


# --- weight writer -----------------------------------------------------------------------------------

def code(x):
    """Content code on near-invariant RoPE pairs 5 and 6: self-match 2, any other value <= 0.5."""
    a, b = 2 * np.pi * x / 10, 6 * np.pi * x / 10
    return {5: math.cos(a), 13: math.sin(a), 6: math.cos(b), 14: math.sin(b)}


def code_bonus(y, z, score):
    """Score of a qcode(y, score) query on a kcode(z) key."""
    a = 2 * np.pi * (y - z) / 10
    return score / 2 * (math.cos(a) + math.cos(3 * a))


DMAX = 250  # farthest key a fitted relative query must rank (ISA L <= 64: ANS - BOS <= 237)
Q_BETA, Q_AMP, P_DIG, P_CODE, P_AMP, P_NULL = 80., 120., 40., 80., 80., 30.


def fit_rel(cases, amp, iters=2500):
    """Relative query profiles s(D) = sum_f a_f cos(theta_f D) + b_f sin(theta_f D) on pairs 0..4 (logits).

    cases[b] = [(t, bonus), ...]: in each layout the key at distance t must beat every other distance D by the
    largest margin, where bonus[D] is the score the slot at D gets from other dims (index DMAX + 1 = BOS, which
    has no relative key). Soft-min margin ascent with a per-pair amplitude bound; deterministic (zero init,
    float64). Returns coefficients [b, 10] and the exact worst margin per profile.
    """
    import torch
    D = np.arange(DMAX + 1)
    th = core.THETA[:5]
    basis = np.concatenate([np.cos(np.outer(D, th)), np.sin(np.outer(D, th)), ], 1)
    B = torch.tensor(np.concatenate([basis, np.zeros((1, 10))]))
    tgt = torch.tensor([[t for t, _ in cs] for cs in cases])  # [b, c]
    bon = torch.tensor(np.array([[bn for _, bn in cs] for cs in cases]))  # [b, c, D+1]
    own = torch.zeros(bon.shape, dtype=torch.bool).scatter_(2, tgt[..., None], True)
    p = torch.zeros(len(cases), 10, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([p], lr=1.)

    def margins():
        s = (p @ B.T)[:, None, :] + bon  # [b, c, D+1]
        return s.gather(2, tgt[..., None]) - s
    for it in range(iters):
        tau = 4. * (0.02 / 4.) ** (it / iters)
        m = margins().masked_fill(own, float('inf')).flatten(1)
        loss = (tau * torch.logsumexp(-m / tau, 1)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            r = torch.sqrt(p[:, :5] ** 2 + p[:, 5:] ** 2).clamp(min=1e-9)
            k = (amp / r).clamp(max=1.)
            p[:, :5] *= k
            p[:, 5:] *= k
    with torch.no_grad():
        worst = margins().masked_fill(own, float('inf')).flatten(1).min(1).values
    return p.detach().numpy(), worst.numpy()


def qread_cases():
    """ANS holding I(i) reads the query digit q: v1 at 11, v2 at 25; prompt rows (K1) get Q_BETA on pair 5."""
    D = np.arange(DMAX + 1)
    k1 = Q_BETA * np.cos(D * core.THETA[5])
    return [(11, np.append(np.where(D >= 10, k1, 0.), 0.)), (25, np.append(np.where(D >= 24, k1, 0.), 0.))]


def ptr_cases(y):
    """ANS holding PTR(y) reads memory y: v1 prompt memory at 29 - y, v2 scratch MEM_y at 17 - y (+ code)."""
    D = np.arange(DMAX + 1)
    b1 = np.where(D >= 4, P_DIG, 0.)  # worst case: every register / prompt slot holds a digit
    for z, d in ((0, 3), (1, 2), (2, 1)):  # v1 IP/IR/F rows share the MEM0..2 position features
        b1[d] += code_bonus(y, z, P_CODE)
    b2 = np.where(D >= 8, P_DIG, 0.)
    for z in range(10):
        b2[17 - z] += code_bonus(y, z, P_CODE)
    return [(29 - y, np.append(b1, 0.)), (17 - y, np.append(b2, 0.))]


class Writer:
    """Direct logical weights of the shared block. Scores are in logits (SDPA divides q.k by 4)."""
    def __init__(self, net):
        self.n, self.chans, self.groups = net, {}, {}

    def head(self, name):
        h = len(self.n.heads)
        if h == core.HEADS:
            raise ValueError('out of heads')
        self.n.heads.append(name)
        self.chans[h] = 0
        return h

    def rel(self, h, qdim, qcoef, delta, peak):
        """Query feature -> read the key `delta` columns before the query; peak score `peak`, +-1 margin .185 peak."""
        self.n.Q[h, :, qdim] += (peak / 2) * C.rel_query(delta, REL_W) / qcoef
        self.relkey(h)

    def prof(self, h, qdim, qcoef, p):
        """Query feature -> fitted relative profile s(D) = sum_f p_f cos(theta_f D) + p_{5+f} sin(theta_f D)."""
        self.n.Q[h, :5, qdim] += 4 * p[:5] / qcoef
        self.n.Q[h, 8:13, qdim] -= 4 * p[5:] / qcoef
        self.relkey(h)

    def relkey(self, h):
        self.n.Kc[h, :5] = 1.
        self.n.K[h, :5, BOSF] = -1. / SC  # BOS carries no relative key (it is the null)

    def det(self, h, d, qdim, qcoef, score):
        """Query feature -> detector dim d (score `score` against a unit key on d)."""
        self.n.Q[h, d, qdim] += 4 * score / qcoef

    def key(self, h, d, kdim, kcoef, w=1.):
        self.n.K[h, d, kdim] += w / kcoef

    def qcode(self, h, qdim, qcoef, x, score):
        """Content query: `score` logits on a matching key code (<= score / 4 on any other)."""
        for d, v in code(x).items():
            self.n.Q[h, d, qdim] += 2 * score * v / qcoef

    def kcode(self, h, kdim, kcoef, x):
        for d, v in code(x).items():
            self.n.K[h, d, kdim] += v / kcoef

    def null(self, h, d, score):
        self.n.K[h, d, BOSF] += 1. / SC
        self.n.Qc[h, d] += 4. * score

    def chan(self, h, out, srcs):
        c = self.chans[h]
        if c == core.HEAD:
            raise ValueError(f'{self.n.heads[h]}: out of value channels')
        self.chans[h] += 1
        for dim, coef, w in srcs:
            self.n.Vv[h, c, dim] += w / coef
        self.n.O[:, h, c] = out

    # MLP. Pre-activations use POS (1/2 in every writable row) as the bias, so thresholds are LN-scale free.
    def ramp(self, terms, bias, out, group):
        """GELU(BETA (sum_k w_k [feature_k] + bias)) * out / BETA, features in natural units."""
        u = self.n.unit(group)
        for dim, coef, w in terms:
            self.n.W1[u, dim] += BETA * w / coef
        self.n.W1[u, POS] += BETA * bias / CR
        self.n.W2[:, u] += out / BETA
        self.groups[group] = self.groups.get(group, 0) + 1
        return u

    def unit(self, conds, need, out, group):
        """AND gate: fires `out` when sum_k w_k [feature_k] reaches `need` (one missing unit condition: off)."""
        return self.ramp(conds, .5 - need, 2 * out, group)

    def copy(self, src, out, gate, need, group, M=4., off=1.5):
        """Gated copy of EPS-scale values in [-1, 1] at dims `src` to LAM x values at dims `out`."""
        g = [(d, c, M * w) for d, c, w in gate]
        for sdim, odim in zip(src, out):
            self.ramp([(sdim, CW, 1.)] + g, off - M * need, LAM * e(odim), group)
        self.ramp(g, off - M * need, -LAM * e(*out), group)


def tri(v, m):
    return {v - 1: 1., v: -2., v + 1: 1.}.get(m, 0.)


def owns(fam, w=1.):
    """Condition: the slot's own token has family feature `fam` (LN value by family)."""
    coef = {T_I: C6}.get(fam, SC if fam in SOLO.values() or fam in (EMPTYF, MASKF) else C2)
    return (fam, coef, w)


def row(dim, w=1.):
    return (dim, CR, w)


def wf(dim, w=1.):
    return (dim, CW, w)


_PROF = {}


def profiles():
    """Fitted relative queries (cached): QREAD (v1 / v2 query digit) and PTR(y) (v1 / v2 memory y)."""
    if not _PROF:
        qp, qm = fit_rel([qread_cases()], Q_AMP)
        pp, pm = fit_rel([ptr_cases(y) for y in range(10)], P_AMP)
        _PROF.update(qread=qp[0], ptr=pp, margins=dict(qread=round(float(qm[0]), 2), ptr=round(float(pm.min()), 2)))
    return _PROF


def make_heads(W, fixed_profiles=None):
    # The compact builder inherits these two address profiles from the pinned parent.
    p = profiles() if fixed_profiles is None else fixed_profiles
    QREAD_P, PTR_P = p['qread'], p['ptr']
    h = W.head('ROMOP')  # I(i) holders read ROM field 0; ROMA, ROMB fields 1, 2 (absolute address via IPA)
    rom_heads = [h, W.head('ROMA'), W.head('ROMB')]
    for field, h in enumerate(rom_heads):
        for k, (f, om, w) in enumerate(zip(ROM_PAIRS, ROM_OMEGA, ROM_W)):
            phi = om * field - core.THETA[f] * P_HAT
            s, a, b = ROM_AMP * w / C6, IPA[2 * k], IPA[2 * k + 1]
            W.n.Q[h, f, a] += s * math.cos(phi)
            W.n.Q[h, f, b] -= s * math.sin(phi)
            W.n.Q[h, f + 8, a] += s * math.sin(phi)
            W.n.Q[h, f + 8, b] += s * math.cos(phi)
            W.n.K[h, f, ROMKEY[2 * k]] = 1. / C5
            W.n.K[h, f + 8, ROMKEY[2 * k + 1]] = 1. / C5
    h = rom_heads[0]
    for k in range(8):
        W.chan(h, EPS * e(OPC[k]), [(LVAL[k], C2, 1.)])
    for d in range(3):
        W.chan(h, EPS * e(OPC[8 + d]), [(VAL[d], C2, 1.)])
    for d in range(7):
        W.chan(rom_heads[1], EPS * e(VA[d]), [(VAL[d], C2, 1.)])
    for d in range(10):
        W.chan(rom_heads[2], EPS * e(VB[d]), [(VAL[d], C2, 1.)])

    h = W.head('NB')  # IR -> F, ANS -> F (flag); IP -> IR (latch); STK0/STK2 -> IR (CN / RT)
    for q, d in ((IRROW, -1), (K3, 1), (IPROW, -1), (ASTK[0], -5), (ASTK[2], -3)):
        W.rel(h, q, CR, d, 160.)
    for y in range(2):
        W.chan(h, EPS * e(FLG[y]), [(VAL[y], C2, 1.)])
    W.chan(h, EPS * e(IPW[0]), [(T_I, C6, 1.)])
    for c in range(6):
        W.chan(h, EPS * e(IPW[1 + c]), [(IPA[c], C6, 1.)])
    W.chan(h, EPS * e(CNF), [(SOLO['CN'], SC, 1.)])
    W.chan(h, EPS * e(RTF), [(SOLO['RT'], SC, 1.)])
    W.chan(h, EPS * e(KPREV), [(K2, CR, 1.)])

    h = W.head('INC')  # IR, ANS, STK0, STK2 read IP and rotate its address code by one instruction
    for q, d in ((IRROW, 1), (K3, 3), (ASTK[0], -4), (ASTK[2], -2)):
        W.rel(h, q, CR, d, 160.)
    W.chan(h, EPS * e(IPAW[0]), [(T_I, C6, 1.)])
    for k, p in enumerate(IPA_PERIOD):
        a, ca, sa = 2 * np.pi / p, IPA[2 * k], IPA[2 * k + 1]
        oc, os_ = IPAW[1 + 2 * k], IPAW[2 + 2 * k]
        W.chan(h, EPS * (math.cos(a) * e(oc) + math.sin(a) * e(os_)), [(ca, C6, 1.)])
        W.chan(h, EPS * (-math.sin(a) * e(oc) + math.cos(a) * e(os_)), [(sa, C6, 1.)])

    h = W.head('XCH')  # IR -> ANS (CALL target copy); ANS -> IR (W / CN state); rows 6-8/20-22 -> ANS (role);
    for q, d in ((IRROW, -2), (IPROW, -3), (FROW, -1), (K3, 2), (ASTK[0], -2), (ASTK[2], 2)):  # STK0 <-> STK2
        W.rel(h, q, CR, d, 160.)
    W.chan(h, EPS * e(ACW[0]), [(T_I, C6, 1.)])
    for c in range(6):
        W.chan(h, EPS * e(ACW[1 + c]), [(IPA[c], C6, 1.)])
    W.chan(h, EPS * e(GANS), [(K3, CR, 1.)])
    W.chan(h, EPS * e(IRW), [(SOLO[n], SC, 1.) for n in ('W_CP', 'W_AD', 'W_CM', 'W_ST')])
    W.chan(h, EPS * e(CNF), [(SOLO['CN'], SC, 1.)])

    h = W.head('REGSTK')  # VAL(b) holders read register b (content); RT holders read the stack top
    for b in range(10):
        W.qcode(h, VAL[b], C2, b, 30.)
    for j in range(6):
        W.kcode(h, AREG[j], CR, j)
    W.det(h, 7, SOLO['RT'], SC, 30.)  # top: STK2 if occupied (75), else STK0 (60); empty STK2 45, other I 30
    W.key(h, 7, T_I, C6)
    W.key(h, 7, ASTK[0], CR)
    W.key(h, 7, ASTK[2], CR, 1.5)
    W.null(h, 15, 15.)  # no VAL / RT query (or register code >= 6): BOS, so VALW stays clean
    for d in range(10):
        W.chan(h, EPS * e(VALW[d]), [(VAL[d], C2, 1.)])
    for c in range(6):
        W.chan(h, EPS * e(STW[c]), [(IPA[c], C6, 1.)])

    h = W.head('PTR')  # PTR(y) holders read memory y: v1 prompt memory at 29-y, v2 MEM_y at 17-y (+ code, digit)
    for y in range(10):
        W.prof(h, PV[y], C2, PTR_P[y])
        W.qcode(h, PV[y], C2, y, P_CODE)
        W.det(h, 15, PV[y], C2, P_DIG)
        W.kcode(h, AMEM[y], CR, y)
    W.key(h, 15, FAM['DIG'], C2)
    W.null(h, 7, P_NULL)
    for d in range(10):
        W.chan(h, EPS * e(VALW[d]), [(VAL[d], C2, 1.)])

    h = W.head('DEST')  # registers read IR's OA(k, j) (content) or W token; F and memory read IR's W token
    for j in range(6):
        W.qcode(h, AREG[j], CR, j, 50.)
        W.det(h, 7, AREG[j], CR, 40.)
    W.det(h, 7, FROW, CR, 40.)
    for m in range(10):
        W.det(h, 7, AMEM[m], CR, 40.)
    for a in range(6):
        W.kcode(h, OAV[a], C2, a)
    for n in ('W_CP', 'W_AD', 'W_CM', 'W_ST'):
        W.key(h, 7, SOLO[n], SC)
    W.null(h, 15, 25.)
    W.chan(h, EPS * e(GD), [(OAK[k], C2, 1.) for k in range(5)])
    for n, g in (('W_CP', GCP), ('W_AD', GAD), ('W_CM', GCM), ('W_ST', GST)):
        W.chan(h, EPS * e(g), [(SOLO[n], SC, 1.)])

    h = W.head('VDI')  # data slots read ANS's V(y); at init (MASK) registers / memory read their prompt digit;
    for f in ('DIG', 'DXF', 'FLF'):  # I holders read the query digit q (fitted v1/v2 profile + prompt bonus)
        W.det(h, 7, FAM[f], C2, 175.)  # beats the null (105) under INITCP's row-rel sidelobe (>= -45)
    W.key(h, 7, K3, CR)
    for j in range(6):
        W.rel(h, AREG[j], CR, 9, 90.)
    for m in range(10):
        W.rel(h, AMEM[m], CR, 26, 90.)
    W.det(h, 15, MASKF, SC, 40.)
    W.key(h, 15, FAM['DIG'], C2)
    W.prof(h, T_I, C6, QREAD_P)
    W.det(h, 5, T_I, C6, Q_BETA)
    W.key(h, 5, K1, C5)
    W.null(h, 6, 105.)
    W.chan(h, EPS * e(SY), [(VAL[y], C2, float(y)) for y in range(10)])
    for d in range(10):
        W.chan(h, EPS * e(VALW[d]), [(VAL[d], C2, 1.)])

    h = W.head('DXR')  # F (FL holder) reads the DX register; memory m reads it only if its value is m
    W.det(h, 15, FAM['FLF'], C2, 90.)  # FL token, not FROW: v2 MEM2 shares v1 F's row
    for m in range(10):
        W.qcode(h, AMEM[m], CR, m, 48.)
        W.det(h, 15, AMEM[m], CR, 36.)
    W.key(h, 15, FAM['DXF'], C2)
    for x in range(10):
        W.kcode(h, VAL[x], C2, x)
    W.null(h, 7, 66.)
    W.chan(h, EPS * e(SX), [(VAL[x], C2, float(x)) for x in range(10)])
    W.chan(h, EPS * e(DXT), [(FAM['DXF'], C2, 1.)])


def make_mlp(W):
    S, F = SOLO, FAM
    regops = ('LOAD', 'MOV', 'LDI', 'ADD', 'CMP', 'STI')

    def opc(*names, w=1.):
        return [wf(OPC[OP[n]], w) for n in names]

    def gate(conds, need, M=32.):
        return [(d, c, M * w) for d, c, w in conds], -M * need
    J = opc('JMP', w=2.) + opc('JZ') + [wf(FLG[1])]  # >= 2 iff the jump is taken
    # init: every writable slot holds MASK on pass 1
    W.unit([owns(MASKF), row(IPROW), row(IRROW), wf(GANS)], 3, LAM * ivec(0), 'init')
    W.unit([owns(MASKF), row(K3), wf(KPREV)], 3, LAM * ivec(0), 'init')  # ANS: F precedes it (task gate)
    W.unit([owns(MASKF), row(FROW), wf(GANS)], 3, LAM * e(F['FLF'], VAL[0]), 'init')
    W.unit([owns(MASKF)] + [row(a) for a in ASTK], 2, LAM * e(EMPTYF), 'init')
    for d in range(10):
        W.unit([owns(MASKF, 4.)] + [row(a) for a in AREG] + [row(a) for a in AMEM] + [wf(GANS, -2.), wf(VALW[d])],
               6, LAM * e(F['DIG'], VAL[d]), 'init')  # MASK dominant: VALW is busy at data slots later
    # IR: fetch I(i) -> OA(k, a) | I(t) | CN | NOP | HL | RT; micro-steps OA -> W, PW -> W_CP; W/NOP -> I(ip+1)
    ir = [owns(T_I, 2.), row(IRROW, 2.)]  # who-conditions outweigh any op/flag sum (JC reaches 3)
    for cls, k in CLASS.items():
        W.unit(ir + opc(*[o for o, c in OP_CLASS.items() if c == cls]), 5, LAM * e(OAK[k]), 'IR fetch')
        W.unit([owns(OAK[k]), row(IRROW)], 2, LAM * e(S[W_OF[cls]]), 'IR micro')
    for a in range(6):
        W.unit(ir + opc(*regops) + [wf(VA[a])], 6, LAM * e(OAV[a]), 'IR fetch')
    W.unit(ir + J, 6, LAM * e(T_I), 'IR jump')
    for a in range(7):
        W.unit(ir + J + [wf(VA[a])], 7, LAM * e(TI10[a]), 'IR jump')
    for b in range(10):
        W.unit(ir + J + [wf(VB[b])], 7, LAM * e(UI10[b]), 'IR jump')
    W.unit(ir + opc('CALL'), 5, LAM * e(S['CN']), 'IR fetch')
    W.unit(ir + opc('JZ') + [wf(FLG[0])], 6, LAM * e(S['NOP']), 'IR fetch')
    W.unit(ir + opc('HALT'), 5, LAM * e(S['HL']), 'IR fetch')
    W.unit(ir + opc('RET'), 5, LAM * e(S['RT']), 'IR fetch')
    W.unit([owns(S['PW']), row(IRROW)], 2, LAM * e(S['W_CP']), 'IR micro')
    g = [owns(S[n]) for n in ('W_CP', 'W_AD', 'W_CM', 'W_ST', 'NOP')] + [row(IRROW)]
    W.unit(g, 2, LAM * e(T_I), 'IR next')
    W.copy(IPAW[1:], IPA, g, 2, 'IR next')
    g = [owns(S['CN']), row(IRROW)]  # CALL: take ANS's I(t)
    W.unit(g, 2, LAM * e(T_I), 'IR call')
    W.copy(ACW[1:], IPA, g, 2, 'IR call')
    g = [owns(S['RT']), row(IRROW), row(K3)]  # RET (IR and ANS): take the stack top
    W.unit(g, 2, LAM * e(T_I), 'ret')
    W.copy(STW, IPA, g, 2, 'ret')
    # ANS: fetch (held while IR = CN) -> V(b) | OBR(b) | OBM(b) | I(t) | NOP | Q(q) | RT
    an = [owns(T_I, 2.), row(K3, 2.), wf(CNF, -4.)]
    for fam, ops in (('VF', ('LOAD',)), ('OBRF', ('MOV', 'ADD', 'CMP', 'STI')), ('OBMF', ('LDI',)), ('QF', ('HALT',))):
        W.unit(an + opc(*ops), 5, LAM * e(F[fam]), 'ANS fetch')
    W.unit(an + opc('RET'), 5, LAM * e(S['RT']), 'ANS fetch')
    W.unit(an + opc('JZ') + [wf(FLG[0])], 6, LAM * e(S['NOP']), 'ANS fetch')
    for b in range(10):
        W.unit(an + opc(*regops) + [wf(VB[b])], 6, LAM * e(VAL[b]), 'ANS fetch')
    for q in range(6):
        W.unit(an + opc('HALT') + [wf(VALW[q])], 6, LAM * e(VAL[q]), 'ANS fetch')
    JC = J + opc('CALL', w=2.)
    W.unit(an + JC, 6, LAM * e(T_I), 'ANS jump')
    for a in range(7):
        W.unit(an + JC + [wf(VA[a])], 7, LAM * e(TI10[a]), 'ANS jump')
    for b in range(10):
        W.unit(an + JC + [wf(VB[b])], 7, LAM * e(UI10[b]), 'ANS jump')
    # ANS: operand reads OBR(b) -> V(R_b), OBM(b) -> PTR(R_b), PTR(y) -> V(M_y), Q(q) -> D(R_q)
    for y in range(10):
        W.unit([owns(F['OBRF']), owns(F['QF']), owns(F['PTRF']), row(K3), wf(VALW[y])], 3, LAM * e(VAL[y]), 'ANS operand')
        W.unit([owns(F['OBMF']), row(K3), wf(VALW[y])], 3, LAM * e(PV[y]), 'ANS operand')
    W.unit([owns(F['OBRF']), owns(F['PTRF']), row(K3)], 2, LAM * e(F['VF']), 'ANS operand')
    W.unit([owns(F['OBMF']), row(K3)], 2, LAM * e(F['PTRF']), 'ANS operand')
    W.unit([owns(F['QF']), row(K3)], 2, LAM * e(F['DIG']), 'ANS operand')
    g = [row(K3), owns(F['VF']), wf(IRW), owns(S['NOP'], 2.)]  # V(y) once IR writes back, or NOP -> I(ip+1)
    W.unit(g, 3, LAM * e(T_I), 'ANS next')
    W.copy(IPAW[1:], IPA, g, 3, 'ANS next')
    # IP latches IR's I-token
    g = [owns(T_I), row(IPROW), wf(IPW[0])]
    W.unit(g, 3, LAM * e(T_I), 'IP')
    W.copy(IPW[1:], IPA, g, 3, 'IP')
    # F: ADD -> carry, CMP -> equal
    fg = [owns(F['FLF']), row(FROW)]
    one = LAM * (e(VAL[1]) - e(VAL[0]))
    W.unit(fg + [wf(GAD), wf(GCM)], 3, LAM * e(F['FLF'], VAL[0]), 'F')
    ga, ba = gate(fg + [wf(GAD)], 3)
    W.ramp([wf(SX), wf(SY)] + ga, ba - 9, one, 'F')
    W.ramp([wf(SX), wf(SY)] + ga, ba - 10, -one, 'F')
    gc, bc = gate(fg + [wf(GCM)], 3)
    for m, w in ((-1, 1.), (0, -2.), (1, 1.)):
        W.ramp([wf(SX), wf(SY, -1.)] + gc, bc - m, w * one, 'F')
    # registers: D(x) -> DX(x) when IR = OA(., j); DX(x) -> D(y) | D((x+y)%10) | D(x) on W_CP | W_AD | W_CM, W_ST
    rg = [row(a) for a in AREG]
    W.unit([owns(F['DIG'])] + rg + [wf(GD)], 3, LAM * (e(F['DXF']) - e(F['DIG'])), 'reg')
    W.unit([owns(F['DXF'])] + rg + [wf(GCP), wf(GAD), wf(GCM), wf(GST)], 3, LAM * (e(F['DIG']) - e(F['DXF'])), 'reg')
    gc, bc = gate([owns(F['DXF'])] + rg + [wf(GCP)], 3)
    for m in range(-1, 11):
        W.ramp([wf(SY)] + gc, bc - m, LAM * sum(tri(v, m) * e(VAL[v]) for v in range(10)), 'reg copy')
    ga, ba = gate([owns(F['DXF'])] + rg + [wf(GAD)], 3)
    own_x = [(VAL[d], C2, float(d)) for d in range(10)]
    for m in range(-1, 20):
        W.ramp(own_x + [wf(SY)] + ga, ba - m, LAM * sum(tri(v, m) * e(VAL[v % 10]) for v in range(19)), 'reg add')
    # memory (v2): STI writes M[x] <- y where the DX register holds x
    mg = [owns(F['DIG'])] + [row(a) for a in AMEM] + [wf(GST), wf(DXT)]
    W.unit(mg, 4, LAM * e(F['DIG']), 'mem')
    gm, bm = gate(mg, 4)
    for m in range(-1, 11):
        W.ramp([wf(SY)] + gm, bm - m, LAM * sum(tri(v, m) * e(VAL[v]) for v in range(10)), 'mem')
    # stack (v2): frame 0 = STK0, frame 1 = STK2; push I(ip+1) on IR = CN, pop on IR = RT
    occ = ACW[0]  # XCH: each frame reads the other frame's T_I
    g = [owns(EMPTYF), wf(CNF), row(ASTK[0], 2.), row(ASTK[2]), wf(occ)]
    W.unit(g, 4, LAM * e(T_I), 'stack')
    W.copy(IPAW[1:], IPA, g, 4, 'stack')
    W.unit([owns(T_I), wf(RTF), row(ASTK[2])], 3, LAM * (e(EMPTYF) - e(T_I)), 'stack')
    W.unit([owns(T_I), wf(RTF), row(ASTK[0]), wf(occ, -1.)], 3, LAM * (e(EMPTYF) - e(T_I)), 'stack')


def build(mult=1, depth=16, settle=192):
    tk = Tok()
    n = core.Net(mult=mult, depth=depth)
    n.E, n.P = embeddings(tk), positions()
    n.R = GAMMA * n.E
    W = Writer(n)
    make_heads(W)
    make_mlp(W)
    m = n.build()
    m.train_streams = [{'isa': dict(length=16, registers=6, min_steps=1, max_steps=16, isa_ops='v2'), 'isa_settle': settle}]
    m.usage = usage(n, W)
    return m, tk


def usage(n, W):
    """Heads, value channels, MLP units, residual dims and the fitted reads' worst margins."""
    return dict(heads=list(n.heads), channels={n.heads[h]: c for h, c in W.chans.items()}, units=n.units,
                unit_groups=dict(W.groups), dims=L.used(), fit_margins=profiles()['margins'])


def roles(lay):
    out = {int(c): f'R{j}' for j, c in enumerate(lay.reg)}
    out.update({int(c): f'M{y}' for y, c in enumerate(lay.mem)})
    out.update({int(c): f'S{k}' for k, c in enumerate(lay.stk)})
    out.update({int(lay.ip): 'IP', int(lay.ir): 'IR', int(lay.f): 'F', lay.ans: 'ANS'})
    return out


def isa_batch(n, steps, length, ops, split='val', seed=0):
    from ... import tasks
    cfg = isa.Config(length=length, registers=6, min_steps=1, max_steps=max(steps, 1), isa_ops=ops)
    spec = tasks.isa_bin(steps, length, 6, ops)
    return tasks.make_batch('isa', n, rng=np.random.default_rng(seed), split=split, max_len=spec.length,
                            bin_weights={spec.name: 1}, isa_config=cfg, isa_trace=True)


def check(model, tk, batch, passes):
    """Per-pass argmax of every writable slot against micro_trace: first divergence per row, worst logit gap."""
    import torch
    from ...trainer import tensors
    tokens, kind, _ = tensors(batch, model.config, 'cpu')
    names = tk.names()
    with torch.inference_mode():
        trace = model(tokens, kind, passes=passes, epsilon=0., eta=0., temperature=1.,
                      extrapolate=passes > model.config.depth, stream=True)
        preds, gaps = [], []
        wmask = kind >= 2
        for st in trace:
            preds.append(st.logp.argmax(-1).numpy())
            top = st.logp[wmask].topk(2, dim=-1).values
            gaps.append(float((top[:, 0] - top[:, 1]).min()))
    preds = np.stack(preds, 1)  # [B, passes, L]
    bad, first = 0, []
    for r in range(len(tokens)):
        exp, lay = micro_trace(tokens[r].numpy(), kind[r].numpy(), tk, passes)
        w = np.flatnonzero(kind[r].numpy() >= 2)
        diff = np.argwhere(preds[r][:, w] != exp[:, w])
        if len(diff):
            bad += 1
            p, c = diff[0]
            col = int(w[c])
            first.append((int(p), roles(lay)[col], names.get(int(exp[p, col]), int(exp[p, col])),
                          names.get(int(preds[r][p, col]), int(preds[r][p, col]))))
    return dict(rows=len(tokens), bad=bad, min_gap=round(min(gaps), 2), first=first[:6])
