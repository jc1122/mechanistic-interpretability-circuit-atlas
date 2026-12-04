"""Joint three-pass in-context tables. Same 600-cell two-hot / intersection as ../tables.py.

Two 16-channel banks per operand vote over 32 colours. Colour the (key-a,key-b) intervals
of both strides together: overlapping intervals share a colour; inside either format every
record has a different colour. Consequently *one* value matrix works for both alphabets and
for both sides of the lookup. A rho token uncolours the winning record and addresses its value.
No codebook product is stored. The very same heads intersect the two digits of a chase key.
"""
import numpy as np

from .general_compiler import ONE, MASK, J, logit, pos, token
from . import core
from .general import relative, address
from .. import common as C
from ... import vocab as V, tasks as T

N = 32
A3, B3, A4, B4 = V.THOUGHT[:120], V.S5, V.THOUGHT[120:130], V.THOUGHT[130:140]
TAU_IDS = set((*A3, *B3, *A4, *B4))
RHO = [V.THOUGHT[140+k*N:140+(k+1)*N] for k in range(3)]
ALPHA = dict(zip(T.TABLE_TASKS, (V.S5, V.Z60, V.DIGITS), strict=True))


def colours():
    # Stride >=3 on each side: an interval cannot overlap two from the other side.
    a3, a4 = 1+3*np.arange(N), 1+4*np.arange(N)
    mapping = [next((r for r, p in enumerate(a3) if abs(p-q) <= 1), None) for q in a4]
    used = [i for i in mapping if i is not None]
    assert len(set(used)) == len(used)
    free = iter(sorted(set(range(N))-set(used)))
    c4 = [next(free) if r is None else r for r in mapping]
    by_col = np.full(core.SEG, -1)
    for i, j in enumerate(a3):
        by_col[j:j+2] = i
    for col, j in zip(c4, a4, strict=True):
        assert all(v in (-1, col) for v in by_col[j:j+2])
        by_col[j:j+2] = col
    return by_col, [list(range(N)), c4, c4]


def install(c, gates, sched, *, share_scan=False):
    c.owner = 'tables'
    code = C.code4(120)
    inputs = [sum(token(ids, code[:len(ids), i]) for ids in ALPHA.values()) for i in range(4)]
    qa, qb = [relative(c, name, d+J) for name, d in [('query A', 3), ('query B', 2)]]
    got = [[h.read(f) for f in inputs] for h in (qa, qb)]
    for fmt, a, b in [(3, A3, B3), (4, A4, B4)]:
        mode = gates['tables'] if fmt == 3 else gates['add_table']
        if fmt == 3:
            # gate=0 iff either group alphabet is at the header and there is no workspace
            mode = gates['s5_table']+gates['z60_table']+ONE
        terms = [(x, logit(ids, 18*code[:len(ids), i])) for ids, xs in zip((a, b), got, strict=True)
                 for i, x in enumerate(xs)]
        # A common offset beats MASK without magnifying tiny cross-head FP32 differences
        # between the two equally valid symbols. The nearest nonmatch is still >30 nats down.
        c.mux(mode+MASK-ONE, terms, logit([*a, *b], 60.))   # equal top logits, hence a two-hot draft, not two external registers
    col, order = colours()
    votes = [0 for _ in range(N)]
    for side, (ids3, ids4) in enumerate([(A3, A4), (B3, B4)]):
        # Shared query fibres: only the relevant bank of token codes is nonzero.
        cq = [token(ids3, code[:len(ids3), i]) + token(ids4, code[:len(ids4), i])
              + token(sched.ids, code[[x//10 if side == 0 else x%10 for x, h in sched.states], i]) for i in range(4)]
        for lo in range(0, N, 16):
            h = c.head(f'field {side}, records {lo}:{lo+16}')
            for i, f in enumerate((6, 7)):
                h.k[f], h.k[f+8] = inputs[2*i:2*i+2]
                x, y = cq[2*i:2*i+2]
                a = 65*core.THETA[f]
                h.q[f], h.q[f+8] = 100*(np.cos(a)*x+np.sin(a)*y), 100*(-np.sin(a)*x+np.cos(a)*y)
            # Role bonus is independent of which record matched (remove key-side RoPE exactly).
            for ids, stride, count, f in [(ids3, 3, N, 4), (ids4, 4, N, 5), (sched.ids, 4, 21, 3)]:
                select = (J >= 1) & (J <= stride*count) & ((J-1)%stride == side)
                a = core.THETA[f]*J
                h.k[f], h.k[f+8] = pos(1, select*np.cos(a)), pos(1, -np.sin(a)*select)
                # Double-digit chase queries are always within columns 109..119.
                a0 = core.THETA[f]*(114 if f == 3 else 67)
                h.q[f], h.q[f+8] = 100*np.cos(a0)*token(ids), -100*np.sin(a0)*token(ids)
            for r in range(lo, lo+16):
                votes[r] = votes[r]+h.read(pos(1, col == r))
    stage2 = 4*token([*A3, *A4])-ONE
    c.mux(8*gates['tables']+stage2,
          [(votes[r], sum(logit([ids[m.index(r)]], 1600.) for ids, m in zip(RHO, order, strict=True))) for r in range(N)])
    for k, ids in enumerate(RHO):
        g = (gates['s5_table']+gates['z60_table']+ONE if k == 0
             else gates['add_table']+pos(3, J == k-1)-ONE)
        c.mux(8*g+stage2, [], logit(ids, 4000.), plateau=True)
    target = sum(token(ids, np.arange(N)*(3 if k == 0 else 4)+3+int(k == 2)) for k, ids in enumerate(RHO))
    # Bind's value pointers use a disjoint token set on this same address head.
    bp = V.THOUGHT[32:64]
    target += token(bp, 3+2*np.arange(32))
    scan = None
    if share_scan:
        from .compact_reads import dyck_states
        scan,d,l,_z=dyck_states()
        # Table/bind read only at j=0,1. Dyck adds the query's half-index and a
        # token-indexed signed displacement; its pointer alphabet is disjoint.
        target += pos(3,J//2) + 2*MASK + token(scan,2+d*l)
    fetch = address(c,'pointed value (table/bind)' if not share_scan else 'table/bind/dyck address',
                    target,32. if share_scan else 64.,67.)
    val = [fetch.read(f) for f in inputs]
    for task, ids in ALPHA.items():
        g = gates[task] + token([t for bank in RHO for t in bank])-ONE
        c.mux(g, [(x, logit(ids, 500*code[:len(ids), i])) for i, x in enumerate(val)])
        if task != 'add_table':
            for i in range(4):
                c.hold.append(('tables', token(ids, code[:len(ids), i]), logit(ids, 18*code[:len(ids), i])))
    return dict(votes4=[votes[r] for r in order[1]], query=qb, fetch=fetch, bind_ptr=bp, scan_ids=scan)
