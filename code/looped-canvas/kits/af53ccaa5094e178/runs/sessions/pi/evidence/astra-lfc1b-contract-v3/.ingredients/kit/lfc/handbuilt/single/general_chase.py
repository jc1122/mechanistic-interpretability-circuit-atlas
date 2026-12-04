"""2+2h chase, including two-decimal-place names. Like ../chase.py, a GET read starts
four independent walkers. Scratch[0] cycles SEARCH(hop), VALUE(hop); (x,h) in an answer
slot means node x or record x according to that *written* token. Both decimal slots walk the
whole path; they project different digits only at their final value read. No hop counter input.
"""
import numpy as np

from .general_compiler import ONE, MASK, ANS, SCR, J, logit, pos, token
from .general import address
from .. import common as C
from ... import vocab as V

MS = (7, 8, 10, 21)


class Schedule:
    def __init__(self, taken):
        hs = (1, 2, 3, 7, 8, 9, 10)
        self.states = [(x, h) for h in hs+ (4, 5, 6) for x in range(21 if h in hs else 10)]
        forbidden = {V.PAD, V.MASK, V.EMPTY, V.EQ, V.GET, V.BOS, V.COPY, V.REVERSE, *V.DIGITS}
        self.ids = [t for t in range(V.size()) if t not in taken | forbidden][:len(self.states)]
        if len(self.ids) != len(self.states):
            raise ValueError('chase and table search codes must be disjoint')
        # Init and clock tokens can alias table states (there is no table workspace).
        self.starts = {(m, q): V.THOUGHT[4*i+q] for i, m in enumerate(MS) for q in range(4)}
        self.clocks = list(V.THOUGHT[16:38])  # start, search1, value1, ..., search10, value10, done


def install(c, gates, header, sched, shared, *, wire_pool=None, share_key=False, hop_residue=False, wire_size=2):
    c.owner = 'chase'
    states, ids, starts, clk = sched.states, sched.ids, sched.starts, sched.clocks
    x, hops = np.array(states).T
    cg = {m: 1+2*m*(2 if m == 21 else 1) for m in MS}
    if wire_pool is None:
        get = c.head('GET address')
        get.q[7], get.k[7] = 100*ONE, token([V.GET])
        size = {m: get.read(pos(1, J == col)) for m, col in cg.items()}
    else:
        # One GET on chase: its attention weight is 1/2, BOS (at column zero)
        # supplies the other half. Irrelevant reads are inhibited by cg_ans.
        size = {m: wire_size*wire_pool.read(pos(1, J == col)) for m, col in cg.items()}
    big = size[21]
    hval = token(ids, hops)
    t0 = header.read(token(clk[:1]))
    search = header.read(token(clk[1:21:2]))
    value = header.read(token(clk[2:21:2]))
    # Compare requested hops to the current VALUE clock *in attention*. A null between
    # the self and cross-code scores yields an exact stop bit; subtracting two analogue
    # clocks inside every nearest-integer ramp loses precision at long horizons.
    compare = c.head('last value tick')
    dc = C.code4(10)
    for i, d in enumerate((6, 14, 7, 15)):
        compare.q[d] = 200*token(ids, dc[hops-1, i])
        compare.k[d] = token(clk[2:21:2], dc[:, i])
    compare.q[4], compare.k[4] = 100*ONE, SCR
    compare.q[5], compare.k[5] = 250*ONE, token([V.BOS])  # leave all four content coordinates intact
    done = compare.read(SCR)
    cg_ans = gates['chase']+ANS-ONE
    clock_gate = gates['chase']+SCR-ONE
    # Clock only needs a shift register on the tiny public vocabulary. Include a final absorbing state.
    seq = [V.MASK, *clk]
    clock_code = C.code4(len(seq))
    c.mux(clock_gate, [(token(seq, clock_code[:, i]), logit(clk, 300*clock_code[:-1, i])) for i in range(4)])
    # The last clock tick holds via its own (additional) gated write, not a phase wrap.
    c.mux(2*clock_gate+token(clk[-1:])-ONE, [], logit(clk[-1:], 700.))
    init_terms = []
    for m in MS:
        init_terms.append((size[m], logit([starts[m, s] for s in range(4)], 500)))
        for s in range(4):
            init_terms.append((pos(3, J//(2 if m == 21 else 1) == s), logit([starts[m, s]], 500)))
    c.mux(cg_ans+MASK-ONE, init_terms)
    digit = token(V.DIGITS, np.arange(10))
    # Start fields, then successor fields. Nominal query column 72 keeps the square-address
    # error below .2 tokens even with the two different slow RoPE frequencies.
    got = []
    fields=('units / small successor', 'hops / large units', 'tens / large tens', 'hop tens')
    for i, name in enumerate(fields[:3] if hop_residue else fields):
        loc = []
        for m, q in starts:
            if m == 21:
                loc.append(cg[m]+4*q+(2, 4, 1, 3)[i])
            else:
                loc.append((cg[m]+2*q+1+i) if i < 2 else 0)
        col = token(starts.values(), loc) + token(ids, (2*x+2, 4*x+4, 4*x+3, 0*x)[i])
        got.append(address(c, name, col, 50., 72.).read(digit))
    start = token(starts.values())
    # Nearest-integer decoding in (node, requested hops); score = -dist^2 up to a common term.
    def emit_state(g, node, h, hcode=hops):
        c.mux(g, [(node/36, logit(ids, 2*x*36*220.)), (h/12, logit(ids, 2*hcode*12*220.))],
              logit(ids, (4-x*x-hcode*hcode)*220.), plateau=True)
    if hop_residue:
        # h is in 1..10 throughout the supported ISA: residue 0 encodes 10 uniquely.
        # This is a fixed bijection of hop states, NOT a guess about which q wants 10.
        emit_state(2*cg_ans+t0+start-2*ONE, got[0]+10*got[2], got[1], hops%10)
    else:
        emit_state(2*cg_ans+t0+start-2*ONE, got[0]+10*got[2], got[1]+10*got[3])
    # One-digit key (first matching odd column; a repeated query field after GET never wins).
    keyread = c.head('one-digit key to record')
    codes = C.code4(10)
    for i, d in enumerate((6, 14, 7, 15)):
        keyread.q[d], keyread.k[d] = 240*token(ids, codes[x%10, i]), token(V.DIGITS, codes[:, i])
    keyread.q[5], keyread.k[5] = 200*ONE, pos(1, (J%2 == 1) & (J <= 19))
    keyread.q[4], keyread.k[4] = -2*ONE, pos(1, J)
    if share_key:
        # Disjoint *written* search states select first-odd (chase) or last-even
        # (bind). The shared position bonus only further penalizes an ineligible
        # column relative to the old head. j//2 is the correct index for BOTH.
        q = V.THOUGHT[:10]
        if set(ids).intersection(q): raise ValueError('overlapping key query states')
        keyread.name = 'first odd / last even key'
        for i, d in enumerate((6, 14, 7, 15)):
            keyread.q[d] += 900*token(q, codes[:, i])
        keyread.q[5] = 1500*token(q) - 200*token(ids)
        keyread.k[5] = pos(1, (J%2 == 0).astype(float)-((J%2 == 1) & (J <= 19)))
        keyread.q[4] = 4*token(q)-2*token(ids)
        rec = keyread.read(pos(1, (J//2).clip(0, 32)))
        shared['key_record'] = rec
    else:
        rec = keyread.read(pos(1, ((J-1)//2).clip(0, 20)))
    operating = cg_ans + token(ids)-ONE
    emit_state(2*(operating+search-ONE-big), rec, hval)
    # On a two-digit key, two separate fixed columns must match. Sum their 1/m votes
    # (shared with add_table); put the unique intersecting record together with h.
    c.mux(2*(operating+search+big-2*ONE), [(v, logit(ids, 1600.*(x == r)))
                                           for r, v in enumerate(shared['votes4'][:21])]
          + [(hval/10, logit(ids, 2*hops*10*160.))], logit(ids, (4-hops*hops)*160.))
    for large in (False, True):
        vf = operating+value-ONE + (big-ONE if large else -big)
        y = got[1]+10*got[2] if large else got[0]
        emit_state(vf-done, y, hval)
        for lower in ((False, True) if large else (True,)):
            field = got[1 if lower else 2] if large else got[0]
            half = pos(3, J%2 == lower)-ONE if large else 0.
            k = np.arange(10)
            c.mux(vf+half+done-ONE, [(field/10, logit(V.DIGITS, 2*k*10*200.))],
                  logit(V.DIGITS, (4-k*k)*200.))
