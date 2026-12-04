"""Ports of ../langops/{count,sort,bind,dyck} to the joint wire and learned segment rows.
Histogram selection and CDF order statistics are unchanged. Explicit prompt parity eliminates
bind's two formula residue heads. Explicit decimal-place features let dyck emit at first return.
"""
import numpy as np

from .general_compiler import ONE, MASK, ANS, J, logit, pos, token
from .general import address
from . import core
from .. import common as C
from ... import vocab as V


def digits(c, gate, number):
    k = np.arange(10)
    c.mux(gate, [(number/10, logit(V.DIGITS, 2*k*10*180.))], logit(V.DIGITS, (4-k*k)*180.))


def install(c, gates, shared, *, latch_query=False, share_hist=False):
    c.owner = 'count'
    B = 16384
    if share_hist:
        hist = c.head('letter/digit cumulative histogram')
        hist.q[7],hist.k[7] = ONE,np.log(B)*token([V.BOS])-32*ANS
        cdf=[B*hist.read(token(V.DIGITS[:k+1])+token(V.LETTERS[:k+1])) for k in range(10)]
    else:
        uniform = c.head('letter histogram')
        mass = uniform.read(token([V.BOS]))
    ks = np.arange(33)
    labels = V.THOUGHT[:33]
    init = gates['count']+MASK-ONE
    if latch_query:
        qids=V.THOUGHT[100:110]; k=np.arange(10)
        q=shared['query'].read(token(V.LETTERS,k))
        c.mux(init,[(q/10,logit(qids,2*k*10*180.))],logit(qids,(4-k*k)*180.))
        init=gates['count']+token(qids)-ONE
    for k,t in enumerate(V.LETTERS):
        if not share_hist: cnt = uniform.read(token([t]) - (t == V.COUNT)*pos(1, J == 1))
        query = token([qids[k]]) if latch_query else shared['query'].read(token([t]))
        if share_hist:
            # Difference consecutive CDF channels. Exclude the query and, if
            # applicable, the COUNT literal. 64 bounds every valid field.
            cnt=cdf[k]-(cdf[k-1] if k else 0)-(1+int(t==V.COUNT))*ONE
            c.ramp(cnt/64+4*(init+query-ONE),logit(labels,2*ks*64*80.),sharp=8192)
        else:
            c.ramp(cnt-mass + 4*(init+query-ONE), logit(labels, 2*ks*2000.), sharp=2048)
    if share_hist: c.mux(init,[],logit(labels,(4-ks**2)*80.))
    else: c.mux(init, [(mass, logit(labels, -ks**2*2000.))], logit(labels, 100.))
    for b in (0, 1):
        digits(c, gates['count']+token(labels)+pos(3, J == b)-2*ONE,
               token(labels, ks%10 if b else ks//10))

    c.owner = 'sort'
    if not share_hist:
        hist = c.head('digit cumulative histogram')
        hist.q[7], hist.k[7] = ONE, np.log(B)*token([V.BOS])-32*ANS
    # Off-task addresses can be long; clip i for the bounded analogue mux, not the input canvas.
    slot = pos(3, J.clip(0, 32)+.5)
    k = np.arange(10)
    terms = [(slot/33, logit(V.DIGITS, -300*33*(9-k)))]
    for d in range(9):
        count = (cdf[d] - int(d>=V.SORT-V.LETTERS.start)*ONE if share_hist
                 else B*hist.read(token(V.DIGITS[:d+1])))
        terms.append((count/64, logit(V.DIGITS, (k <= d)*300.*64)))
    c.mux(gates['sort'], terms, logit(V.DIGITS, 300.))

    c.owner = 'bind'
    q, pointer = V.THOUGHT[:10], shared['bind_ptr']
    query = shared['query'].read(token(V.DIGITS, k))
    c.mux(gates['bind']+MASK-ONE, [(query/10, logit(q, 2*k*10*180.))], logit(q, (4-k*k)*180.))
    if 'key_record' in shared:
        rec = shared['key_record']
    else:
        h = c.head('latest matching key')
        dc = C.code4(10)
        for i, d in enumerate((6, 14, 7, 15)):
            h.q[d], h.k[d] = 900*token(q, dc[:, i]), token(V.DIGITS, dc[:, i])
        h.q[5], h.k[5] = 1500*ONE, pos(1, J%2 == 0)
        h.q[4], h.k[4] = 4*ONE, pos(1, J)
        rec = h.read(pos(1, (J//2).clip(0, 32)))
    r = np.arange(1, 33)
    c.mux(gates['bind']+token(q)-ONE, [(rec/32, logit(pointer, 2*r*32*180.))], logit(pointer, (4-r*r)*180.))
    digits(c, gates['bind']+token(pointer)-ONE, shared['fetch'].read(token(V.DIGITS, k)))

    c.owner = 'dyck'
    d, l, z = np.array([(d, l, z) for d in (-1, 1) for l in range(1, 32) for z in range(2-l%2, 7, 2)]).T
    states = V.THOUGHT[:len(d)] if shared['scan_ids'] is None else shared['scan_ids']
    if shared['scan_ids'] is None:
        target = pos(3, J//2+2) + token(states, d*l)
        scan = address(c, 'bracket first return', target, 17.5, 65.)
    else: scan=shared['fetch']
    sign = scan.read(token(V.OPENS)-token(V.CLOSES))
    j = (J-2).clip(0, 31)
    field = [scan.read(pos(1, j//10)), scan.read(pos(1, j%10))]
    edge = token(states, z == 1)
    for direction in (-1, 1):
        first = (d == direction) & (l == 1) & (z == 1)
        c.mux(gates['dyck']+MASK-ONE+direction*sign-ONE, [], logit(states, first*300.))
        for step in (-1, 1):
            gate = gates['dyck']+token(states, d == direction)-ONE + direction*step*sign-ONE
            # Only the applicable direction's destination family may compete (no large negative
            # logits on idle tasks). At the attained (l+1,z+step) the maximum is always positive.
            family = d == direction
            c.mux(gate-(step == -1)*edge,
                  [(token(states, (l+1)/32), logit(states, family*2*l*32*180.)),
                   (token(states, (z+step)/7), logit(states, family*2*z*7*180.))],
                  logit(states, family*(4-l*l-z*z)*180.))
            if step == -1:
                for b in (0, 1):
                    digits(c, gate+edge+pos(3, J%2 == b)-2*ONE, field[b])
