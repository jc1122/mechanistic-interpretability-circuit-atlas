"""Uniform letter histogram + a RoPE query read. A count token on pass 1; decimal digits from 2.

Uniform attention has denominator L (the valid canvas length). BOS subtracts the duplicate
letter used as the COUNT header and sends 1/L. The query letter contributes one extra vote;
subtract 1/L again after selecting its channel. Nearest-integer decoding compares 2k*c/L-k²/L,
so there is no length estimate. Both count=0 and q=the header follow the same rule.
"""
import math

import numpy as np

from ... import vocab as V
from .core import Circuit


def build():
    c = Circuit()
    one = c.one
    low_slot = c.position('second slot', lambda p: np.sin(p)/math.sin(1))  # exactly 0,1 at address 0,1
    letter = c.dims('letter/votes', 10)  # safe reuse: answer tokens are never input letters
    for t, ax in zip(V.LETTERS, letter, strict=True):
        c.E[t] += ax
    bos = c.dim('BOS')
    c.E[V.BOS] += bos
    h, fetch = c.head('uniform histogram'), c.head('query letter')
    fetch.relative(2, low_slot)
    for t, ax in zip(V.LETTERS, letter, strict=True):
        h.send(ax - (t == V.COUNT)*bos, ax)
        fetch.send(ax, 2*ax)  # query makes exactly one vote channel exceed 2
    ref, mass = c.dim('1/L'), c.dim('selected mass')
    h.send(bos, ref)
    for ax in letter:
        c.relu(ax-2*one, mass, sharpness=512.)
    total = mass-ref  # selected count / L

    post, hi, lo, emit = [c.dim(k) for k in ('have count', 'tens', 'ones', 'digit')]
    for k in range(33):
        t = V.THOUGHT[k]
        c.R[t] = 2*k*total + (8-k*k)*ref - 50*post
        c.E[t] += post + (k//10)*hi + (k%10)*lo
    # Both decimal fields of an emitted digit hold that digit: the readout is a fixed point.
    for k, t in enumerate(V.DIGITS):
        c.E[t] += post + k*(hi+lo)
        c.R[t] = 2*k*emit - k*k*one - 2*one + 2.2*post
    c.relu(hi-16*low_slot, emit)
    c.relu(lo-16*(one-low_slot), emit)
    c.R[V.MASK] = .025*one  # no mass and no previous count: no answer
    return c.build(gain=1600.)  # adjacent count tokens differ by 1/L before scaling
