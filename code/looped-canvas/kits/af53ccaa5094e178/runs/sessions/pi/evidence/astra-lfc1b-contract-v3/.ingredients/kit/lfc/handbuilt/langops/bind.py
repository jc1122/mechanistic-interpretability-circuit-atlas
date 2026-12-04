"""Three reads on a single writable slot: query digit -> last matching key's address -> value.

There is NO learned parity/record-type feature on prompt rows. Positions 2,4,...,2n are keys.
Two heads cover the even residues mod 4. In RoPE plane 0 a formula key at frequency 10^(-1/4)
rotates at frequency 1+10^(-1/4) ~ pi/2. Center the small phase error at column 34. The query
must remove its own RoPE rotation: pass 1 reads (digit, sin/cos of the query digit's column)
and writes (digit, phase of the answer column quantized to 20 directions). In each residue
head combine the phase peak with a slower digit cosine, a recency slope and a BOS null. A null
returns address zero; a max unit selects the later of the two proposed key addresses. On pass
3 address the following column. Emitted digits latch. No per-length weights or fixture strings.
"""
import math

import numpy as np

from ... import vocab as V
from .core import Circuit

PHASES = 20


def build():
    c = Circuit()
    one, p = c.one, c.index
    init, bos, digit, val = [c.dim(k) for k in ('MASK', 'BOS', 'digit', 'value')]
    c.E[V.MASK] += init
    c.E[V.BOS] += bos
    keycos, keysin = c.dims('digit key', 2)
    for k, t in enumerate(V.DIGITS):
        a = 2*math.pi*k/10
        c.E[t] += digit + k*val + math.cos(a)*keycos + math.sin(a)*keysin

    query = c.head('query and column phase')
    query.relative(2)
    rd, valid, pc, ps = [c.dim(k) for k in ('query digit', 'valid read', 'phase cos', 'phase sin')]
    query.send(val, rd)
    query.send(digit, valid)
    # The key column is T-2; add 2 before quantizing the answer column's phase.
    query.send(c.position('cos(p+2)', lambda x: np.cos(x+2)), pc)
    query.send(c.position('sin(p+2)', lambda x: np.sin(x+2)), ps)
    searching, qc, qs, undo_c, undo_s = [c.dim(k) for k in ('searching', 'query cos', 'query sin', 'undo cos', 'undo sin')]
    states = iter(V.THOUGHT)
    for k in range(10):
        a = 2*math.pi*k/10
        for m in range(PHASES):
            ph = 2*math.pi*m/PHASES
            t = next(states)
            c.E[t] += searching + math.cos(a)*qc + math.sin(a)*qs + math.cos(ph)*undo_c - math.sin(ph)*undo_s
            c.R[t] = (2*k*rd-k*k*one + 10*(math.cos(ph)*pc+math.sin(ph)*ps)
                      + 3*one - 200*(2*one-init-valid))

    omega = 10000.**(-4/64)  # second nontrivial formula pair; .5623413 radians/column
    shift = (math.pi/2 - (1+omega))*34
    ck = c.position('key phase cos', lambda x: np.cos(omega*x+shift)) - math.cos(shift)*bos
    sk = c.position('key phase sin', lambda x: np.sin(omega*x+shift)) - math.sin(shift)*bos
    choices = []
    for r in (0, 2):
        h = c.head(f'last key mod4={r}')
        amp = 5500  # order ~10 nats even for adjacent same-residue matches at the worst phase drift
        side = 1 if r == 0 else -1
        h.q[0], h.q[8] = side*amp*undo_c, side*amp*undo_s
        h.k[0], h.k[8] = ck, sk
        h.q[6], h.q[14], h.k[6], h.k[14] = 5*amp*qc, 5*amp*qs, keycos, keysin
        h.q[5], h.k[5] = .0054*amp*one, p  # increasing recency; cannot outweigh the mod4 gate
        h.q[7], h.k[7] = 5.84*amp*one, bos  # between odd/mismatched and true keys, in both heads
        choice = c.dim(f'record number mod4={r}')
        h.send(.5*p, choice)
        choices.append(choice)
    increment = c.dim('later record excess')
    c.relu(choices[1]-choices[0], increment)
    pointer = choices[0]+increment
    pointing, addr = c.dim('pointing'), c.dim('value column')
    for record in range(1, 33):
        t = next(states)
        c.E[t] += pointing + (2*record+1)*addr
        c.R[t] = 2*record*pointer-record**2*one + 3*one - 1600*(one-searching)
    fetch = c.address('bound value', addr, 34.)
    result = c.dim('fetched value')
    fetch.send(val, result)
    # Without a pointer the address reads BOS at p=0 (value zero), including while latching.
    for k, t in enumerate(V.DIGITS):
        c.R[t] = 2*k*(val+result)-k*k*one + 3*one - 200*(one-digit-pointing)
    c.R[V.MASK] = one
    return c.build()
