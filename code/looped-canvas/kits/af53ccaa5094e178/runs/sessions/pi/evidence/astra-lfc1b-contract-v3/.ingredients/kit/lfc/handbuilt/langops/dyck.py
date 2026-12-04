"""Independent first-return scans, one per output slot. Handles both ends of a matched pair.

Slot a=2i+b addresses bracket i with the continuous address a/2-1/4 (nearest integer i).
The first read sets a direction (+ for open, - for close). State (direction, l, d) scans the
next bracket at signed distance l from i. d is unmatched brackets in the l visited positions:
an opposite-facing bracket decrements it, the same facing increments it. First return to zero
locates the partner j. Since d and l have the same parity, all live states fit in 186 tokens
for n<=32, peak<=6. On the final read recover b=a-2*(j-signed_offset), emit DONE(j,b), then
the decimal digit. No prompt rows are written; slot tokens, not pass indices, drive all reads.
"""
from ... import vocab as V
from .core import Circuit


def build():
    c = Circuit()
    one, p = c.one, c.index
    bracket = c.dim('bracket sign')
    for t in V.OPENS:
        c.E[t] += bracket
    for t in V.CLOSES:
        c.E[t] -= bracket
    init, direction, length, offset, depth, edge = [c.dim(k) for k in
                                                    ('init', 'direction', 'l', 'signed l', 'depth', 'depth=1')]
    c.E[V.MASK] += init
    head = c.address('scan bracket', .5*p+1.75*one+offset, 17.5)  # source word starts in column 2
    sign, partner = c.dim('observed sign'), c.dim('observed index')
    head.send(bracket, sign)
    head.send(p-2*one, partner)

    new_dir, dec, finish = c.dim('initial direction'), c.dim('opposite'), c.dim('first return')
    c.relu(sign + 2*(init-one), new_dir)
    c.relu(-sign + 2*(init-one), -new_dir)
    for d in (-1, 1):
        opposite = -d*sign + 2*(d*direction-one)
        c.relu(opposite, dec)
        c.relu(opposite+2*(edge-one), finish)
    after = depth+one-2*dec
    post, result = c.dim('have result'), c.dim('decimal digit')
    # Separate output families by their transition guards. Within a family, 2*k*x-k²
    # is nearest-integer decoding (-x² is common and need not be represented).
    states = iter(V.THOUGHT)
    for d in (-1, 1):
        for l in range(1, 32):
            for z in range(2-l%2, 7, 2):
                t = next(states)
                c.E[t] += d*direction + l*length + (d*l)*offset + z*depth + (z == 1)*edge
                c.R[t] = (2*l*(length+one)-l*l*one + 2*z*after-z*z*one + 4*d*(direction+new_dir)
                          + 3*one - 2000*(finish+post))
    field = p-2*(partner-offset)
    for j in range(32):
        for b in (0, 1):
            t = next(states)
            c.E[t] += post + ((j%10) if b else (j//10))*result
            c.R[t] = 2*j*partner - j*j*one + b*(2*field-one) + 10*one - 2000*(one-finish)
    for k, t in enumerate(V.DIGITS):
        c.E[t] += post + k*result
        c.R[t] = 2*k*result-k*k*one + 5*one - 200*(one-post)
    return c.build()
