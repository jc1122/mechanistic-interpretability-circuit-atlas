"""One-pass counting sort, including ties. One histogram head; no clock, exchange or MLP.

BOS consumes mass B/(B+n+O(1)); each prompt digit gets ~1/B, writable keys nearly zero.
V sends all nine cumulative counts C[k]=#{x<=k}, plus the digit mass. For slot i the logit
increment from k to k+1 is i+1/2-C[k], decreasing in k. Its argmax is the i-th order statistic.
With no histogram the empty read wins. Recomputes from the same immutable digits on every pass.
"""
import math

from ... import vocab as V
from .core import Circuit


def build():
    c = Circuit()
    one, p = c.one, c.index
    bos, answer = c.dim('BOS'), c.dim('answer kind')
    c.E[V.BOS] += bos
    c.kind[3] += answer
    src = c.dims('digit', 10)
    for t, axis in zip(V.DIGITS, src, strict=True):
        c.E[t] += axis
    B = 16384
    h = c.head('cumulative histogram')
    h.q[7], h.k[7] = one, math.log(B)*bos - 28*answer
    counts, total = c.dims('cdf', 9), c.dim('size')
    for k in range(9):
        h.send(src[:k+1].sum(0), B*counts[k])
    h.send(src.sum(0), B*total)
    c.R[V.EMPTY] = .5*one  # between zero mass (skip) and even a singleton histogram
    for k, t in enumerate(V.DIGITS):
        c.R[t] = total + counts[k:].sum(0) - (9-k)*(p+.5*one)
    return c.build()
