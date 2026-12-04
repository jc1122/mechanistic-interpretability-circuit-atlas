"""No-RoPE routed attention. Pack queries by member for projections, by example
for attention. Only indices/activations move between orders, never bank weights.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .adapters import memory_page


def queries(zq, heads, aw, ab, qw, kvw):
    """[group?, queries, D] -> [..., queries, H, D]. Weights in Linear order."""
    width = zq.size(-1)
    hd = (heads, width // heads)
    q = (zq * aw.unsqueeze(-2) + ab.unsqueeze(-2)) @ qw.transpose(-1, -2)
    k = kvw[..., :width, :].unflatten(-2, hd)
    # (q_h @ K_h) * gamma. The omitted key shift q_h @ K_h @ beta is
    # constant over all legal keys for this query, so cancels in softmax.
    full = q.unflatten(-1, hd).transpose(-3, -2) @ k
    return (full * aw[..., None, None, :].to(full.dtype)).transpose(-3, -2)


def attend(q, z, valid):
    n, length, heads, width = q.shape
    # Fold heads into the query sequence. Both SDPA operands alias ONE context;
    # no per-head expand/copy and no K/V projection at any context position.
    ctx = z[:, None].to(q.dtype)
    a = F.scaled_dot_product_attention(q.reshape(n, 1, length * heads, width), ctx, ctx,
                                       attn_mask=valid[:, None, None, :], scale=(width // heads) ** -.5)
    return a.reshape_as(q)


def values(a, aw, ab, kvw):
    # Each head averaged the FULL z vector. Affine shift moves through this
    # average because a legal row's probabilities sum to one.
    heads, width = a.shape[-2:]
    v = kvw[..., width:, :].unflatten(-2, (heads, width // heads))
    ctx = a * aw[..., None, None, :] + ab[..., None, None, :]
    return (ctx.transpose(-3, -2) @ v.transpose(-1, -2)).transpose(-3, -2).flatten(-2)


def eager(bank, x, valid, pos, members, counts):
    """Variable-size GEMMs for the nonempty members; absent parameters stay unused."""
    flat = x.flatten(0, 1)
    z = F.layer_norm(x, (x.size(-1),))
    groups = [(bank[i], at) for i, at in zip(members, pos.split(counts))]
    q = torch.cat([queries(z.flatten(0, 1)[at], b.heads, b.attn_norm.weight, b.attn_norm.bias,
                           b.q.weight, b.kv.weight) for b, at in groups])
    dense = q.new_zeros((len(flat), *q.shape[1:])).index_copy(0, pos, q)
    pooled = attend(dense.unflatten(0, x.shape[:2]), z, valid).flatten(0, 1)
    out = []
    for b, at in groups:
        v = values(pooled[at], b.attn_norm.weight, b.attn_norm.bias, b.kv.weight)
        y = flat[at] + b.out(v)
        out.append(b.feedforward(y))
    return flat.index_copy(0, pos, torch.cat(out)).view_as(x)


class QueryLayout:
    def __init__(self, valid):
        self.valid = valid

    def pack(self, ids, members):
        pos = np.flatnonzero((ids >= 0) & self.valid)
        if not len(pos):
            return None
        pos = pos[np.argsort(ids.flat[pos], kind='stable')]
        block = ids.flat[pos]
        counts = np.bincount(block, minlength=members)
        # Fixed group width per bucket. Overflow adds another identical page,
        # never drops a query or splits/replicates its context.
        capacity = (ids.size + members - 1) // members
        page, slot = np.divmod(np.arange(len(pos)) - (counts.cumsum() - counts)[block], capacity)
        qi = np.zeros((page.max() + 1, members, capacity), dtype=np.int64)
        qi[page, block, slot] = pos
        inv = np.full(ids.shape, -1, np.int64)
        inv.flat[pos] = (page * members + block) * capacity + slot
        return qi, inv, counts != 0


def query_page(z, qi, aw, ab, qw, kvw, *, heads):
    return queries(F.embedding(qi, z.flatten(0, 1)), heads, aw, ab, qw, kvw)


def output_page(x, pooled, qi, aw, ab, kvw, ow, mw, mb, w1, b1, w2, b2, *extra):
    a = F.embedding(qi, pooled.flatten(0, 1).flatten(1)).unflatten(-1, pooled.shape[-2:])
    v = values(a, aw, ab, kvw)
    y = F.embedding(qi, x.flatten(0, 1)) + torch.bmm(v, ow.transpose(1, 2))
    norm = F.layer_norm(y, (y.size(-1),)) * mw[:, None] + mb[:, None]
    h = torch.bmm(norm, w1.transpose(1, 2))
    h = torch.bmm(F.gelu(h + b1[:, None].to(h.dtype)), w2.transpose(1, 2))
    out = h + b2[:, None].to(h.dtype)
    if extra:
        out = out + memory_page(norm, *extra)
    return y + out
