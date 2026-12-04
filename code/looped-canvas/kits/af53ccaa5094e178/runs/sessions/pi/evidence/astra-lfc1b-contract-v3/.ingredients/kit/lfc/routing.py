"""Static grouped GEMMs. The (public) route and canvas layout live on the CPU.

A page has one lane per bank member; a tile in that lane can contain several
examples. Pack *all valid keys* of each selected example, not just its queries.
Extra pages, not a capacity limit on the router, handle collisions/skew.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .adapters import memory_page
from .clock import Supervision
from .model import rotate


def upload(t, device):
    # Fresh immutable pinned allocation. PyTorch's pinned allocator records the
    # async copy event; we never write to a host staging slot a second time.
    if isinstance(t, Supervision):
        return t.upload(device, upload)
    if device.type == 'cpu':
        return t
    host = torch.empty_like(t, device='cpu', pin_memory=True).copy_(t)
    return host.to(device, non_blocking=True)


class Layout:
    def __init__(self, valid):
        n, length = valid.shape
        row, col = np.nonzero(valid)
        counts = valid.sum(1)
        self.keys = np.full((n, counts.max()), -1, np.int64)
        self.keys[row, np.arange(len(row)) - (counts.cumsum() - counts)[row]] = row * length + col
        self.valid = valid

    def pack(self, ids, members):
        n, length = ids.shape
        pos = np.flatnonzero((ids >= 0) & self.valid)
        if not len(pos):
            return None
        # Bound temporary activations independently of depth and route skew.
        k = length
        if members > 8:
            q, tile_budget = min(length, 16), 8192
        else:
            # Don't run an 8x-wide MLP on a full batch of mostly PAD queries.
            q = length if length <= 32 else max(16, length // (2 * members))
            tile_budget = 1024
        tiles = min(n, max(1, tile_budget // (members * k)))
        lanes = min(n, k // self.keys.shape[1], q)
        per = q // lanes
        pos = pos[np.argsort(ids.flat[pos], kind='stable')]
        block, row = ids.flat[pos], pos // length
        first = np.r_[True, (block[1:] != block[:-1]) | (row[1:] != row[:-1])]
        ix = np.arange(len(pos))
        in_pair = ix - np.maximum.accumulate(np.where(first, ix, 0))
        # Split long query lists, duplicating their context, never dropping tokens.
        group = (in_pair % per == 0).cumsum() - 1
        local = group - np.maximum.accumulate(np.where(np.r_[True, np.diff(block) != 0], group, 0))
        tile, lane = np.divmod(local, lanes)
        page, tile = np.divmod(tile, tiles)
        shape = (page.max() + 1, members, tiles)
        qi = np.full((*shape, q), -1, np.int64)
        ki = np.full((*shape, k), -1, np.int64)
        slot = lane * per + in_pair % per
        qi[page, block, tile, slot] = pos
        lead = in_pair % per == 0
        w = self.keys.shape[1]
        ki[page[lead,None], block[lead,None], tile[lead,None], lane[lead,None]*w + np.arange(w)] = self.keys[row[lead]]
        inv = np.full(n * length, -1, np.int64)
        inv[pos] = ((page * members + block) * tiles + tile) * q + slot
        return qi, ki, inv.reshape(n, length)


# Same order as Block.named_parameters(); make the mapping explicit for the checkpoint adapter.
NAMES = ('attn_norm.weight', 'attn_norm.bias', 'q.weight', 'kv.weight', 'out.weight',
         'mlp_norm.weight', 'mlp_norm.bias', 'mlp.0.weight', 'mlp.0.bias', 'mlp.2.weight', 'mlp.2.bias')


def page(x, qi, ki, cos, sin, aw, ab, qw, kvw, ow, mw, mb, w1, b1, w2, b2, *extra):
    """[bank, tiles, tokens, width] x [bank, out, width]; no loop over experts."""
    def linear(a, w):
        return torch.bmm(a.flatten(1, 2), w.transpose(1, 2)).reshape(*a.shape[:-1], -1)

    def norm(a, w, b):
        return F.layer_norm(a, (a.size(-1),)) * w[:, None, None] + b[:, None, None]

    def heads(a):
        return a.unflatten(-1, (-1, 2 * cos.size(-1)))

    def rope(a, at):
        pos = at.clamp_min(0) % x.size(1)
        return rotate(heads(a), cos[pos], sin[pos]).transpose(-3, -2)

    flat = x.flatten(0, 1)
    skip = F.embedding(qi.clamp_min(0), flat)
    q = rope(linear(norm(skip, aw, ab), qw), qi)
    ctx = norm(F.embedding(ki.clamp_min(0), flat), aw, ab)
    k, v = linear(ctx, kvw).chunk(2, dim=-1)
    k, v = rope(k, ki), heads(v).transpose(-3, -2)
    # Keep original row and RoPE coordinate even for non-prefix PAD masks.
    legal = (qi[..., None] // x.size(1) == ki[..., None, :] // x.size(1)) & (ki[..., None, :] >= 0)
    scores = (q @ k.transpose(-1, -2)) * (q.size(-1) ** -.5)
    # Finite dummy rows are discarded by the inverse map (also in backward).
    p = scores.masked_fill(~legal.unsqueeze(-3), torch.finfo(scores.dtype).min).softmax(-1)
    a = (p @ v).transpose(-3, -2).reshape_as(skip)
    y = skip + linear(a, ow)
    norm_y = norm(y, mw, mb)
    z = linear(norm_y, w1)
    z = linear(F.gelu(z + b1[:, None, None].to(z.dtype)), w2)
    out = z + b2[:, None, None].to(z.dtype)
    if extra:
        out = out + memory_page(norm_y, *extra)
    return y + out


def selected(kernel, weights, x, packed, rope):
    """Reassemble original token order. Absent/PAD queries are exact identities."""
    if packed is None:  # CPU layout; no device-side nonzero, max or .tolist()
        return x
    qi, ki, inv = (upload(torch.from_numpy(a), x.device) for a in packed)
    out = [kernel(x, q, k, *rope, *weights) for q, k in zip(qi.unbind(), ki.unbind())]
    flat = torch.cat(out).reshape(-1, x.size(-1)) if len(out) > 1 else out[0].reshape(-1, x.size(-1))
    return torch.where(inv[..., None] >= 0, F.embedding(inv.clamp_min(0), flat), x)
