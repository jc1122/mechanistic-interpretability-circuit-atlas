"""v8 specialist parameters. Keep W0 intact; materialize W0 + BA in master precision.

The base and extra MLP are evaluated separately: widening a GEMM even by
zero-output columns can change its rounding. Only extras are widened at merge.
"""
import torch
from torch import nn
import torch.nn.functional as F


class DeltaLinear(nn.Module):
    def __init__(self, base, rank, *, parts=1):
        super().__init__()
        self.base = base
        # Fused KV on the wire, but independent rank-r K and V updates.
        group = () if parts == 1 else (parts,)
        self.A = nn.Parameter(base.weight.new_empty((*group, rank, base.in_features)))
        self.B = nn.Parameter(base.weight.new_zeros((*group, base.out_features // parts, rank)))
        nn.init.uniform_(self.A, -base.in_features ** -.5, base.in_features ** -.5)

    def delta(self):
        with torch.autocast(self.A.device.type, enabled=False):
            return (self.B @ self.A).reshape_as(self.base.weight)

    @property
    def weight(self):  # also used by absorbed K/V when RoPE is off
        return self.base.weight + self.delta()

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def attach(block, c):
    block.requires_grad_(False)
    if c.delta_rank:
        block.q = DeltaLinear(block.q, c.delta_rank)
        block.kv = DeltaLinear(block.kv, c.delta_rank, parts=2)
        block.out = DeltaLinear(block.out, c.delta_rank)
        if c.delta_mlp:
            for i in (0, 2):
                block.mlp[i] = DeltaLinear(block.mlp[i], c.delta_rank)
    if c.mlp_extra:
        block.extra = nn.Sequential(nn.Linear(c.width, c.mlp_extra), nn.GELU(),
                                    nn.Linear(c.mlp_extra, c.width, bias=False))
        nn.init.zeros_(block.extra[2].weight)


def memory_page(z, w1, b1, w2):
    """Extra branch on packed normalized queries, [member, ..., width]."""
    h = torch.bmm(z.reshape(z.size(0), -1, z.size(-1)), w1.transpose(1, 2))
    return torch.bmm(F.gelu(h + b1[:, None].to(h.dtype)), w2.transpose(1, 2)).reshape_as(z)


@torch.no_grad()
def load_projections(dst, sources, scale=1.):
    """Install the shared base once. At merge, fold λ Σ(B_i A_i), NOT (ΣB_i)(ΣA_i)."""
    def plain(layer):
        return layer.base if isinstance(layer, DeltaLinear) else layer

    for name in ('attn_norm', 'q', 'kv', 'out', 'mlp_norm', 'mlp.0', 'mlp.2'):
        layers = [b.get_submodule(name) for b in sources]
        base = plain(layers[0]).state_dict()
        for layer in layers[1:]:
            other = plain(layer).state_dict()
            if any(t.dtype != other[k].dtype or not torch.equal(t, other[k]) for k, t in base.items()):
                raise ValueError(f'specialists do not share frozen base at {name}')
        dest = plain(dst.get_submodule(name))
        dest.load_state_dict(base)
        deltas = [layer.delta() for layer in layers if isinstance(layer, DeltaLinear)]
        if deltas:
            dest.weight.copy_(dest.weight + scale * sum(deltas[1:], deltas[0]))


@torch.no_grad()
def merge_memory(dst, sources):
    memories = [block.extra for block in sources if hasattr(block, 'extra')]
    if memories:
        dst.extra[0].weight.copy_(torch.cat([m[0].weight for m in memories]))
        dst.extra[0].bias.copy_(torch.cat([m[0].bias for m in memories]))
        dst.extra[2].weight.copy_(torch.cat([m[2].weight for m in memories], dim=1))
