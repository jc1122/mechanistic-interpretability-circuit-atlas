"""Absolute positions within contiguous kind segments. Never a function of loop time."""
import torch
from torch import nn
import torch.nn.functional as F


def segment_index(kind, cap):
    # Reset at *every* kind change (including after PAD), not just its first occurrence.
    col = torch.arange(kind.size(1), device=kind.device)
    boundary = kind != F.pad(kind, (1, 0), value=-1)[:, :-1]
    start = torch.where(boundary, col, 0).cummax(dim=1).values
    return (col - start).clamp_max(cap)


class SegmentPositions(nn.Embedding):
    def __init__(self, max_index, width):
        super().__init__(4 * (max_index + 1), width)
        self.max_index = max_index
        nn.init.normal_(self.weight, std=width ** -0.5)

    def at(self, kind, *, lookup=F.embedding, status=False):
        # PAD position vectors were never read. Role 4 reuses row 0, not PAD's mask.
        role = kind.masked_fill(kind == 4, 0) if status else kind
        idx = role.long() * (self.max_index + 1) + segment_index(kind, self.max_index)
        return lookup(idx, self.weight) * (kind != 0).unsqueeze(-1)


class FormulaPositions(nn.Module):
    """Fixed Fourier features plus four learned kind offsets, no per-index parameters."""
    def __init__(self, max_index, width):
        super().__init__()
        self.max_index = max_index
        # Only the four kind offsets train. Their initialization, like the
        # features, is deterministic; no RNG draw for an unused OOD address.
        offsets = torch.cos(torch.arange(4)[:, None] + torch.arange(width)[None, :]) * width**-.5
        self.kind = nn.Embedding.from_pretrained(offsets, freeze=False)
        freq = 10000. ** (-torch.arange(0, width, 2, dtype=torch.float32) / width)
        angle = torch.outer(torch.arange(max_index+1, dtype=torch.float32), freq)
        self.register_buffer('code', torch.stack((angle.sin(), angle.cos()), -1).flatten(1)[:, :width].contiguous()
                             * (2/width)**.5)

    def at(self, kind, *, lookup=F.embedding, status=False):
        code = F.embedding(segment_index(kind, self.max_index), self.code)
        role = kind.masked_fill(kind == 4, 0) if status else kind
        return (code + lookup(role.long(), self.kind.weight)) * (kind != 0).unsqueeze(-1)
