"""Problem-blind corruption of blank or *network-produced* soft drafts. No target argument.
All random choices are keyed by row/stream, not by whether the row was right. A replacement
is different from the incumbent ID, not promised different from the unknown answer.
"""
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch

from .. import vocab as V


def seed_for(seed, *parts):
    blob = repr((int(seed), *parts)).encode('utf-8')
    return int.from_bytes(hashlib.sha256(blob).digest()[:8], 'little') >> 1


@dataclass(frozen=True)
class Fault:
    origin: str = 'blank'  # blank, mid (half need), held (4*need)
    role: str = 'work'     # scratch+answer, or a specific role; never keys/geometry
    fraction: float = 0.
    one: bool = False
    plausible: bool = False
    state_radius: float = 0.  # one bounded innovation at the re-anchored writable seam

    def prefix(self, need):
        return {'blank': 0, 'mid': max(1, need//2), 'held': 4*need}[self.origin]


PANEL = {
    'blank': Fault(),
    'start10': Fault(fraction=.10),
    'mid25': Fault('mid', fraction=.25),
    'held25': Fault('held', fraction=.25, plausible=True),
    'held100': Fault('held', fraction=1., plausible=True),
    'answer1': Fault('held', 'answer', one=True, plausible=True),
    'scratch1': Fault('held', 'scratch', one=True, plausible=True),
    'status1': Fault('mid', 'status', one=True, plausible=True),
    'mid-state': Fault('mid', state_radius=.01),
    'mid25-state': Fault('mid', fraction=.25, state_radius=.001),
}


def substitute(ids, kind, fault, seed, *, offset=0):
    """Return new IDs AND edit mask. Caller must preserve unselected *soft* rows.
    ceil(f*N) distinct cells/row, or exactly one eligible cell. An absent role has
    no trial (not a success). Keep PAD/MASK/GROW out of random replacements.
    """
    ids, kind = np.asarray(ids), np.asarray(kind)
    if ids.ndim != 2 or ids.shape != kind.shape or not np.isin(kind, (0,1,2,3,4)).all():
        raise ValueError('bad canvas')
    if not 0 <= fault.fraction <= 1:
        raise ValueError('invalid corruption rate')
    roles = {'work': (2,3), 'scratch': (2,), 'answer': (3,), 'status': (4,)}[fault.role]
    use = np.isin(kind, roles)
    new, mask = ids.copy(), np.zeros_like(ids, dtype=bool)
    families = [V.DIGITS, V.LETTERS, V.S5, V.Z60, V.THOUGHT]
    pool = (*V.DIGITS, *V.LETTERS, *V.S5, *V.Z60, *V.THOUGHT, V.EMPTY)
    for r in range(len(ids)):
        rng = np.random.default_rng(seed_for(seed, offset+r))
        cols = np.flatnonzero(use[r]); n = int(bool(len(cols))) if fault.one else math.ceil(len(cols)*fault.fraction)
        for c in rng.choice(cols, n, replace=False):
            prev = ids[r,c]
            domain = pool
            if kind[r,c] == 4:
                domain = (V.EMPTY, V.THOUGHT[101])  # WAIT, HL
            elif fault.plausible:
                domain = next((f for f in families if prev in f), pool)
            # Uniform over this alphabet less the incumbent, no rejection on labels.
            idx = domain.index(prev) if prev in domain else len(domain)
            j = int(rng.integers(len(domain)-int(idx < len(domain))))
            new[r,c], mask[r,c] = domain[j+int(j >= idx)], True
    return new, mask


def gaussian(x, scale, gen, *, rows=True):
    """Dense additive draw, including zeros in a nonzero row/tensor."""
    rms = x.square().mean(-1, keepdim=True).sqrt() if rows else x.square().mean().sqrt()
    return x + (scale*rms)*torch.randn(x.shape, generator=gen, dtype=x.dtype, device=x.device)


def pulse(x, writable, radius, seed, offset=0):
    """One Rademacher shock: each writable row gets exactly radius * row RMS in RMS.
    No prompt, PAD, layout or soft/ID substitution outside the selected seam.
    """
    if not radius:
        return x
    out = x.clone()
    for r in range(len(x)):
        gen = torch.Generator(device=x.device).manual_seed(seed_for(seed,'pulse',offset+r))
        y = x[r,writable[r]]
        sign = torch.randint(0,2,y.shape,device=x.device,generator=gen)*2-1
        out[r,writable[r]] = y + sign*(radius*y.square().mean(-1,keepdim=True).sqrt())
    return out


def mix_embedding(x, pos, replacement, alpha):
    """Blur token content only. Keep the segment role/position exactly anchored."""
    return x + alpha*(replacement - (x-pos))
