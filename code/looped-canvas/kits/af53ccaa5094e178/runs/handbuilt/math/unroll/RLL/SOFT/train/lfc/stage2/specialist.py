"""Stage-2 memory and selectable W0 + BA projections on a frozen LFC language bank.

attach mutates the net before optimizer construction. detach_merge makes a separate
ordinary LFC for export; neither operation changes the base's coefficient values.
"""
from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
import json
from types import SimpleNamespace

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

from .. import adapters, checkpoint
from ..model import Config, LFC


SITES = ('q', 'k', 'v', 'out', 'fc1', 'fc2')
_PROJECTIONS = {'q': 'q', 'out': 'out', 'fc1': 'mlp.0', 'fc2': 'mlp.2'}


@dataclass(frozen=True)
class Spec:
    k: int = 16
    r: int = 0
    projections: tuple[str, ...] = ('q', 'k')

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.k, self.r)) or not (self.k or self.r):
            raise ValueError('k and r must be nonnegative integers; at least one must be positive')
        if not isinstance(self.projections, (tuple, list)):
            raise ValueError('projections must be a sequence of projection names')
        names = tuple(str(s).lower() for s in self.projections)
        if set(names) - set(SITES) or len(set(names)) != len(names) or (self.r and not names):
            raise ValueError(f'expected distinct projections from {SITES}, nonempty if r > 0')
        object.__setattr__(self, 'projections', tuple(s for s in SITES if self.r and s in names))


@dataclass(frozen=True)
class _SelectiveConfig(Config):
    """One additional architecture field, also part of stock TrainingImage's resume recipe."""
    delta_projections: tuple[str, ...] = ()

    def fields(self):
        return {**super().fields(), 'delta_projections': list(self.delta_projections)}


class _HalfKV(nn.Module):
    """One rank-r update, but keep the original *single* fused KV GEMM on the wire.

    Do not allocate an unused A/B pair, mask gradients, or add zero to the other
    half (which could even change its signed zero). The fused base leaf stays put.
    """
    def __init__(self, base, rank, part):
        super().__init__()
        self.base, self.part = base, part
        d = base.in_features
        self.A = nn.Parameter(base.weight.new_empty(rank, d))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features // 2, rank))
        nn.init.uniform_(self.A, -d ** -.5, d ** -.5)

    @property
    def weight(self):
        halves = list(self.base.weight.chunk(2))
        with torch.autocast(self.A.device.type, enabled=False):
            halves[self.part] = halves[self.part] + self.B @ self.A
        return torch.cat(halves)

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def _install(net, spec):
    base = net.config
    mlp = bool({'fc1', 'fc2'}.intersection(spec.projections))
    fields = dict(base.fields(), mode='specialist', mlp_extra=spec.k, delta_rank=spec.r, delta_mlp=mlp)
    stock = not spec.r or spec.projections == (SITES if mlp else SITES[:4])
    c = Config(**fields) if stock else _SelectiveConfig(**fields, delta_projections=spec.projections)
    net.zero_grad(set_to_none=True)
    net.requires_grad_(False)  # ends (including position and readout), norms, biases, every W0
    for b in net.blocks:
        # Stock zero-output extra branch (same GELU, same separate GEMMs), and stock v8
        # layout where possible. Selective mode allocates only the requested factors.
        adapters.attach(b, c if stock else SimpleNamespace(width=c.width, mlp_extra=spec.k, delta_rank=0))
        if spec.k:
            b.extra.to(b.mlp_norm.weight)  # stock helper constructs linears in the default dtype/device
        if not stock:
            for name, path in _PROJECTIONS.items():
                if name in spec.projections:
                    b.set_submodule(path, adapters.DeltaLinear(b.get_submodule(path), spec.r))
            k, v = ('k' in spec.projections, 'v' in spec.projections)
            if k and v:
                b.kv = adapters.DeltaLinear(b.kv, spec.r, parts=2)
            elif k or v:
                b.kv = _HalfKV(b.kv, spec.r, int(v))
        b.train(b.training)
    net.config = c  # c.adapted: stock packed path must read effective weights, not detached leaf views
    return net


def attach(net, spec=None):
    """Mutate and return a language LFC. spec = Spec or a recipe dict (k, r, projections).

    Use a fresh stock OptimizerStep, or filter parameters by requires_grad. An unpinned
    in-memory language model is pinned here; an existing ends pin is always verified.
    """
    if spec is None or isinstance(spec, Mapping):
        spec = Spec(**(spec or {}))
    if not isinstance(spec, Spec):
        raise TypeError('expected Spec or a mapping of k, r, projections')
    if net.config.mode != 'language' or net.lights:
        raise ValueError('attach requires the original language bank (not an already attached specialist)')
    if net.ends_sha256 is None:
        net.ends_sha256 = checkpoint.ends_digest(net)
    else:
        checkpoint.verify_ends(net)
    return _install(net, spec)


@torch.no_grad()
def detach_merge(net):
    """Export-only copy. Fold the very same effective masters used in forward (no recast).

    Leave the memory as the stock merged extra branch: widening even a zero-padded
    base GEMM can change reduction order. No adapter wrapper or factor survives.
    """
    if not net.config.adapted:
        raise ValueError('detach_merge needs an attached specialist')
    checkpoint.verify_ends(net)
    merged = deepcopy(net)
    with ExitStack() as stack:
        stack.enter_context(torch.autocast(net.ends.embed.weight.device.type, enabled=False))
        # Autocast off alone does not exclude TF32 in a caller's GEMM policy.
        precision = torch.get_float32_matmul_precision()
        if precision != 'highest':
            stack.callback(torch.set_float32_matmul_precision, precision)
            torch.set_float32_matmul_precision('highest')
        for b in merged.blocks:
            for path in (*_PROJECTIONS.values(), 'kv'):
                layer = b.get_submodule(path)
                if isinstance(layer, (adapters.DeltaLinear, _HalfKV)):
                    layer.base.weight.copy_(layer.weight)
                    b.set_submodule(path, layer.base)
    fields = net.config.fields()
    fields.pop('delta_projections', None)
    merged.config = Config(**dict(fields, mode='merged', delta_rank=0, delta_mlp=False))
    return merged.requires_grad_(False).eval()


# Stock atomic safetensors writer, pins, provenance, table/temperature metadata.
# Full v8 layouts and merged nets use stock Config and stock checkpoint.load.
save = checkpoint.save


def load(path, device='cpu'):
    """Reopen attached (including selective), merged, or base .safetensors; no parent needed."""
    with safe_open(path, framework='pt', device='cpu') as f:
        meta = f.metadata() or {}
        if meta.get('format') != checkpoint.FORMAT:
            raise ValueError('not an LFC checkpoint')
        fields = json.loads(meta['config'])
        if 'delta_projections' not in fields:
            return checkpoint.load(path, device)
        selections = fields.pop('delta_projections')
        c = Config(**fields)
        if not c.adapted or not c.delta_rank:
            raise ValueError('selective checkpoint is not a delta specialist')
        spec = Spec(k=c.mlp_extra, r=c.delta_rank, projections=selections)
        net = LFC(replace(c, mode='language', mlp_extra=0, delta_rank=0, delta_mlp=False))
        _install(net, spec)
        if net.config.fields() != dict(fields, delta_projections=selections):
            raise ValueError('inconsistent selective checkpoint config')
        for key in ('rope', 'bank_init', 'bank_init_from', 'pos_max_index'):
            if key in meta and meta[key] != str(getattr(c, key)):
                raise ValueError(f'{key} header/config mismatch')
        # Preserve *serialized* dtype, with the receiving module's gradient mask.
        net.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, strict=True, assign=True)
    net.temperature = float(meta['temperature'])
    net.train_streams = json.loads(meta.get('train_streams', '[]'))
    net.ends_sha256 = meta['ends_sha256']
    checkpoint.verify_ends(net)
    return net.to(device).eval()
