"""One versioned, self-describing safetensors file. No pickle or parent files needed."""
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import adapters
from .model import Config, LFC

FORMAT = 'lfc.v1'


def vocab_digest(vocab):
    return hashlib.sha256(json.dumps(list(vocab), ensure_ascii=False).encode('utf-8')).hexdigest()


def ends_digest(model):
    c = model.config
    # Include the semantics of parameter-free RoPE and token ids, not just tensors.
    ends = [FORMAT, c.vocab_sha256, c.pad, c.mask, c.width, c.heads, c.rope_base, c.tied]
    if c.pos_max_index:  # keep legacy no-table pins byte-for-byte
        scheme = 'kind-segment.sin.v1' if c.positions == 'formula' else 'kind-segment.v1'
        ends.extend((scheme, c.pos_max_index))
    if c.done_slot:
        ends.append('kind4.status.v1')
    if c.rope == 'off':  # distinct architecture, but do not change existing RoPE-on pins
        ends.append('rope.off')
    digest = hashlib.sha256(json.dumps(ends).encode() + b'\0')
    for name, t in sorted(model.ends.state_dict().items()):
        digest.update(json.dumps([name, str(t.dtype), list(t.shape)]).encode() + b'\0')
        digest.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def verify_ends(model):
    if model.ends_sha256 != ends_digest(model):
        raise ValueError('frozen-ends SHA256 mismatch (or missing stage-1 pin)')


def save(path, model):
    path = Path(path)
    if path.suffix != '.safetensors':
        raise ValueError('expected a .safetensors checkpoint')
    if model.config.mode == 'language' or model.config.cold:
        model.ends_sha256 = ends_digest(model)
    else:
        verify_ends(model)  # never bless a new pin for a descendant
    meta = dict(format=FORMAT, config=json.dumps(model.config.fields()), ends_sha256=model.ends_sha256,
                temperature=json.dumps(model.temperature), pos_max_index=str(model.config.pos_max_index),
                rope=model.config.rope, bank_init=model.config.bank_init)
    if model.config.bank_init_from is not None:
        meta['bank_init_from'] = model.config.bank_init_from
    if model.train_streams:
        meta['train_streams'] = json.dumps(model.train_streams)
        for key in ('lr_schedule', 'buckets'):
            if key in model.train_streams[-1]:
                meta[key] = json.dumps(model.train_streams[-1][key])
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.safetensors', delete=False) as f:
        tmp = Path(f.name)
    try:
        save_file(tensors, tmp, metadata=meta)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path, device='cpu'):
    with safe_open(path, framework='pt', device='cpu') as f:
        meta = f.metadata() or {}
        if meta.get('format') != FORMAT:
            raise ValueError('not an LFC v1 checkpoint')
        fields = json.loads(meta['config'])
        fields.setdefault('pos_max_index', 0)  # files predating segment positions
        config = Config(**fields)
        if 'pos_max_index' in meta and int(meta['pos_max_index']) != config.pos_max_index:
            raise ValueError('position table header/config mismatch')
        for key in ('rope', 'bank_init', 'bank_init_from'):
            if key in meta and meta[key] != getattr(config, key):
                raise ValueError(f'{key} header/config mismatch')
        model = LFC(config)
        # assign preserves serialized dtypes (not casts into freshly initialized fp32).
        model.load_state_dict({k: f.get_tensor(k) for k in f.keys()}, strict=True, assign=True)
    model.temperature = float(meta['temperature'])
    model.train_streams = json.loads(meta.get('train_streams', '[]'))
    model.ends_sha256 = meta.get('ends_sha256')
    verify_ends(model)
    return model.to(device).eval()


def _descendant(src, config):
    verify_ends(src)
    dst = LFC(config).to(src.ends.embed.weight)
    dst.ends.load_state_dict(src.ends.state_dict())
    dst.temperature = src.temperature
    dst.train_streams = list(src.train_streams)
    dst.ends_sha256 = src.ends_sha256
    verify_ends(dst)
    return dst


def specialist(language, *, levels, mlp_mult, light_slots):
    c = language.config
    if c.mode != 'language':
        raise ValueError('specialist requires a language checkpoint')
    dst = _descendant(language, replace(c, mode='specialist', unshuffled=False, depth=levels, bank_size=1, mlp_mult=mlp_mult,
                                        light_bank=c.bank_size, light_mult=c.mlp_mult, light_slots=light_slots))
    dst.lights.load_state_dict(language.blocks.state_dict())
    return dst


def loop_specialist(src, *, mlp_extra, delta_rank, delta_mlp, depth=None):
    c = src.config
    if c.mode != 'language' or not (mlp_extra or delta_rank):
        raise ValueError('v8 specialist needs a language export and extra units or a delta')
    if c.unshuffled and depth not in (None, c.depth):
        raise ValueError('cannot change depth of an unshuffled base')
    dst = _descendant(src, replace(c, mode='specialist', depth=c.depth if depth is None else depth,
                                   mlp_extra=mlp_extra, delta_rank=delta_rank, delta_mlp=delta_mlp))
    for block, base in zip(dst.blocks, src.blocks, strict=True):
        adapters.load_projections(block, [base])
    return dst


@torch.no_grad()
def merge_specialists(sources, scale=1.):
    if not sources or not math.isfinite(scale) or not all(m.config.adapted for m in sources):
        raise ValueError('merge needs v8 specialists and a finite delta scale')

    def layout(m):
        return replace(m.config, mode='merged', mlp_extra=0, delta_rank=0, delta_mlp=False)

    first = sources[0]
    for other in sources[1:]:
        verify_ends(other)
        if (layout(other) != layout(first) or other.ends_sha256 != first.ends_sha256 or
                other.temperature != first.temperature):
            raise ValueError('incompatible specialist layout, ends or temperature')
    dst = _descendant(first, replace(layout(first), mlp_extra=sum(m.config.mlp_extra for m in sources)))
    for i, block in enumerate(dst.blocks):
        inputs = [m.blocks[i] for m in sources]
        adapters.load_projections(block, inputs, scale)  # checks actual W0, not just the ends pin
        adapters.merge_memory(block, inputs)
    for model in sources[1:]:
        for stream in model.train_streams:
            if stream not in dst.train_streams:
                dst.train_streams.append(stream)
    return dst.eval()


def interchange(src, *, members):
    c = src.config
    if c.mode != 'specialist' or c.adapted:
        raise ValueError('interchange requires a v7 specialist checkpoint; use merge-specialists for v8')
    dst = _descendant(src, replace(c, mode='interchange', cold=False, bank_size=members, light_bank=0, light_mult=0, light_slots=0))
    for i, block in enumerate(dst.blocks):
        block.load_state_dict(src.blocks[i // members].state_dict())
    return dst


@torch.no_grad()
def merge(src):
    c = src.config
    if c.mode != 'interchange':
        raise ValueError('merge requires an interchange checkpoint')
    dst = _descendant(src, replace(c, bank_size=1))
    for level, block in enumerate(dst.blocks):
        start = level * c.bank_size
        states = [b.state_dict() for b in src.blocks[start:start + c.bank_size]]
        block.load_state_dict({k: torch.stack([s[k].to('cpu', torch.float64) for s in states]).mean(0)
                               for k in states[0]})
    return dst.eval()
