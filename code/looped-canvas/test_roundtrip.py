"""G1p: archive -> strict LFC -> fresh safetensors -> strict LFC. CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load import DEFAULT, checked, companions, load_model, restore, sha, store


def identity(path):
    # Same canonicalisation as the build receipt: metadata order is not state.
    with path.open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
        payload = hashlib.file_digest(f, 'sha256').hexdigest()
    meta = header['__metadata__']
    meta.setdefault('train_streams', '[]')
    for k in ('config', 'temperature', 'train_streams'):
        meta[k] = json.loads(meta[k])
    semantic = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'file_sha256': sha(path), 'payload_sha256': payload, 'semantic_header_sha256': semantic}


def check(path=DEFAULT):
    import torch
    from safetensors import safe_open
    import safetensors
    import numpy as np
    from platform import python_version

    m, weight, _ = checked(path)
    if identity(weight) != m['identity']:
        raise ValueError('input does not match the paper build receipt')
    first = load_model(path)

    def layout(model):
        # Preserve *who shares what*, not only values in the saved state. A
        # scalar stored once and broadcast must not become independent wires.
        def signature(pairs):
            seen = {}
            return [(n, type(v).__module__, type(v).__qualname__, seen.setdefault(id(v), n),
                     tuple(v.shape) if torch.is_tensor(v) else ()) for n, v in pairs]
        return tuple(signature(f(remove_duplicate=False)) for f in (
            model.named_modules, model.named_parameters, model.named_buffers))

    if m['companions']:
        from lfc import release_codec
        expected_layout = layout(release_codec.construct(weight, companions(m,weight.parent)))
    else:
        expected_layout = layout(type(first)(first.config))
    if layout(first) != expected_layout:
        raise ValueError('loaded module, parameter or buffer sharing differs from the constructor')

    def equal(a, b):
        # Includes dtype, integer buffers, signed zero, NaN payload and scalar tensors.
        def raw(t):
            return t.detach().contiguous().reshape(-1).view(torch.uint8)
        return a.shape == b.shape and a.dtype == b.dtype and torch.equal(raw(a), raw(b))

    with TemporaryDirectory() as td:
        other = Path(td) / weight.name
        store(m, other, first)
        src_parts = {'block':weight, **companions(m,weight.parent)}
        dst_parts = {'block':other, **companions(m,other.parent)}
        if set(other.parent.iterdir()) != set(dst_parts.values()):
            raise ValueError('codec dropped a declared member or emitted undeclared state')
        second = restore(m, other)
        if (first.config != second.config or layout(first) != layout(second) or
            first.temperature != second.temperature or first.train_streams != second.train_streams or
            first.ends_sha256 != second.ends_sha256):
            raise ValueError('architecture, module tree, ends or stream metadata changed')
        state, back = first.state_dict(), second.state_dict()
        seen = set(); counts = {}
        for slot, srcfile in src_parts.items():
            info = m['companions'].get(slot, {})
            with safe_open(srcfile, framework='pt', device='cpu') as src, safe_open(dst_parts[slot], framework='pt', device='cpu') as dst:
                if src.metadata() != dst.metadata() or set(src.keys()) != set(dst.keys()):
                    raise ValueError(f'{slot}: metadata or tensor names changed')
                counts[slot] = len(src.keys())
                for name in src.keys():
                    key = info.get('rename',{}).get(name, info.get('prefix','') + name)
                    if key in seen: raise ValueError(f'ambiguous state mapping: {key}')
                    seen.add(key)
                    if not all(equal(src.get_tensor(name), t) for t in (state[key],back[key],dst.get_tensor(name))):
                        raise ValueError(f'not bit-identical: {slot}:{name} -> {key}')
        if seen != set(state) or seen != set(back):
            raise ValueError('archive mapping does not cover the complete registered model state')
        result = identity(other)
        if any(result[k] != m['identity'][k] for k in ('payload_sha256', 'semantic_header_sha256')):
            raise ValueError('tensor payload or semantic header changed')
    # One real parameter excerpt, separate from the state equality check.
    name, v = next(iter(sorted(first.named_parameters(), key=lambda item: item[0])))
    return dict(ok=True, manifest_sha256=sha(path), original=m['identity'], reexport=result,
                tensors=len(state), member_tensors=counts, parameters=sum(v.numel() for v in first.parameters()),
                persistent_buffers=len(set(state) - set(dict(first.named_parameters(remove_duplicate=False)))),
                architecture_equal=True, alias_topology_equal=True, metadata_equal=True, bitwise=True,
                excerpt={'name': name, 'shape': list(v.shape), 'first_values': v.reshape(-1)[:8].tolist()},
                versions=dict(python=python_version(), torch=torch.__version__, safetensors=safetensors.__version__, numpy=np.__version__))


def test_roundtrip():
    # Also usable as a pytest test after placing the certified archive in its slot.
    check()


if __name__ == '__main__':
    import torch
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=DEFAULT)
    print(json.dumps(check(p.parse_args().manifest), indent=2))
