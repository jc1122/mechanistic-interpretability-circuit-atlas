"""Load the pinned CPU inference export; no downloads, pickle, training kit or compiler.

As a library: model = load_model(); as a command: python load.py [--manifest PATH].
Treat the manifest and its Python runtime as reviewed code, not as user input.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

DEFAULT = Path(__file__).resolve().with_name('manifest.json')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def member(root, name):
    p = (root / name).resolve()
    if Path(name).is_absolute() or not p.is_relative_to(root):
        raise ValueError(f'not a package-relative path: {name}')
    return p


def checked(path=DEFAULT):
    path = Path(path).resolve()
    m = json.loads(path.read_text(encoding='utf-8'))
    if m['format'] != 'atlas-lfc/1':
        raise ValueError('unsupported manifest format')
    root = path.parent
    weight = member(root, m['weights']); runtime = member(root, m['runtime'])
    if weight.suffix != '.safetensors' or sha(weight) != m['identity']['file_sha256']:
        raise ValueError('safetensors file SHA-256 mismatch')
    for slot, info in m['companions'].items():
        f = member(root, info['path'])
        if f.parent != weight.parent or f.suffix != '.safetensors' or sha(f) != info['sha256']:
            raise ValueError(f'unverified release member: {slot}')
    # The chart lives in reviewed source, not solely in tensor shapes.
    lock_path = member(root, m['runtime_lock'])
    if sha(lock_path) != m['runtime_lock_sha256']:
        raise ValueError('runtime lock mismatch')
    lock = json.loads(lock_path.read_text())
    files = {f.relative_to(runtime).as_posix() for f in runtime.rglob('*.py')}
    if not files or files != set(lock) or any(sha(member(runtime, f)) != lock[f] for f in files):
        raise ValueError('runtime source tree does not match the manifest')
    if sha(member(root, m['deck'])) != m['deck_sha256']:
        raise ValueError('deck SHA-256 mismatch')
    return m, weight, runtime


def companions(manifest, directory):
    return {k: directory / Path(v['path']).name for k,v in manifest['companions'].items()}


def restore(m, weight):
    if m['companions']:
        # The final model's own reviewed deployment code binds the veto. No
        # runtime code, module name or callable is deserialised from weights.
        from lfc import release_codec
        return release_codec.load(weight, companions(m,weight.parent))
    from lfc import checkpoint
    return checkpoint.load(weight, device='cpu')


def store(m, weight, model):
    if m['companions']:
        from lfc import release_codec
        release_codec.save(weight, companions(m,weight.parent), model)
    else:
        from lfc import checkpoint
        checkpoint.save(weight, model)


def load_model(path=DEFAULT):
    m, weight, runtime = checked(path)
    if 'lfc' in sys.modules and Path(sys.modules['lfc'].__file__).resolve().parent != runtime / 'lfc':
        raise RuntimeError('another LFC runtime is already imported; start a fresh process')
    sys.path.insert(0, str(runtime))
    from lfc import checkpoint, vocab
    model = restore(m, weight).requires_grad_(False).eval()
    if model.config.fields() != m['config'] or checkpoint.vocab_digest(vocab.VOCAB) != model.config.vocab_sha256:
        raise ValueError('loaded architecture or vocabulary is not the scored one')
    return model


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=DEFAULT)
    model = load_model(p.parse_args().manifest)
    print(json.dumps(model.config.fields(), indent=2, ensure_ascii=False))
