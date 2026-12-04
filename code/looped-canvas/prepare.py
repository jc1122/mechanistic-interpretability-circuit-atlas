"""Assemble *files only* for the atlas worker. Does not import torch or load a net.

Run in the directory in which your --slots paths resolve. Every source input
comes from that map (or its runtime descriptor). --out must be a NEW directory.
For another implementation point runtime at its reviewed self-contained runtime
DIRECTORY (contains lfc/checkpoint.py), never at a live install or a whole repo.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.new')
    tmp.write_bytes(data); tmp.replace(path)


def as_json(x):
    return (json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


def excerpt(src, names):
    """Keep exact source text of selected top-level definitions (not an AST rewrite)."""
    text = src.read_text()
    nodes = {}
    for node in ast.parse(text).body:
        name = getattr(node, 'name', None)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            if name in nodes or getattr(node, 'decorator_list', []):
                raise ValueError(f'not a unique undecorated definition: {name}')
            nodes[name] = ast.get_source_segment(text, node)
    return '\n\n'.join(nodes[n] for n in names) + '\n'


def freeze(desc, pin, build, dst):
    """Portable inference subset of the exact chart. Never modify a source kit."""
    if desc.is_dir():
        if not (desc/'lfc/checkpoint.py').is_file():
            raise ValueError('runtime slot needs lfc/checkpoint.py')
        for f in sorted(desc.rglob('*.py')):
            if f.is_symlink():
                raise ValueError(f'runtime symlink {f}')
            put(dst / f.relative_to(desc), f.read_bytes())
        if digest((dst/'lfc/model.py').read_bytes()) != pin['kit_model']:
            raise ValueError('selected runtime constructor is not the scored one')
    else:
        spec = json.loads(desc.read_text())
        if spec['format'] != 'switch2-kit':
            raise ValueError('supply a completed runtime directory or a switch2-kit descriptor')
        core, ext = Path(spec['core']), Path(spec['extension']); home = dst/'lfc'
        for name in spec['core_files']:
            put(home/name, (core/name).read_bytes())
        patch = Path(spec['model_patch']).read_bytes()
        if digest(patch) != build['source']['patch.json']:
            raise ValueError('wrong model patch')
        subprocess.run(['patch','--batch','--fuzz=0','-p1','-d',str(dst)], input=json.loads(patch).encode(), check=True)
        if digest((home/'model.py').read_bytes()) != pin['kit_model']:
            raise ValueError('not the scored model constructor')
        for name in spec['extension_files']:
            data = (ext/name).read_bytes()
            if name.startswith('stage1b/') and digest(data) != build['source'][Path(name).name]:
                raise ValueError(f'unscored frame source: {name}')
            put(home/name, data)
        # PublicFold imports only the ISA token families. The predecessor module's
        # top level otherwise constructs a different compiler and imports a trainer.
        # Tok consumes the KEYS of SOLO in order, never their compiler coordinates.
        f = core/'handbuilt/single/isa_single.py'
        solo = next(a.value for a in ast.parse(f.read_text()).body if isinstance(a, ast.Assign) and
                    isinstance(a.targets[0], ast.Name) and a.targets[0].id == 'SOLO')
        names = ast.literal_eval(solo.generators[0].iter)
        tok = ('"""Runtime excerpt: machine-state IDs. Only the order of the SOLO names is used."""\n'
               'from ... import vocab as V\n\n' + f'SOLO = {names!r}\n' + excerpt(f, ['CLASS','Tok']))
        put(home/'handbuilt/single/isa_single.py', tok.encode())
        for name, prefix, defs in [('buckets.py', '', ['canvas_length']),
            ('bench.py', 'import hashlib\n\n', ['SPLIT_BASE_SEEDS','split_seed'])]:
            put(home/name, (prefix + excerpt(core/name, defs)).encode())
        f = ext/'stage1b/rules/isa.py'; s = ext/'stage1b/rules/isa_seal.py'
        for source in (f, s):
            if digest(source.read_bytes()) != build['source'][source.name]:
                raise ValueError(f'wrong ISA source: {source.name}')
        put(home/'stage1b/rules/isa.py', ('import numpy as np\n\n' + excerpt(f, ['book'])).encode())
        put(home/'stage1b/rules/isa_seal.py', s.read_bytes())
        dirs = {p.parent for p in home.rglob('*.py')}
        dirs.add(home/'handbuilt')
        for d in dirs:
            if not (d/'__init__.py').exists():
                put(d/'__init__.py', b'')
    return {f.relative_to(dst).as_posix():digest(f.read_bytes()) for f in sorted(dst.rglob('*.py'))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slots', type=Path, default=HERE/'slots.json'); p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); out = a.out.resolve(); s = {k:Path(v) for k,v in json.loads(a.slots.read_text()).items()}
    if out.exists():
        raise FileExistsError(out)
    build = json.loads(s['build'].read_text()); join = json.loads(s['join'].read_text()); pin = json.loads(s['kit_receipt'].read_text())
    ident = build['identity']; data = s['weights'].read_bytes(); cfg = build['config']
    seal = json.loads(s['certification'].read_text())
    if (ident != seal['identity'] or not {'build','join','merge','panel','g1_bins','flops_bins'} <= seal['reports'].keys() or
        any(digest(s[k].read_bytes()) != h for k,h in seal['reports'].items())):
        raise ValueError('export-scoped reports do not match the certification slot')
    if (s['weights'].suffix != '.safetensors' or digest(data) != ident['file_sha256'] or
        join['sha'] != ident['file_sha256'] or join['payload'] != ident['payload_sha256'] or
        join['D'] != cfg['width'] or join['H'] != cfg['heads'] or not build['roundtrip'] or
        any(pin['identity'][k] != ident[k] for k in ('semantic_header_sha256', 'payload_sha256'))):
        raise ValueError('mixed weight, build, join or kernel receipts')
    # Side files are opt-in. The *scored release*, not this publisher, owns
    # their semantics. Never install a diagnostic or an unscored standalone veto.
    companions = json.loads(s['companions'].read_text()); assets = {}
    for key, part in companions.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]+', key) or key == 'block' or Path(part['file']).suffix != '.safetensors':
            raise ValueError(f'bad release member: {key}')
        assets[key] = Path(part['file']).read_bytes()
    ids = {k:digest(v) for k,v in assets.items()}
    if ids != seal.get('companions', {}) or ids != build.get('companions', {}):
        raise ValueError('companion(s) differ from the scored release or its seal')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dst = Path(tmp)/'bundle'; dst.mkdir()
        release_id = digest(as_json([ident,sorted(ids.items())])) if ids else ident['file_sha256']
        folder = 'exports/' + release_id[:16] + '/'
        weight = folder + 'block.safetensors'; members = {}
        for k,b in assets.items():
            path = folder + k + '.safetensors'; put(dst/path,b)
            members[k] = dict(path=path,sha256=ids[k],prefix=companions[k]['prefix'],
                              rename=companions[k].get('rename',{}))
        put(dst/weight, data); put(dst/'deck.json', s['deck'].read_bytes())
        source = dst/'runtime'; rt = freeze(s['runtime'], pin, build, source); lock = as_json(rt)
        if members and not (source/'lfc/release_codec.py').is_file():
            raise ValueError('multipart export requires its certified deployment codec (lfc/release_codec.py)')
        kit = 'kits/' + digest(lock)[:16]; (dst/'kits').mkdir(); source.rename(dst/kit)
        put(dst/kit/'files.json', lock)
        tools = ('load.py','test_roundtrip.py','reproduce.py')
        program_dir = HERE/'tools' if (HERE/'tools/load.py').is_file() else HERE
        for f in tools:
            put(dst/f, (program_dir/f).read_bytes())
        put(dst/'manifest.json', as_json(dict(format='atlas-lfc/1', weights=weight, identity=ident, config=cfg, companions=members,
            runtime=kit, runtime_lock=kit+'/files.json', runtime_lock_sha256=digest(lock),
            deck='deck.json', deck_sha256=digest(s['deck'].read_bytes()),
            tools={f:digest((dst/f).read_bytes()) for f in tools})))
        dst.rename(out)


if __name__ == '__main__':
    main()
