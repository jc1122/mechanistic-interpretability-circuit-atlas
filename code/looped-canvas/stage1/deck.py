"""Load the certified stage-1 stack and rerun its parity deck on CPU. Reads stack.json; no training, no optimiser.

    python looped-canvas/stage1/deck.py [--out deck.json]      (from the atlas code/ directory)

1. Checks every file of the certification runtime (kits/<stage>/) against its contents.sha256, and that list against
   stack.json.
2. Finds the five members: the exports/ path in stack.json if present, else the pinned Hugging Face revision
   (anonymous download). Every file must match its SHA-256 in stack.json.
3. Boots the runtime exactly as the certification did (kit 'q1') and installs the whole stack on one block: frame veto
   (with the part as twin template), prompt veto, segment veto.
4. Runs the seven parity tiles (3 clean; prompt, twin, gate and segment firing tiles) from a blank canvas past the
   recovery deadline. Passes when every tile's argmax ids at every tick, its row tokens and every veto counter equal the
   recorded certification reference (par-ref.json in the runtime), and every firing tile fired.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

HOME = Path(__file__).resolve().parent
KIT5 = 'runs/sessions/pi/evidence/opus-lfc1b-certfinal-v1/kit5'   # where the runtime keeps certfinal.py and par-ref.json
DRAW_KEY = 'opus-lfc1b-certfinal-v1'                               # the certification's draw key


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_kit(stack):
    kit = (HOME/stack['runtime']['kit']).resolve()
    listing = kit/'contents.sha256'
    if sha(listing) != stack['runtime']['contents_sha256']:
        raise SystemExit('runtime file list is not the pinned one')
    n = 0
    for line in listing.read_text().splitlines():
        digest, name = line.split(None, 1)
        if sha(kit/name) != digest:
            raise SystemExit('runtime file changed: ' + name)
        n += 1
    return kit, n


def members(stack):
    hf, out = stack['huggingface'], {}
    for k, m in stack['files'].items():
        p = (HOME/m['path']).resolve()
        src = 'exports'
        if not p.exists():
            from huggingface_hub import hf_hub_download
            p = Path(hf_hub_download(hf['repo'], f"{hf['folder']}/{Path(m['path']).name}", revision=hf['revision'], token=False))
            src = 'huggingface@' + hf['revision']
        if sha(p) != m['sha256']:
            raise SystemExit(f'{k}: SHA-256 is not the pinned one')
        out[k] = (str(p), src)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', help='write the JSON result here')
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out).resolve() if a.out else None
    stack = json.loads((HOME/'stack.json').read_text())
    kit, nfiles = check_kit(stack)
    nets = members(stack)
    sys.dont_write_bytecode = True
    os.environ['PROBE_OUT'] = tempfile.mkdtemp(prefix='lfc-deck-')   # the runtime's scratch output, outside the tree
    os.chdir(kit); sys.path[:0] = [str(kit/KIT5), str(kit)]
    import certfinal as cf
    import torch
    cf.init_worker({k: p for k, (p, _) in nets.items()}, 'cpu', a.threads, DRAW_KEY, 64, 256, rbatch=64)
    ref = json.loads(cf.PAR_REF.read_text())
    got = cf.parref()
    tiles = []
    for t, r in zip(got['tiles'], ref['tiles']):
        mode = t['mode']
        fired = None if mode == 'clean' else sum(v for k, v in t['counters'].get(cf.FIRE[mode], {}).items() if k in ('vetoed', 'swaps'))
        tiles.append(dict(tile=f"{t['panel']}:{t['bin']}:{mode}", rows=t['rows'], ticks=t['shape'][0],
                          ids_equal=t['sha'] == r['sha'], tokens_equal=t['tokens'] == r['tokens'],
                          counters_equal=t['counters'] == r['counters'], fired=fired))
    ok = (len(tiles) == len(ref['tiles']) == 7 and all(x['ids_equal'] and x['tokens_equal'] and x['counters_equal'] for x in tiles)
          and all(x['fired'] for x in tiles if x['fired'] is not None))
    res = dict(schema='atlas-lfc-deck/1', ok=ok, runtime_files=nfiles, nets={k: dict(sha256=sha(p), source=s) for k, (p, s) in nets.items()},
               par_ref_sha256=sha(cf.PAR_REF), threads=torch.get_num_threads(), tiles=tiles,
               versions=dict(python=sys.version.split()[0], torch=torch.__version__,
                             safetensors=__import__('safetensors').__version__, numpy=__import__('numpy').__version__))
    text = json.dumps(res, indent=1) + '\n'
    if out:
        out.write_text(text)
    for x in tiles:
        print(('OK  ' if x['ids_equal'] and x['tokens_equal'] and x['counters_equal'] else 'FAIL'), x['tile'], 'fired', x['fired'])
    print('DECK', 'PASS' if ok else 'FAIL')
    raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
